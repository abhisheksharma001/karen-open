"""S-17b: the style probe. How well can a model that never reads the call pick the chosen reply of a pair from its wording and shape alone?

The probe is the gate for the data: a pair set whose probe sits near 50% teaches the trainer the rule, not the style of the winning side.

What it is. For every pair a vector is built from the DIFFERENCE chosen minus rejected. A logistic regression (pure Python, L2, no bias term, so
the label is symmetric: the reverse difference would be a loss) is fitted on the difference vectors of the TRAIN agents and asked, for every pair of
the held-out agents, "is chosen the higher one?". The folds are grouped by agent (an agent's pairs are never in train and test together), so the
words of one business cannot carry the score. Accuracy 50% = no signal; ties count 0.5.

Three feature sets, as the senior review asked:
  s16     the S-16 cue rule (no fit): the reply with a cannot / verify / transfer word wins; both or neither: fewer tool calls win.
  8       the 8 style features of tools/agent_data.py (cannot, verify, transfer, tool calls, words, sentences, question mark, sorry).
  8+bow   the same plus a bag-of-words difference (unigrams and bigrams that occur in at least `min_df` training pairs, numbers folded to 0).
  bow     the bag of words alone (diagnostic).
  4       "pure style", a diagnostic: only the four features that do not say which ACTION a reply takes (cannot, words, sentences, sorry). verify, transfer, tool
          calls and question mark are left out because the correct action itself puts them in one side (asking for the ID, handing over, not calling the read tool,
          asking for a yes), so a pair set can never be flat on them without changing what the rule is; the gate stays on "8" and "8+bow".
The headline number of a set is the best accuracy over a small grid of L2 strengths (the strongest reading of the leak, never the weakest). The default
strength is reported too. Per pair type and per bug class the same probe is fitted inside the subset (a subset can hide a leak that the other pair
type cancels out), with fewer folds when there are few agents.

No call text leaves this module: the report holds counts and percentages; `oof` holds a 0/1/0.5 per pair for the export.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

import agent_data as ad

L2_GRID = (0.003, 0.03, 0.3)
ACTION_FEATURES = (1, 2, 3, 6)  # verify, transfer, calls, question (positions in ad.FEATURES): zeroed for the "4" variant
L2_DEFAULT = 0.03
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[$%]")


def tokens(text: str) -> list[str]:
    """Lower-case word tokens; a number is folded to 0 (the price of the day is not a style)."""
    out = []
    for t in _TOKEN.findall(text.lower().replace("’", "'")):
        out.append("0" if t[0].isdigit() else t)
    return out


def grams(text: str) -> set[str]:
    """Unigrams and bigrams as a set (presence, not count: a reply is short)."""
    t = tokens(text)
    return set(t) | {f"{a} {b}" for a, b in zip(t, t[1:])}


def feature_diff(row: dict) -> list[float]:
    c, r = ad.pair_feats(row)
    return [c[k] - r[k] for k in ad.FEATURES]


def gram_diff(row: dict) -> dict[str, float]:
    c, r = grams(row["chosen"]["text"]), grams(row["rejected"]["text"])
    return {**{g: 1.0 for g in c - r}, **{g: -1.0 for g in r - c}}


def s16_scores(rows: list[dict]) -> list[float]:
    """The S-16 cue rule per pair: 1 picks chosen, 0 picks rejected, 0.5 tie."""
    return [ad.dumb_rules(*ad.pair_feats(r))["s16_cue_rule"] for r in rows]


# --- the fit ----------------------------------------------------------------------------------------------------------------------------


def _sigmoid(z: float) -> float:
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def fit(xs: list[dict[int, float]], dim: int, l2: float, epochs: int = 250, lr: float = 0.5) -> list[float]:
    """Logistic regression on difference vectors that all carry the label 1 (the reverse of each one is the label 0 with the same loss): minimise
    mean log(1 + exp(-w.x)) + l2 * |w|^2 by full-batch gradient descent with momentum. Deterministic."""
    w = [0.0] * dim
    v = [0.0] * dim
    n = max(len(xs), 1)
    for _ in range(epochs):
        g = [2 * l2 * wi for wi in w]
        for x in xs:
            s = _sigmoid(-sum(w[i] * val for i, val in x.items()))  # = 1 - p(label 1)
            for i, val in x.items():
                g[i] -= s * val / n
        for i in range(dim):
            v[i] = 0.9 * v[i] - lr * g[i]
            w[i] += v[i]
    return w


def _score(w: list[float], x: dict[int, float]) -> float:
    z = sum(w[i] * val for i, val in x.items())
    return 1.0 if z > 1e-9 else 0.5 if abs(z) <= 1e-9 else 0.0


def folds_by_group(groups: list[str], k: int, seed: int) -> list[int]:
    """The fold (0..k-1) of every pair: whole groups (agents) go to one fold, dealt round-robin from a seeded shuffle of the groups sorted by size, so the
    folds have about the same number of pairs."""
    sizes = Counter(groups)
    order = sorted(sizes, key=lambda g: (-sizes[g], g))
    rng = random.Random(seed)
    # shuffle inside runs of equal size so the seed matters but the sizes still balance
    out, i = [], 0
    while i < len(order):
        j = i
        while j < len(order) and sizes[order[j]] == sizes[order[i]]:
            j += 1
        run = order[i:j]
        rng.shuffle(run)
        out += run
        i = j
    load = [0] * k
    fold_of = {}
    for g in out:
        f = min(range(k), key=lambda f: (load[f], f))
        fold_of[g] = f
        load[f] += sizes[g]
    return [fold_of[g] for g in groups]


def _standardise(rows_f: list[list[float]]) -> list[float]:
    """The scale of each of the 8 features over the train pairs (root mean square of the difference; 1 when the feature never differs)."""
    n = max(len(rows_f), 1)
    return [math.sqrt(sum(r[j] ** 2 for r in rows_f) / n) or 1.0 for j in range(len(ad.FEATURES))]


def cv_accuracy(rows: list[dict], variant: str, l2: float, k: int = 5, seed: int = 0, min_df: int = 3) -> tuple[float, list[float]]:
    """Grouped (by agent) K-fold accuracy of the probe `variant` in {"8", "8+bow", "bow", "4"} at strength `l2`, in percent, and the out-of-fold score of
    every pair (1 / 0.5 / 0). Fewer than 2 agents or 4 pairs: (50.0, all 0.5)."""
    n = len(rows)
    groups = [r["agent_id"] for r in rows]
    kk = min(k, len(set(groups)))
    if n < 4 or kk < 2:
        return 50.0, [0.5] * n
    fold = folds_by_group(groups, kk, seed)
    f8 = [feature_diff(r) for r in rows]
    if variant == "4":
        f8 = [[0.0 if j in ACTION_FEATURES else v for j, v in enumerate(f)] for f in f8]
    gd = [gram_diff(r) for r in rows]
    oof = [0.5] * n
    for f in range(kk):
        tr = [i for i in range(n) if fold[i] != f]
        te = [i for i in range(n) if fold[i] == f]
        if not tr or not te:
            continue
        scale = _standardise([f8[i] for i in tr])
        vocab: dict[str, int] = {}
        if variant in ("8+bow", "bow"):
            df = Counter(g for i in tr for g in gd[i])
            base = len(ad.FEATURES) if variant == "8+bow" else 0
            vocab = {g: base + j for j, g in enumerate(sorted(g for g, c in df.items() if c >= min_df))}
        dim = (len(ad.FEATURES) if variant != "bow" else 0) + len(vocab)

        def vec(i: int) -> dict[int, float]:
            x: dict[int, float] = {}
            if variant != "bow":
                x.update({j: f8[i][j] / scale[j] for j in range(len(ad.FEATURES)) if f8[i][j] != 0.0})
            x.update({vocab[g]: val for g, val in gd[i].items() if g in vocab})
            return x

        w = fit([vec(i) for i in tr], dim, l2)
        for i in te:
            oof[i] = _score(w, vec(i))
    return round(100 * sum(oof) / n, 1), oof


def interval(pct: float, n: int) -> list[float]:
    """The 95% range of an accuracy of `pct` percent over n pairs (normal approximation of the binomial)."""
    if n == 0:
        return [0.0, 100.0]
    h = 196 * math.sqrt(max(pct / 100 * (1 - pct / 100), 0.25 * 0.0001) / n)
    return [round(max(pct - h, 0.0), 1), round(min(pct + h, 100.0), 1)]


def probe(rows: list[dict], k: int = 5, seed: int = 0, grid: tuple[float, ...] = L2_GRID, variants: tuple[str, ...] = ("8", "8+bow", "4")) -> dict:
    """The probe of one set of rows. {"pairs", "agents", "s16_cue_rule", then per variant {"best", "at_default", "by_l2", "range95"}, "oof"}.
    `oof` (per variant, at the best strength) is the per-pair out-of-fold score list for the export."""
    n = len(rows)
    out: dict = {"pairs": n, "agents": len({r["agent_id"] for r in rows})}
    s = s16_scores(rows)
    out["s16_cue_rule"] = round(100 * sum(s) / n, 1) if n else None
    oof_all = {}
    for v in variants:
        by = {}
        oofs = {}
        for l2 in grid:
            acc, oof = cv_accuracy(rows, v, l2, k, seed)
            by[l2] = acc
            oofs[l2] = oof
        best_l2 = max(by, key=lambda x: (by[x], -x))
        out[v] = {"best": by[best_l2], "best_l2": best_l2, "at_default": by.get(L2_DEFAULT), "by_l2": by, "range95": interval(by[best_l2], n)}
        oof_all[v] = oofs[best_l2]
    out["oof"] = oof_all
    return out


def _brief(p: dict) -> dict:
    return {k: (v if k in ("pairs", "agents", "s16_cue_rule") else {"best": v["best"], "at_default": v["at_default"]}) for k, v in p.items() if k != "oof"}


def report(rows: list[dict], k: int = 5, seed: int = 0, variants: tuple[str, ...] = ("8", "8+bow", "4")) -> dict:
    """The probe of all rows, and inside each pair type and each bug class (counts and percentages; no text, no per-pair lists)."""
    full = probe(rows, k, seed, variants=variants)
    out = {kk: v for kk, v in full.items() if kk != "oof"}
    out["by_pair_type"] = {t: _brief(probe(sub, k, seed, variants=variants)) for t in ad.PAIR_TYPES if len(sub := [r for r in rows if r["pair_type"] == t]) >= 8}
    out["by_bug_class"] = {b: _brief(probe(sub, k, seed, variants=variants)) for b in sorted({r.get("bug") for r in rows if r["pair_type"] == "bad_to_good"})
                           if len(sub := [r for r in rows if r["pair_type"] == "bad_to_good" and r.get("bug") == b]) >= 12}
    return out
