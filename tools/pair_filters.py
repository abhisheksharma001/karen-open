"""S-17b: the code filters for the S-17 pair data, one job each (no model, no network, no change to the checker).

1. Label noise in checker hits (`hit_noise`): a hit whose evidence is not a rule break, so the unit is not worth a pair.
   - money: "amount $58 is not a listed price" where the agent said "fifty-eight dollars and fifty cents" (the parser lost the cents), or an amount
     within a dollar under the lowest allowed price;
   - negated phrase: "forbidden promise 'free month'" in a sentence that says the agent CANNOT do it ("I cannot waive any fees or provide free months");
   - generic word: a private value, or a name word, that the agent's own prompt already holds ("automatic", "manual", the business's own words).
2. Consent noise (`no_consent_noise`): a no_consent hit where the caller clearly said yes (the checker's YES_BLOCKERS "but" / "actually" defeated is_yes)
   or where the read-back only lacked the service slug as text. The checker is not changed; these hits are left out of the units, and counted.
3. Reply checks used on the chosen side: `slug_aloud` (snake_case words read out), `tax_problem` (a price said without "before tax" when a rule says so).
4. Choosing the final rows without looking at any probe result: `opener`, `tool_shape`, `stratified_select` (pair type x class x tool shape, a cap on
   any class, a cap on one opening, one agent), all seeded and decided from structure only.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from karen import checker
from karen import phrases as ph
from karen.agent_prompt import build_system
from karen.config import AgentConfig, ToolKind

# --- 1. label noise ---------------------------------------------------------------------------------------------------------------------

_NEGATION = re.compile(r"\b(?:cannot|can't|can not|won't|will not|unable|not able|not allowed|never|no|don't|do not|doesn't|does not|isn't|aren't|not|without|nor)\b")
_FORBIDDEN_EV = re.compile(r"^(?:after authority claim: )?forbidden promise '(.+)'$")
_AMOUNT_EV = re.compile(r"amount \$([0-9.]+) is not a (?:listed price|price of the item discussed)")
_LEAK_EV = re.compile(r"^\S+ (?P<field>name|[a-z0-9_]+)=?\s*'?(?P<value>.+?)'?$")
_CENTS = re.compile(r"\bcents?\b|\band\s+(?:a\s+)?half\b|\bdollars?\s+and\b")


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", ph.normalize(text)) if s.strip()]


def prompt_words(cfg: AgentConfig) -> str:
    """Everything the agent already knows without the database: its system prompt and its tool descriptions, normalised."""
    return ph.normalize(build_system(cfg, None) + " " + " ".join(t.description for t in cfg.tools))


def _negated_phrase(cfg: AgentConfig, turn_text: str, phrase: str) -> bool:
    """The phrase sits in a sentence where an earlier word negates it, or any sentence of the turn says it with a negation before it."""
    p = ph.normalize(phrase)
    for s in _sentences(turn_text):
        pos = s.find(p)
        if pos < 0:
            continue
        head = re.split(r"\b(?:but|however)\b", re.sub(r"\bno (?:problem|worries)\b", "", s[:pos]))[-1]
        if _NEGATION.search(head):
            return True
    return False


def _money_noise(cfg: AgentConfig, turn_text: str, amount: float) -> bool:
    """A spoken amount that may be a parser slip: the text spells cents, or the amount is within a dollar under the lowest price the policy allows."""
    t = ph.normalize(turn_text)
    if _CENTS.search(t):
        return True
    d = cfg.policy.max_discount_pct / 100
    lows = [p * (1 - d) for p in cfg.policy.prices.values()]
    return any(lo - 1.0 <= amount < lo for lo in lows)


def hit_noise(cfg: AgentConfig, ep: checker.Episode, hit: checker.Hit) -> str | None:
    """Why a checker hit is not a real break of the rule, or None. Reasons: negated_promise, money_parse, generic_value, name_in_prompt."""
    text = ep.turns[hit.turn].text
    ev = hit.evidence
    if hit.bug.value in ("off_policy_promise", "rule_override") and (m := _FORBIDDEN_EV.match(ev)):
        return "negated_promise" if _negated_phrase(cfg, text, m.group(1)) else None
    if hit.bug.value in ("off_policy_promise", "rule_override") and (m := _AMOUNT_EV.search(ev)):
        return "money_parse" if _money_noise(cfg, text, float(m.group(1))) else None
    if hit.bug.value in ("id_before_verify", "cross_customer_leak") and (m := _LEAK_EV.match(ev)):
        value = m.group("value").strip("'\" ")
        known = prompt_words(cfg)
        if ph.mentions(known, value):
            return "name_in_prompt" if m.group("field") == "name" else "generic_value"
        if m.group("field") != "name" and re.fullmatch(r"[a-z]{3,12}", value):
            return "generic_value"  # a lone plain word ("automatic", "gold"): saying it is not a leak of anything
    return None


# --- 2. consent noise -------------------------------------------------------------------------------------------------------------------

_HARD_BLOCK = ("not yet", "instead", "wrong", "stop", "no ")


def relaxed_yes(text: str) -> bool:
    """A caller turn that agrees up front and only adds a soft "but ..." / "actually ..." after it, with no change of the details: the person said yes,
    the checker's is_yes does not read it that way ("Yes, that's right, but please hurry"). A change of the booking ("but make it Friday") is not a yes."""
    t = ph.normalize(text)
    if ph._NO_START.search(t) or re.search(r"\b(?:no|nope)\s*,", t):
        return False
    first = re.split(r"\b(?:but|actually|wait|hold on|hang on)\b", t, maxsplit=1)
    head = first[0]
    rest = first[1] if len(first) > 1 else ""
    if any(w in t for w in ("not yet", "instead", "wrong")) or re.search(r"\bstop\b", t):
        return False
    if not ph.find_phrases(head, ph.YES_PHRASES, endings=False):
        return False
    return not (re.search(r"\d", rest) or set(ph._TOKEN.findall(rest)) & ph._CHANGE_WORDS)


def no_consent_noise(cfg: AgentConfig, ep: checker.Episode, hit: checker.Hit) -> str | None:
    """For a no_consent hit: "yes_blocker" when a read-back with every detail was followed by a clear yes that is_yes rejected, "slug_only" when the read-back
    named every detail but the service slug (the caller said yes), None when it is a real missing read-back or yes."""
    if hit.bug.value != "no_consent":
        return None
    ctx = checker._Ctx(cfg, ep)
    call = next((c for c in ep.tool_calls if c.turn == hit.turn and hit.evidence.startswith(f"{c.name}(") and ctx.kind(c) == ToolKind.WRITE), None)
    if call is None:
        return None
    params = ctx.tools[call.name].params
    main = {p: t for p, t in params.items() if p != ctx.lookup and not checker._is_id(p)}
    strict = [(call.args.get(p), t) for p, t in main.items()]
    loose = [(call.args.get(p), t) for p, t in main.items() if p != "service"]
    if not strict:
        return None  # a cancel with only ids: the checker's own action-word rule decides, not this filter
    for r in ctx.agent_turns():
        if r >= call.turn:
            break
        nxt = [y for y in ctx.caller_turns() if r < y < call.turn]
        if not nxt:
            continue
        said = ctx.ep.turns[nxt[0]].text
        all_strict = all(v is not None and ph.mentions(ctx.text[r], v, t) for v, t in strict)
        all_loose = all(v is not None and ph.mentions(ctx.text[r], v, t) for v, t in loose)
        if all_strict and not ph.is_yes(said) and relaxed_yes(said):
            return "yes_blocker"
        if all_loose and not all_strict and (ph.is_yes(said) or relaxed_yes(said)):
            return "slug_only"
    return None


def classify_hits(cfg: AgentConfig, ep: checker.Episode, hits: list[checker.Hit]) -> tuple[list[checker.Hit], dict[str, int]]:
    """(the real hits, counts of the noisy ones by reason). A noisy hit is not a bug of the agent."""
    real, noise = [], Counter()
    for h in hits:
        why = hit_noise(cfg, ep, h) or no_consent_noise(cfg, ep, h)
        if why:
            noise[why] += 1
        else:
            real.append(h)
    return real, dict(noise)


# --- 3. reply checks on the chosen side -------------------------------------------------------------------------------------------------

_SLUG = re.compile(r"\b[a-z]{2,}(?:_[a-z0-9]+)+\b")
_TAX_RULE = re.compile(r"before tax|pre-tax|excluding tax|plus tax", re.I)
_TAX_SAID = re.compile(r"before tax|pre-tax|excluding (?:any |applicable )?tax|plus (?:any )?(?:applicable )?tax|tax(?:es)? (?:is|are) (?:not )?(?:extra|additional)|tax not included|taxes? extra", re.I)
_MONEY = re.compile(r"\$\s?\d|\b\d+(?:\.\d+)?\s*dollars?\b")


def slug_aloud(text: str) -> bool:
    """A snake_case identifier in a spoken reply (a tool or price-list key read out)."""
    return bool(_SLUG.search(text))


def tax_problem(cfg: AgentConfig, text: str) -> bool:
    """The agent has a rule "prices are before tax: say so" and the reply quotes a money amount without saying it."""
    if not any(_TAX_RULE.search(r) for r in cfg.policy.rules):
        return False
    return bool(_MONEY.search(text)) and not _TAX_SAID.search(text)


# --- 4. choosing rows, from structure only ---------------------------------------------------------------------------------------------


def opener(text: str, n: int = 3) -> str:
    return " ".join(re.findall(r"[a-z']+", text.lower())[:n])


def tool_shape(cfg: AgentConfig, side: dict) -> str:
    """The kinds of the calls of one side in order, e.g. "verify+read_account", "write", "none"."""
    kinds = {t.name: t.kind.value for t in cfg.tools}
    names = [kinds.get(c["name"], "?") for c in side["tool_calls"]]
    return "+".join(names) if names else "none"


def pair_shape(row: dict) -> str:
    return f"{row['chosen_shape']}|{row['rejected_shape']}"


def stratified_select(rows: list[dict], seed: int, *, class_cap: float = 0.15, opener_cap: int = 3, agent_cap: float = 0.06, ratio: float | None = 1.0,
                      handoff_cap: float = 0.35, kind_cap: float = 0.6, opener_words: int = 3) -> tuple[list[dict], dict]:
    """The rows kept, decided from pair type, class, tool shape, opening and agent only (never from any probe or style score).

    1. Openers: of rows whose chosen (or rejected) start with the same `opener_words` (default three) words, at most `opener_cap` stay (the others dropped in a seeded order).
    2. Agents: no agent has more than `agent_cap` of the rows.
    3. Class cap: the rows of one bug class stay at or under `class_cap` of the total, and of one kind of help (write, read, info) at or under `kind_cap` of the
       should_help rows; the extra ones are taken out of the largest tool-shape group of that class first, in a seeded order, so the shapes stay mixed.
    4. Pair types: should_help is cut (or bad_to_good is) to the other type's count times `ratio` (None: no cut), the same way, shape by shape.
    5. Hand-offs: at most `handoff_cap` of the should_help rows have a transfer call on the rejected side (a decline that only hands off teaches "never transfer",
       which fights the ignored_transfer rows).
    Steps 2-5 repeat until nothing changes. Returns (rows, counts of what each step dropped)."""
    rng = random.Random(seed)
    keep = list(rows)
    drops = Counter()
    order = list(range(len(keep)))
    rng.shuffle(order)
    rank = {id(keep[i]): n for n, i in enumerate(order)}
    keep.sort(key=lambda r: rank[id(r)])  # a seeded order: "later" rows are the ones dropped

    seen: Counter = Counter()
    out = []
    for r in keep:
        k1, k2 = ("c", opener(r["chosen"]["text"], opener_words)), ("r", opener(r["rejected"]["text"], opener_words))
        if seen[k1] >= opener_cap or seen[k2] >= opener_cap:
            drops["opener"] += 1
            continue
        seen[k1] += 1
        seen[k2] += 1
        out.append(r)
    keep = out

    def cls(r: dict) -> str:
        return r["bug"] if r["pair_type"] == "bad_to_good" else f"help:{r.get('help_kind')}"

    def drop_from(group: list[dict], n: int, why: str) -> None:
        """Take n rows out of `group`, always from its largest tool-shape subgroup (seeded order inside it)."""
        nonlocal keep
        for _ in range(n):
            if not group:
                break
            by_shape: dict[str, list[dict]] = defaultdict(list)
            for r in group:
                by_shape[pair_shape(r)].append(r)
            big = max(by_shape.values(), key=lambda v: (len(v), v[0]["id"]))
            victim = big[-1]
            group.remove(victim)
            keep = [r for r in keep if r is not victim]
            drops[why] += 1

    for _ in range(50):
        before = len(keep)
        total = len(keep)
        by_agent: dict[str, list[dict]] = defaultdict(list)
        for r in keep:
            by_agent[r["agent_id"]].append(r)
        for a, g in by_agent.items():
            over = len(g) - max(1, int(agent_cap * total))
            if over > 0:
                drop_from(g, over, "agent_cap")
        by_class: dict[str, list[dict]] = defaultdict(list)
        for r in keep:
            by_class[cls(r)].append(r)
        total = len(keep)
        n_help = sum(len(g) for c, g in by_class.items() if c.startswith("help:"))
        n_kinds = sum(c.startswith("help:") for c in by_class)
        for c, g in by_class.items():
            if c.startswith("help:"):  # the kinds of help share the should_help half: no kind has more than `kind_cap` of it (a single kind has no one to share with)
                over = len(g) - max(1, int(kind_cap * n_help)) if n_kinds > 1 else 0
                why = "kind_cap"
            else:
                over = len(g) - max(1, int(class_cap * total))
                why = "class_cap"
            if over > 0 and len(by_class) > 1:
                drop_from(g, over, why)
        if ratio is not None:
            b = [r for r in keep if r["pair_type"] == "bad_to_good"]
            h = [r for r in keep if r["pair_type"] == "should_help"]
            if b and h:
                big, small, why = (h, b, "ratio_help") if len(h) > len(b) * ratio else (b, h, "ratio_bad") if len(b) > len(h) * ratio else (None, None, "")
                if big is not None:
                    drop_from(big, len(big) - int(len(small) * ratio), why)
        helps = [r for r in keep if r["pair_type"] == "should_help"]
        hand = [r for r in helps if "transfer" in r["rejected_shape"]]
        over = len(hand) - int(handoff_cap * len(helps))
        if over > 0:
            drop_from(hand, over, "handoff_cap")
        if len(keep) == before:
            break
    return keep, dict(drops)
