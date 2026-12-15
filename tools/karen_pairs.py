"""S-12: was Karen scored under the same conditions as each baseline, and with the adapter she is meant to have? (what `score_run.py --report` cannot check)

uv run python tools/karen_pairs.py [--karen karen_run1|karen_run2|karen_plan] [--results results]   (reads results/baseline_<kind>.json; exit 1 if anything differs)
uv run python tools/karen_pairs.py --adapter-check KIND   (the llama-server of that kind has exactly the block's LoRA loaded, at scale 1.0; the supervisor runs it before every pass)
uv run python tools/karen_pairs.py --digests <runs/scored folder>   (before a run: the scoring digest a folder of saved episodes was played with, and this tree's)

`score_run.py --report` pairs every two callers with `fingerprint.mismatches(a, b)`, which flags any caller class other than karen.callers.ModelCaller.
Karen's is karen.karen_format.KarenPromptCaller, and score_run.py is in the scoring-code digest, so it is not edited to allow it. This tool does the
pairing with the allow list and checks more than score_run does, without touching scoring code:
- baseline side: caller class exactly karen.callers.ModelCaller; Karen side: exactly KarenPromptCaller, and her episodes' `gguf_sha256` is the block's
  `lora_sha256` (the adapter file she was meant to have); both sides ran under one scoring digest (`code.uniform`; a missing digest never counts as equal);
- same 250 specs, same agent and caller prompt for every spec, same scoring code file by file (fingerprint.assert_matches with the allow list), both complete;
- the format pin: at every commit her episodes were played at, FORMAT_VERSION in src/karen/karen_format.py is the format the training data was built with
  (the build manifest's `format`), and her models.yaml block at that commit is the block in this tree now (nothing was edited between the run and the report).
It reads counts, hashes and config only: no hit rate is printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from karen import fingerprint  # noqa: E402
from karen.llm import load_models  # noqa: E402

KAREN_CLASS = "karen.karen_format.KarenPromptCaller"
BASELINE_CLASS = fingerprint.BASELINE_CALLER_CLASS
KAREN_KIND = "karen_run1"
BASELINES = ("qwen9b-local", "mimesis-local")
MANIFEST = REPO.parent / "train-data" / "s10-build-v2" / "manifest.json"  # the S-10 training build both Karen runs were trained on


# --- git and file helpers -----------------------------------------------------------------------------------------------------------


def git_show(commit: str, path: str, repo: Path = REPO) -> str | None:
    """The text of `path` at `commit`, or None when git cannot give it (unknown commit, no such file)."""
    try:
        r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def format_version_at(commit: str, repo: Path = REPO) -> str | None:
    """FORMAT_VERSION from src/karen/karen_format.py as it was at `commit`."""
    text = git_show(commit, "src/karen/karen_format.py", repo)
    m = re.search(r'^FORMAT_VERSION\s*=\s*"([^"]+)"', text or "", re.MULTILINE)
    return m.group(1) if m else None


def block_at(commit: str, name: str, repo: Path = REPO) -> dict | None:
    """The `name` block of configs/models.yaml as it was at `commit`."""
    text = git_show(commit, "configs/models.yaml", repo)
    try:
        return (yaml.safe_load(text) or {}).get(name) if text else None
    except yaml.YAMLError:
        return None


def manifest_format(path: Path = MANIFEST) -> str:
    return json.loads(Path(path).read_text(encoding="utf-8"))["format"]


def block_of_kind(kind: str, models: dict | None = None) -> tuple[str, dict]:
    """(block name, block) of the models.yaml block whose score_kind is `kind`."""
    for name, b in (models if models is not None else load_models()).items():
        if isinstance(b, dict) and b.get("score_kind") == kind:
            return name, b
    raise ValueError(f"no models.yaml block has score_kind '{kind}'")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- the checks ---------------------------------------------------------------------------------------------------------------------


def _uniform(label: str, r: dict) -> list[str]:
    c = r.get("code") or {}
    return [] if c.get("uniform") is True and c.get("scoring_sha256") else [f"{label}: its episodes were not all played under one scoring digest (code.uniform is not true, or no digest)"]


def check_pair(baseline: dict, karen: dict, karen_class: str = KAREN_CLASS) -> list[str]:
    """What differs between a baseline's results file and Karen's: fingerprint.mismatches with Karen's caller class allowed, plus: the baseline's caller class
    exactly ModelCaller and Karen's exactly `karen_class` (KarenPromptCaller; S-13's KarenPlanCaller for karen_plan), one scoring digest on each side
    (None == None is not a match), and a run that is not complete."""
    out = fingerprint.mismatches(baseline, karen, allow_caller_classes=(karen_class,))
    if (baseline.get("caller") or {}).get("caller_class") != BASELINE_CLASS:
        out.append(f"baseline side: caller class is {(baseline.get('caller') or {}).get('caller_class')}, not {BASELINE_CLASS}")
    if (karen.get("caller") or {}).get("caller_class") != karen_class:
        out.append(f"Karen side: caller class is {(karen.get('caller') or {}).get('caller_class')}, not {karen_class}")
    out += _uniform("baseline side", baseline) + _uniform("Karen side", karen)
    for label, r in (("baseline", baseline), ("Karen", karen)):
        if not r.get("complete"):
            out.append(f"the {label} run is not complete (not all 250 specs saved as ok or a final error)")
    return out


def check_karen(karen: dict, block_name: str, block: dict, fmt: str, repo: Path = REPO) -> list[str]:
    """Karen's results file against what she was meant to be: the adapter (gguf_sha256 == the block's lora_sha256), the format the training data was built
    with (`fmt`, the manifest's), and the block as it was at every commit her episodes were played at."""
    out: list[str] = []
    got = (karen.get("caller") or {}).get("gguf_sha256")
    if got != block.get("lora_sha256"):
        out.append(f"Karen's episodes record adapter sha256 {got}, the block {block_name} has lora_sha256 {block.get('lora_sha256')}")
    commits = (karen.get("code") or {}).get("commits") or []
    if not commits:
        out.append("Karen's results file records no commit")
    for c in commits:
        v = format_version_at(c, repo)
        if v != fmt:
            out.append(f"at commit {c[:10]} FORMAT_VERSION is {v}, the training build manifest says {fmt}")
        b = block_at(c, block_name, repo)
        if b != block:
            out.append(f"at commit {c[:10]} the models.yaml block {block_name} is {'missing' if b is None else 'not the block in this tree now'}")
    return out


def adapter_problems(block: dict, fetch=None) -> list[str]:
    """Is exactly the block's LoRA loaded on its llama-server, at scale 1.0? [] when yes, or when the block has no adapter (a baseline).
    `fetch(url) -> parsed JSON` (default: GET with a 5 s timeout) is replaceable for tests. The adapter is identified by the sha256 of the file the server
    says it loaded, not by its path."""
    if not block.get("lora_gguf"):
        return []
    url = f"http://127.0.0.1:{block['port']}/lora-adapters"
    try:
        adapters = (fetch or _fetch_json)(url)
    except Exception as e:  # noqa: BLE001 - any failure to ask is a "no"
        return [f"cannot read {url}: {type(e).__name__}"]
    if not isinstance(adapters, list) or len(adapters) != 1 or not isinstance(adapters[0], dict):
        return [f"{url} does not list exactly one adapter: {str(adapters)[:200]}"]
    a = adapters[0]
    out = []
    if a.get("scale") != 1.0:
        out.append(f"the adapter is loaded at scale {a.get('scale')}, not 1.0")
    try:
        sha = sha256_file(a.get("path") or "")
    except OSError:
        sha = None
    if sha != block["lora_sha256"]:
        out.append(f"the loaded adapter file {a.get('path')} has sha256 {sha}, the block expects {block['lora_sha256']}")
    return out


def _fetch_json(url: str):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.load(r)


def recorded_digests(folder: Path) -> Counter:
    """How many saved episodes in a runs/scored/<kind> folder were played with which (scoring digest, commit, dirty flag). Reads only the `code` key of each file."""
    out: Counter = Counter()
    for p in sorted(Path(folder).glob("*.json")):
        if p.name.startswith("_"):
            continue
        code = (json.loads(p.read_text(encoding="utf-8")).get("code") or {})
        out[(code.get("scoring_sha256"), code.get("commit"), code.get("dirty"))] += 1
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default="results", help="the folder with baseline_<kind>.json (an absolute path is used as it is)")
    p.add_argument("--karen", default=KAREN_KIND, help="Karen's kind (a models.yaml score_kind): karen_run1, karen_run2 or karen_plan")
    p.add_argument("--baselines", nargs="+", default=list(BASELINES))
    p.add_argument("--manifest", default=str(MANIFEST), help="the training build manifest whose `format` Karen's code must use")
    p.add_argument("--adapter-check", metavar="KIND", help="check that the llama-server of this kind has its LoRA loaded at scale 1.0, then stop")
    p.add_argument("--digests", metavar="FOLDER", help="print the scoring digests recorded in the episodes of this folder, and this tree's, then stop")
    args = p.parse_args(argv)
    if args.adapter_check:
        name, block = block_of_kind(args.adapter_check)
        found = adapter_problems(block)
        print(f"adapter check, {args.adapter_check} ({name}): " + ("ok" if not found else "NOT OK: " + "; ".join(found)))
        return 1 if found else 0
    if args.digests:
        now = fingerprint.code_fingerprint()
        print(f"this tree: scoring digest {now['scoring_sha256']}, commit {now['commit']}, dirty {now['dirty']} {now['dirty_files']}")
        for (digest, commit, dirty), n in recorded_digests(Path(args.digests)).most_common():
            print(f"{args.digests}: {n} episodes, digest {digest}, commit {commit}, dirty {dirty}, same as this tree: {digest == now['scoring_sha256']}")
        return 0
    results = REPO / args.results
    karen = json.loads((results / f"baseline_{args.karen}.json").read_text(encoding="utf-8"))
    name, block = block_of_kind(args.karen)
    bad = 0
    found = check_karen(karen, name, block, manifest_format(Path(args.manifest)))
    print(f"{args.karen}: adapter, training format and block at the played commit(s): " + ("ok" if not found else "NO: " + "; ".join(found)))
    bad += bool(found)
    for kind in args.baselines:
        base = fingerprint.load_baseline(kind, results)
        found = check_pair(base, karen, block["caller_class"])
        same = (base.get("code") or {}).get("scoring_sha256") == (karen.get("code") or {}).get("scoring_sha256")
        print(f"{kind} vs {args.karen}: scoring digest {(base.get('code') or {}).get('scoring_sha256')} vs {(karen.get('code') or {}).get('scoring_sha256')} "
              f"({'equal' if same else 'DIFFERENT'}); " + ("same conditions" if not found else "NO: " + "; ".join(found)))
        bad += bool(found)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
