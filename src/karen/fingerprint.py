"""S-8 (S-7 review, finding 5): what a scored run was played with, and a check that a later run (Karen, S-12) was played with the same.

The test set hash covers the specs and the held-out config files. It does not cover the CODE that turns a spec into a call and a verdict:
the agent prompt template, the caller prompt, the tool schemas, the engine, the checker. So every saved episode (tools/score_run.py)
carries three fingerprints and results/baseline_<kind>.json carries them too:

- `agent_prompt_sha256`: sha256 of the agent's system prompt for that spec (agent_prompt.build_system);
- `caller_prompt_sha256`: sha256 of the caller's system prompt for that spec (callers.build_caller_prompt over the frozen brief);
- `code`: the git commit, whether the tracked files were dirty, and `scoring_sha256`, one digest over the source files in SCORING_FILES
  (plus the agent's models.yaml block). The commit alone is not enough: a dirty tree, or a later commit that did not touch the scoring code,
  must still be told apart from one that did.

`mismatches(baseline, other)` and `assert_matches(...)` compare two results files (the baseline and Karen's, same shape): the same specs, the
same prompts for each spec, the same scoring code. They return / raise what differs, file by file. Files S-12 changes on purpose (for
example callers.py, to add the Karen client) are passed as `allow_files` and then only reported as allowed. No model call, no network.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# The code a score depends on. testset.py (the freeze is hashed by data/test_set_v1.sha256) and briefs.py (the briefs are stored in the
# frozen file) are left out on purpose; callers.py holds the caller prompt and ModelCaller; llm.py the tool schemas the agent is sent. What
# ends a call (the end-marker rule) is in runner.py, not callers.py, so allowing a callers.py change never allows a change of that rule.
SCORING_FILES = (
    "src/karen/agent_prompt.py", "src/karen/callers.py", "src/karen/checker.py", "src/karen/config.py", "src/karen/engine.py",
    "src/karen/hosted_agent.py", "src/karen/llm.py", "src/karen/phrases.py", "src/karen/runner.py",  # runner.py holds the end-marker rule
    "tools/score_run.py", "tools/early_check.py",  # what counts as a hit (target_hit), a cap stop, the resume and retry rules, the report and Fisher
)
BASELINE_CALLER_CLASS = "karen.callers.ModelCaller"  # the class that built the baselines' callers; any other caller class must be allowed by name
AGENT_BLOCK_KEY = "models.yaml:agent_hosted_gemma31b"  # the agent's sampling settings and model name, as a pseudo-file


class FingerprintMismatch(ValueError):
    """A run was not played with the same specs, prompts or scoring code as the baseline."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(*args: str, repo: Path) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.rstrip("\n") if r.returncode == 0 else None


def code_fingerprint(repo: Path = REPO, agent_block: dict | None = None) -> dict:
    """{"commit", "dirty", "dirty_files", "files": {path: sha256}, "scoring_sha256"} of the working tree now.
    `dirty` is True when any tracked file differs from the commit (a file nobody committed is not in the commit's code). `agent_block` is the
    agent's models.yaml block (default: agent_hosted_gemma31b); its content is hashed in as a pseudo-file."""
    if agent_block is None:
        from karen.llm import load_models

        agent_block = load_models()["agent_hosted_gemma31b"]
    files = {f: hashlib.sha256((Path(repo) / f).read_bytes()).hexdigest() for f in SCORING_FILES}
    files[AGENT_BLOCK_KEY] = sha256_text(json.dumps(agent_block, sort_keys=True))
    status = _git("status", "--porcelain", "--untracked-files=no", repo=Path(repo))
    dirty_files = sorted(ln[3:] for ln in (status or "").splitlines())
    return {"commit": (_git("rev-parse", "HEAD", repo=Path(repo)) or "").strip() or None, "dirty": bool(dirty_files) if status is not None else None,
            "dirty_files": dirty_files, "files": files, "scoring_sha256": sha256_text(json.dumps(files, sort_keys=True))}


def short(fp: dict) -> dict:
    """The part of a fingerprint that goes into every episode file (the file map is in _run.json and the results file once)."""
    return {"commit": fp["commit"], "dirty": fp["dirty"], "scoring_sha256": fp["scoring_sha256"]}


def mismatches(baseline: dict, other: dict, *, allow_files: tuple[str, ...] = (), allow_caller_classes: tuple[str, ...] = ()) -> list[str]:
    """What differs between two results files (karen's tools/score_run.py summaries): empty list = the same specs, the same agent and
    caller prompt for every spec, the same scoring code, and the same caller class (karen.callers.ModelCaller). `allow_files` are SCORING_FILES
    the later run changed on purpose: they are not reported (the other differences still are). `allow_caller_classes` are dotted caller
    classes a run may use besides ModelCaller (S-12: "karen.karen_format.KarenPromptCaller"); a caller class that is not ModelCaller and not
    named there, or one the results file does not record, is reported."""
    out: list[str] = []
    for label, r in (("baseline", baseline), ("other run", other)):
        cls = (r.get("caller") or {}).get("caller_class")
        if cls is None:
            out.append(f"{label} records no caller class (results file from before it was saved)")
        elif cls != BASELINE_CALLER_CLASS and cls not in allow_caller_classes:
            out.append(f"{label} was played with caller class {cls}, not {BASELINE_CALLER_CLASS} (allow it by name if that is on purpose)")
    a = {r["id"]: r for r in baseline.get("specs", [])}
    b = {r["id"]: r for r in other.get("specs", [])}
    if missing := sorted(set(a) - set(b)):
        out.append(f"{len(missing)} baseline spec(s) not in the other run, e.g. {missing[:3]}")
    if extra := sorted(set(b) - set(a)):
        out.append(f"{len(extra)} spec(s) in the other run that the baseline does not have, e.g. {extra[:3]}")
    for key, what in (("spec_hash", "spec or caller brief"), ("agent_prompt_sha256", "agent system prompt"), ("caller_prompt_sha256", "caller system prompt")):
        bad = sorted(i for i in set(a) & set(b) if a[i].get(key) != b[i].get(key) or a[i].get(key) is None)
        if bad:
            out.append(f"{what} differs (or is missing) on {len(bad)} spec(s), e.g. {bad[:3]}")
    ca, cb = baseline.get("code") or {}, other.get("code") or {}
    if not ca or not cb:
        out.append("a results file carries no code fingerprint")
    elif ca.get("scoring_sha256") != cb.get("scoring_sha256"):
        fa, fb = ca.get("files") or {}, cb.get("files") or {}
        changed = sorted(f for f in set(fa) | set(fb) if fa.get(f) != fb.get(f) and f not in allow_files)
        if changed or not fa or not fb:
            out.append("scoring code differs: " + (", ".join(changed) if changed else "no file list to compare"))
    for label, c in (("baseline", ca), ("other run", cb)):
        if c.get("dirty") or c.get("dirty") is None:
            out.append(f"{label} was played on a tree with uncommitted changes (or git could not tell): its commit does not identify its code")
    return out


def assert_matches(baseline: dict, other: dict, *, allow_files: tuple[str, ...] = (), allow_caller_classes: tuple[str, ...] = ()) -> None:
    """Raise FingerprintMismatch listing what differs. For S-12: call it with results/baseline_<kind>.json and Karen's results file."""
    if found := mismatches(baseline, other, allow_files=allow_files, allow_caller_classes=allow_caller_classes):
        raise FingerprintMismatch("; ".join(found))


def load_baseline(kind: str, results: Path | None = None) -> dict:
    """results/baseline_<kind>.json as a dict."""
    return json.loads(((Path(results) if results else REPO / "results") / f"baseline_{kind}.json").read_text(encoding="utf-8"))
