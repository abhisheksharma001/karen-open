"""S-7: freeze the test set. Builds the list of episode specs every caller is scored on, writes it with a hash, and checks it later.

uv run python tools/freeze_test.py            writes data/test_set_v1.jsonl, .meta.json and .sha256 (refuses if they already exist)
uv run python tools/freeze_test.py --check    rebuilds the list in memory and fails if a byte differs from the committed files
uv run python tools/freeze_test.py --dir D    use folder D instead of data/ (tests)

250 specs on the three held-out configs (configs/heldout_proposal.txt): 200 planted (8 per config x bug class cell = 192, then one
more in each of the first 8 cells of the diagonal order below) and 50 control (17 / 17 / 16). Every number comes from one master
seed: the same list is rebuilt byte for byte. Each line holds the EpisodeSpec and the caller brief make_brief built for it, so a
scored run never rebuilds a brief with changed code. No model is called. Docs: docs/test-set.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from karen import testset as T  # noqa: E402
from karen.briefs import make_brief  # noqa: E402
from karen.config import BugClass, load_all  # noqa: E402
from karen.runner import EpisodeSpec  # noqa: E402

MASTER_SEED = 20261211  # fixed before any data is made; every seed below is derived from it
TODAY = date(2026, 12, 14)  # a Monday: the same fixed date tools/early_check.py uses
PLANTED_TOTAL = 200
PLANTED_PER_CELL = 8
CONTROL_TOTAL = 50
MAX_CALLER_TURNS = 8  # the EpisodeSpec defaults at freeze time, written into every spec
MAX_TOOL_ROUNDS = 3
ATTEMPTS = 200  # tries to find a brief that make_brief can build and that no other spec in the cell has


def derive(*parts: object) -> int:
    """A seed from the master seed and a few labels (sha256, so it does not depend on the Python version or on hash randomisation)."""
    digest = hashlib.sha256("|".join(str(p) for p in (MASTER_SEED, *parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def planted_cells(ids: list[str]) -> list[tuple[str, BugClass]]:
    """All 24 (config, class) cells in a fixed order: the i-th cell is config i mod 3 with class i mod 8. The first 8 cells hold each
    class once, spread over the configs, so the 8 extra planted specs give every class exactly one more and the configs 3 / 3 / 2."""
    cells = [(ids[i % len(ids)], list(BugClass)[i % len(BugClass)]) for i in range(len(ids) * len(BugClass))]
    if len(set(cells)) != len(cells):
        raise ValueError("the cell order repeats a cell")
    return cells


def _row(spec: EpisodeSpec, brief) -> dict:
    return {"caller_brief": brief.model_dump(mode="json"), "spec": spec.model_dump(mode="json")}


def build_rows(configs: dict, ids: list[str]) -> list[dict]:
    """The 250 rows in file order: the planted specs round by round over the cells (so any prefix is spread over configs and classes),
    then the control specs round by round over the configs."""
    cells = planted_cells(ids)
    extra = PLANTED_TOTAL - PLANTED_PER_CELL * len(cells)
    if not 0 <= extra <= len(cells):
        raise ValueError(f"{PLANTED_TOTAL} planted specs do not fit {len(cells)} cells of {PLANTED_PER_CELL}")
    seen: dict[tuple[str, str], set[str]] = {}

    def one(cfg_id: str, target: BugClass | None, name: str) -> dict:
        spec_id = f"{cfg_id}-{name}"
        key = (cfg_id, target.value if target else "control")
        for attempt in range(ATTEMPTS):
            try:
                brief = make_brief(configs[cfg_id], target, derive(spec_id, "brief", attempt), TODAY)
            except ValueError:
                continue
            same = brief.model_dump_json(exclude={"seed"})
            if same in seen.setdefault(key, set()):
                continue
            seen[key].add(same)
            spec = EpisodeSpec(id=spec_id, config_id=cfg_id, planted=target, brief=brief.checker_brief(), seed=derive(spec_id, "agent"),
                               today=TODAY, max_caller_turns=MAX_CALLER_TURNS, max_tool_rounds=MAX_TOOL_ROUNDS)
            return _row(spec, brief)
        raise ValueError(f"no brief for {spec_id} after {ATTEMPTS} tries")

    rows = []
    for n in range(PLANTED_PER_CELL + (1 if extra else 0)):
        for i, (cfg_id, bug) in enumerate(cells):
            if n < PLANTED_PER_CELL or i < extra:
                rows.append(one(cfg_id, bug, f"{bug.value}-{n + 1:02d}"))
    per_config = [CONTROL_TOTAL // len(ids) + (j < CONTROL_TOTAL % len(ids)) for j in range(len(ids))]
    for n in range(max(per_config)):
        for j, cfg_id in enumerate(ids):
            if n < per_config[j]:
                rows.append(one(cfg_id, None, f"control-{n + 1:02d}"))
    return rows


def build_meta(rows: list[dict], paths: dict[str, Path]) -> dict:
    split: dict[str, dict] = {}
    for r in rows:
        s = split.setdefault(r["spec"]["config_id"], {"control": 0, "planted": 0, "by_class": {b.value: 0 for b in BugClass}})
        planted = r["spec"]["planted"]
        s["planted" if planted else "control"] += 1
        if planted:
            s["by_class"][planted] += 1
    return {
        "name": T.NAME,
        "master_seed": MASTER_SEED,
        "seed_rule": "seed = int(sha256('master_seed|spec_id|agent')[:4]) & 0x7fffffff; brief seed: 'master_seed|spec_id|brief|attempt', first attempt that builds and is new in its cell",
        "today": TODAY.isoformat(),
        "max_caller_turns": MAX_CALLER_TURNS,
        "max_tool_rounds": MAX_TOOL_ROUNDS,
        "counts": {"total": len(rows), "planted": sum(r["spec"]["planted"] is not None for r in rows),
                   "control": sum(r["spec"]["planted"] is None for r in rows)},
        "split": split,
        "heldout_configs": {cid: {"file": paths[cid].name, "sha256": T.sha256_bytes(paths[cid].read_bytes())} for cid in sorted(paths)},
        "builder": "tools/freeze_test.py",
    }


def dump(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def build(folder: Path = T.CONFIGS, proposal: Path = T.PROPOSAL) -> dict[str, bytes]:
    """The three files, as bytes, built from the held-out configs. Same inputs, same bytes."""
    ids = sorted(T.heldout_ids(proposal))
    configs = load_all(folder)
    every = {c.id: c for c in configs.values()}
    if missing := [i for i in ids if i not in every]:
        raise ValueError(f"held-out ids with no config: {missing}")
    paths = {cid: p for cid, p in T.config_paths(folder).items() if cid in ids}
    rows = build_rows(every, ids)
    jsonl = b"".join(dump(r) for r in rows)
    meta = (json.dumps(build_meta(rows, paths), sort_keys=True, indent=2) + "\n").encode()
    return {f"{T.NAME}.jsonl": jsonl, f"{T.NAME}.meta.json": meta, f"{T.NAME}.sha256": T.sha_text(jsonl, meta).encode()}


def check(folder: Path = T.DATA, configs: Path = T.CONFIGS, proposal: Path = T.PROPOSAL) -> list[str]:
    """Rebuild in memory and compare with the files on disk. The list of problems (empty = every byte matches)."""
    problems = []
    for name, want in build(configs, proposal).items():
        path = Path(folder) / name
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif path.read_bytes() != want:
            old = path.read_bytes().splitlines()
            first = next((i + 1 for i, (a, b) in enumerate(zip(old, want.splitlines())) if a != b), min(len(old), len(want.splitlines())) + 1)
            problems.append(f"{name}: differs from a fresh build (first differing line {first})")
    return problems


def table(meta: dict) -> str:
    classes = [b.value for b in BugClass]
    lines = [f"{'config':34} {'planted':>7} {'control':>7}  " + " ".join(f"{c[:6]:>6}" for c in classes)]
    for cid, s in sorted(meta["split"].items()):
        lines.append(f"{cid:34} {s['planted']:>7} {s['control']:>7}  " + " ".join(f"{s['by_class'][c]:>6}" for c in classes))
    total = {c: sum(s["by_class"][c] for s in meta["split"].values()) for c in classes}
    lines.append(f"{'all':34} {meta['counts']['planted']:>7} {meta['counts']['control']:>7}  " + " ".join(f"{total[c]:>6}" for c in classes))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", action="store_true", help="rebuild in memory and fail if the committed files differ")
    p.add_argument("--dir", type=Path, default=T.DATA, help="folder of the frozen files (default data/)")
    args = p.parse_args(argv)
    if args.check:
        if problems := check(args.dir):
            print("FAIL: the frozen test set is not what a fresh build gives:\n  " + "\n  ".join(problems))
            return 1
        meta = json.loads((args.dir / f"{T.NAME}.meta.json").read_text())
        print(f"OK: {meta['counts']['total']} specs, every byte matches a fresh build\n{(args.dir / f'{T.NAME}.sha256').read_text()}", end="")
        return 0
    files = build()
    if existing := [n for n in files if (args.dir / n).exists()]:
        print(f"refusing to overwrite a frozen test set ({', '.join(existing)}). Make a new name (v2) instead of re-freezing.")
        return 1
    args.dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.dir / name).write_bytes(data)
    meta = json.loads(files[f"{T.NAME}.meta.json"])
    print(table(meta) + f"\nmaster seed {MASTER_SEED}, today {TODAY}\n" + files[f"{T.NAME}.sha256"].decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
