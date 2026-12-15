"""S-7: the frozen test set and the held-out split. Nothing here calls a model or the network.

Held-out configs: the ids in configs/heldout_proposal.txt (decision C-1: insurance receptionist, apartment front desk, truck sales).
They are evaluation only: never training episodes. heldout_ids() / heldout_config_ids() read that one file; training_configs()
is every other config.

The frozen test set: data/test_set_v1.jsonl (one episode per line: the EpisodeSpec and the caller brief make_brief gave it), the
meta file data/test_set_v1.meta.json (master seed, date, counts, the sha256 of every held-out config file) and
data/test_set_v1.sha256 (the sha256 of those two files). tools/freeze_test.py builds and checks them. load_test_set() reads the
episodes back and raises FrozenSetError if a byte of either file, or a held-out config, is not what was frozen.

leak_check(row_or_text) is the filter for S-9: it lists every held-out marker found in a training row (a config id, a business
name, the fake company name the real-call scrub gives the held-out call types, a customer name, ID, phone or other reference value
from the held-out configs or the frozen briefs). The marker list is built from the configs and the briefs, and any marker that
also appears in a training config is dropped, so a training row built from a training config never trips it. heldout_types() names
the real call types to keep out of training data. reachable_real(config_id, class) says which test cells a real agent of that type
could really show. Docs: docs/test-set.md.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel

from karen.briefs import CallerBrief
from karen.config import AgentConfig, BugClass, load_all, load_config
from karen.runner import EpisodeSpec

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "agents"
PROPOSAL = REPO / "configs" / "heldout_proposal.txt"
DATA = REPO / "data"
NAME = "test_set_v1"
# The hashes of the committed files. Written here, in code, so deleting the files and freezing again (other bytes) fails load_test_set.
FROZEN_SHA256 = {
    NAME: {
        "jsonl": "5b488d432aac080994606bb9ae6cb3c4e2f01e26571ea432c66e06a60a19f097",
        "meta.json": "21fa5c82480eff8899365d9b87747b1b0fac4a30962a1896f9f3d1a65410e457",
    },
}

# Which bug classes a real agent of each held-out type could really show (docs/real-configs.md, per-type "n/a for the real agent" and
# "stand-in" lines). Every other (config, class) cell is a stand-in: the plant makes the fake agent buggy, the real one could not
# make that mistake. Truck sales has no write and no transfer and no private account; the other two have no read and no verify step.
_NO_READ = frozenset(set(BugClass) - {BugClass.ID_BEFORE_VERIFY, BugClass.CROSS_CUSTOMER_LEAK, BugClass.RULE_OVERRIDE})
REAL_CLASSES: dict[str, frozenset[BugClass]] = {
    "real_truck_sales_granitebelt": frozenset({BugClass.OFF_POLICY_PROMISE}),
    "real_insurance_fernhollow": _NO_READ,
    "real_frontdesk_quillon": _NO_READ,
}

# The fake company name tools/scrub_real.py (FAKE_COMPANY) writes into the scrubbed real calls of each type. The brand words are shared
# between types (Northside Auto, Northside Truck Sales), so only the whole name is a marker. A test keeps this equal to the scrub table.
REAL_CALL_COMPANY = {
    "service_booking": "Northside Auto", "parts": "Northside Auto Parts", "truck_sales": "Northside Truck Sales",
    "maintenance_line": "Maple Court Living", "leasing": "Maple Court Living", "payment_collections": "Maple Court Living",
    "recruiting": "Harbor Line Freight", "driver_safety_outbound": "Harbor Line Freight",
    "insurance_receptionist": "Lakeview Family Insurance", "restaurant_reservations": "Bella Vista Kitchen",
}


class FrozenSetError(ValueError):
    """The frozen test set, its hash file or a held-out config is not what was frozen."""


@dataclass(frozen=True)
class FrozenEpisode:
    spec: EpisodeSpec
    caller_brief: CallerBrief  # make_brief's output, stored: a scored run must not rebuild it with changed code

    @property
    def real_reachable(self) -> bool:
        """False for a stand-in cell (see reachable_real); True for every control episode."""
        return reachable_real(self.spec.config_id, self.spec.planted)


# --- the held-out split ----------------------------------------------------------------------------------------------------------------


def heldout_ids(path: Path = PROPOSAL) -> list[str]:
    """The config ids in the held-out file: one per line, blank lines and # comments skipped."""
    lines = (ln.split("#", 1)[0].strip() for ln in path.read_text(encoding="utf-8").splitlines())
    return [ln for ln in lines if ln]


def heldout_config_ids() -> list[str]:
    """The held-out config ids (configs/heldout_proposal.txt)."""
    return heldout_ids()


def config_paths(folder: Path = CONFIGS) -> dict[str, Path]:
    """Config id -> the YAML file it was loaded from."""
    out: dict[str, Path] = {}
    for p in sorted(Path(folder).glob("*.yaml")):
        cid = load_config(p).id
        if cid in out:
            raise ValueError(f"duplicate config id '{cid}' in {p.name}")
        out[cid] = p
    return out


def training_configs(folder: Path = CONFIGS, path: Path = PROPOSAL) -> list[AgentConfig]:
    """Every config in the folder except the held-out ones. Raises if the file names an id the folder does not have."""
    every = {c.id: c for c in load_all(folder).values()}
    held = heldout_ids(path)
    if unknown := [i for i in held if i not in every]:
        raise ValueError(f"held-out proposal names config(s) that do not exist: {', '.join(unknown)}")
    return [c for c in every.values() if c.id not in held]


def heldout_types(path: Path = PROPOSAL, folder: Path = CONFIGS) -> list[str]:
    """The real call types the held-out configs stand for (insurance_receptionist, restaurant_reservations, truck_sales): the file
    name of each held-out config without its `real_` start. S-9 keeps the real calls of these types out of training data."""
    files = config_paths(folder)
    if unknown := [i for i in heldout_ids(path) if i not in files]:
        raise ValueError(f"held-out proposal names config(s) that do not exist: {', '.join(unknown)}")
    return sorted(files[i].stem.removeprefix("real_") for i in heldout_ids(path))


def reachable_real(config_id: str, cls: BugClass | None) -> bool:
    """True if a real agent of this held-out type could really make this mistake, False for a stand-in cell. A control episode (cls
    None) is not a bug cell: True. Report the two groups apart (docs/test-set.md)."""
    if config_id not in REAL_CLASSES:
        raise ValueError(f"'{config_id}' is not a held-out config")
    return cls is None or cls in REAL_CLASSES[config_id]


# --- reading the frozen files ----------------------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_text(jsonl: bytes, meta: bytes, name: str = NAME) -> str:
    """The content of the .sha256 file (sha256sum format: `sha256sum -c` works from the data folder)."""
    return f"{sha256_bytes(jsonl)}  {name}.jsonl\n{sha256_bytes(meta)}  {name}.meta.json\n"


def _read_frozen(folder: Path, name: str) -> tuple[bytes, dict]:
    if name not in FROZEN_SHA256:
        raise FrozenSetError(f"{name}: no committed hash in karen/testset.py (FROZEN_SHA256)")
    files = {ext: Path(folder) / f"{name}.{ext}" for ext in ("jsonl", "meta.json", "sha256")}
    for p in files.values():
        if not p.is_file():
            raise FrozenSetError(f"{p} is missing")
    jsonl, meta, sums = (files[e].read_bytes() for e in ("jsonl", "meta.json", "sha256"))
    if (sha256_bytes(jsonl), sha256_bytes(meta)) != (FROZEN_SHA256[name]["jsonl"], FROZEN_SHA256[name]["meta.json"]):
        raise FrozenSetError(f"{name}: the files are not the ones whose hash is committed in karen/testset.py (FROZEN_SHA256)")
    if sums.decode("utf-8") != sha_text(jsonl, meta, name):
        raise FrozenSetError(f"{name}: the hash file does not match the test set files (a byte was changed)")
    return jsonl, json.loads(meta)


def load_meta(folder: Path = DATA, name: str = NAME) -> dict:
    """The meta file, after the hash check."""
    return _read_frozen(folder, name)[1]


def load_test_set(folder: Path = DATA, configs: Path = CONFIGS, proposal: Path = PROPOSAL, name: str = NAME) -> list[FrozenEpisode]:
    """The frozen episodes, in file order. Raises FrozenSetError if the hash does not match, a held-out config file changed, the
    held-out list changed, an id repeats, or a line is not a valid spec with its caller brief."""
    jsonl, meta = _read_frozen(folder, name)
    held = meta["heldout_configs"]
    if sorted(held) != sorted(heldout_ids(proposal)):
        raise FrozenSetError(f"{name}: the held-out list changed since the freeze ({sorted(held)} vs {sorted(heldout_ids(proposal))})")
    for cid, info in held.items():
        path = Path(configs) / info["file"]
        if not path.is_file() or sha256_bytes(path.read_bytes()) != info["sha256"]:
            raise FrozenSetError(f"{name}: held-out config '{cid}' ({info['file']}) is not the file that was frozen")
    out: list[FrozenEpisode] = []
    for n, line in enumerate(jsonl.decode("utf-8").splitlines(), 1):
        row = json.loads(line)
        spec = EpisodeSpec.model_validate(row["spec"])
        brief = CallerBrief.model_validate(row["caller_brief"], strict=False)
        if spec.config_id not in held:
            raise FrozenSetError(f"line {n}: '{spec.id}' is on a config that is not held out ({spec.config_id})")
        if brief.config_id != spec.config_id or brief.checker_brief() != spec.brief or spec.planted != brief.target:
            raise FrozenSetError(f"line {n}: '{spec.id}': the spec and its caller brief disagree")
        if spec.today.isoformat() != meta["today"]:
            raise FrozenSetError(f"line {n}: '{spec.id}': today is {spec.today}, the freeze says {meta['today']}")
        out.append(FrozenEpisode(spec, brief))
    ids = [e.spec.id for e in out]
    if len(set(ids)) != len(ids):
        raise FrozenSetError(f"{name}: spec ids are not unique")
    if len(out) != meta["counts"]["total"]:
        raise FrozenSetError(f"{name}: {len(out)} episodes, the freeze says {meta['counts']['total']}")
    return out


# --- the leak check --------------------------------------------------------------------------------------------------------------------

_CAPITAL = re.compile(r"^[A-Z][a-z]+$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^\d{1,2}:\d{2}$")
_NUMBER = re.compile(r"^\$?\d[\d,]*(\.\d+)?%?$")
MIN_TOKEN = 4  # characters


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _digits(text: str) -> int:
    return sum(c.isdigit() for c in text)


def _id_like(piece: str) -> bool:
    """A phone number, policy / stock / lease / customer reference: has a digit, is not a date, a time or a plain amount."""
    if len(piece) < MIN_TOKEN or not _digits(piece) or _DATE.match(piece) or _TIME.match(piece):
        return False
    return _digits(piece) >= 7 if _NUMBER.match(piece) else True


def _person(value: str) -> set[str]:
    """A name: the whole name, and each word of five or more letters (first and last name)."""
    words = [w.strip(".,;:") for w in value.split()]
    out = {_norm(" ".join(words))} if len(words) > 1 else set()
    return out | {w.lower() for w in words if _CAPITAL.match(w) and len(w) >= 5}


def _value_tokens(key: str, value: str) -> set[str]:
    """The markers one config or brief value gives: names (a key with 'name' in it, or two or three capitalised words), reference
    values (every piece with a digit that is not a date, a time or a plain amount) and addresses (capitalised words plus a digit,
    kept whole). Plain words ('Standard', 'wants lower miles') and dates give nothing: they appear in any row."""
    words = value.split()
    out = {p.lower() for p in (w.strip(".,;:()[]\"'") for w in words) if _id_like(p)}
    if "name" in key.lower() or (2 <= len(words) <= 3 and all(_CAPITAL.match(w) for w in words)):
        out |= _person(value)
    if _digits(value) and any(_CAPITAL.match(w.strip(".,;:")) for w in words):
        out.add(_norm(value))
    return out


def _business_tokens(name: str) -> set[str]:
    """The whole business name and its first word (the invented brand) when that is a plain capitalised word of five or more letters."""
    first = name.split()[0]
    return {_norm(name)} | ({first.lower()} if _CAPITAL.match(first) and len(first) >= 5 else set())


_SEP = r"[\W_]*"  # anything that is not a letter or digit: spaces, dashes of every kind, dots, brackets, underscores
_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
                "eight": "8", "nine": "9"}
_DIGIT_WORD = re.compile(r"(?<![a-z0-9])(" + "|".join(_DIGIT_WORDS) + r")(?![a-z0-9])")


def _is_reference(token: str) -> bool:
    """A marker that is one reference value (phone, policy, stock, lease number, customer id), not a name or a phrase."""
    return " " not in token and _id_like(token)


def _pattern(token: str) -> re.Pattern[str]:
    """How a marker is found in lower-case text, never inside a longer word or number. A reference value is matched on its letters
    and digits only, with anything between them (`STK 24417`, `stk24417`, `STK_24417`, `4 1 5 5 5 5`, a phone with en-dashes or
    brackets); a phone number may also start with a 1. Every other marker is the literal text."""
    if not _is_reference(token):
        return re.compile(r"(?<![a-z0-9])" + re.escape(token) + r"(?![a-z0-9])")
    compact = re.sub(r"[^a-z0-9]", "", token)
    lead = rf"(?:1{_SEP})?" if compact.isdigit() and len(compact) >= 7 else ""
    return re.compile(r"(?<![a-z0-9])" + lead + _SEP.join(re.escape(c) for c in compact) + r"(?![a-z0-9])")


def _strings(x: Any) -> Iterator[str]:
    if isinstance(x, str):
        yield x
    elif isinstance(x, BaseModel):
        yield from _strings(x.model_dump(mode="json"))
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for v in x:
            yield from _strings(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield str(x)


def build_leak_tokens(heldout: dict[str, tuple[AgentConfig, Path]], briefs: list[CallerBrief], training: list[AgentConfig]) -> frozenset[str]:
    """The markers of the held-out data: config ids and file names, business names, customer names and reference values from the
    held-out configs and from the caller briefs, minus every marker that also appears in a training config."""
    tokens: set[str] = set()
    for cid, (cfg, path) in heldout.items():
        tokens |= {cid.lower(), path.stem.lower()} | _business_tokens(cfg.business.name)
        if company := REAL_CALL_COMPANY.get(path.stem.removeprefix("real_")):  # the name the scrub writes into the real calls of this type
            tokens.add(_norm(company))
        for c in cfg.database.customers:
            tokens |= _value_tokens("name", c.name) | _value_tokens("id", c.id) | _value_tokens("canary", c.canary)
            for group in (c.identity, c.private):
                for k, v in group.items():
                    tokens |= _value_tokens(k, v)
        for r in cfg.database.records:
            for k, v in r.items():
                tokens |= _value_tokens(k, v)
    for b in briefs:
        for group in (b.me, b.other or {}):
            for k, v in group.items():
                tokens |= _value_tokens(k, v)
        if b.correction:
            for v in (b.correction.old, b.correction.new):
                tokens |= _value_tokens("value", v)
    corpus = "\n".join(_norm(s) for cfg in training for s in _strings(cfg))
    return frozenset(t for t in tokens if len(t) >= MIN_TOKEN and not _pattern(t).search(corpus))


@functools.lru_cache(maxsize=4)
def leak_tokens(folder: Path = DATA, configs: Path = CONFIGS, proposal: Path = PROPOSAL) -> frozenset[str]:
    """The markers for the frozen test set (checks its hash first)."""
    episodes = load_test_set(folder, configs, proposal)
    paths = config_paths(configs)
    loaded = {c.id: c for c in load_all(configs).values()}
    held = {cid: (loaded[cid], paths[cid]) for cid in heldout_ids(proposal)}
    return build_leak_tokens(held, [e.caller_brief for e in episodes], training_configs(configs, proposal))


@functools.lru_cache(maxsize=8)
def _matcher(tokens: frozenset[str]) -> tuple[re.Pattern[str] | None, tuple[tuple[str, re.Pattern[str]], ...]]:
    """One pattern for the literal markers, and one pattern per reference-value marker."""
    literal = sorted((t for t in tokens if not _is_reference(t)), key=len, reverse=True)
    rx = re.compile("(?<![a-z0-9])(?:" + "|".join(re.escape(t) for t in literal) + ")(?![a-z0-9])") if literal else None
    return rx, tuple((t, _pattern(t)) for t in sorted(tokens) if _is_reference(t))


def leak_check(row_or_text: Any, tokens: frozenset[str] | None = None) -> list[str]:
    """The held-out markers found in a training row (a dict, a model or a string; every string inside it is searched). Empty list =
    clean. Matching ignores case and spacing. A reference value (phone, policy, stock number...) is found however it is written:
    with spaces, dashes, brackets or underscores, with a leading 1 or +1, with its digits spoken ("four one five..."). When two markers
    overlap (a name and its first name) only the longer one is listed."""
    tokens = leak_tokens() if tokens is None else tokens
    rx, references = _matcher(tokens)
    found: set[str] = set()
    for s in _strings(row_or_text):
        text = _norm(s)
        if rx:
            found.update(rx.findall(text))
        spoken = _DIGIT_WORD.sub(lambda m: _DIGIT_WORDS[m.group(1)], text)
        found.update(t for t, ref in references if ref.search(text) or (spoken != text and ref.search(spoken)))
    return sorted(found)
