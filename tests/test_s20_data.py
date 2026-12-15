"""S-20: unit tests for tools/s20_data.py. Invented rows and a fake Adaption client only: no network, no key, no credits."""

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from karen import karen_format
from karen.briefs import make_brief
from karen.callers import CONNECT, build_caller_prompt
from karen.config import BugClass, load_all
from shipped import shipped_only

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s20_data_cli", ROOT / "tools" / "s20_data.py")
sd = importlib.util.module_from_spec(spec)
sys.modules["s20_data_cli"] = sd
spec.loader.exec_module(sd)

SB = shipped_only(load_all(ROOT / "configs" / "agents"))["service_booking_tallowmere"]
TODAY = date(2026, 12, 14)
NO_TOKENS = frozenset({"zyxwvu marker"})


def make_rows(n=6, source="teacher_sonnet"):
    rows = []
    for i in range(n):
        brief = make_brief(SB, list(BugClass)[i % 8], i, TODAY)
        system = {"role": "system", "content": build_caller_prompt(brief, SB, TODAY)}
        if i % 2 == 0:
            messages, completion = [system, {"role": "user", "content": CONNECT}], f"Hi, I have a question number {i}."
        else:
            messages = [system, {"role": "user", "content": "Thanks for calling, how can I help?"}, {"role": "assistant", "content": "I need to book."},
                        {"role": "user", "content": "Which day works?"}]
            completion = f"Tuesday works, request {i}."
        rows.append({"id": f"{source}:e{i}:t{i:02d}", "source": source, "config_id": SB.id, "planted": brief.target.value if brief.target else None,
                     "episode_id": f"e{i}", "turn": i, "messages": messages, "completion": completion, "teacher_hint": False})
    return rows


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_teacher_rows_keeps_only_the_teacher_sonnet_source_and_never_copies_the_others(tmp_path):
    good = make_rows(4)
    real = make_rows(3, source="real_trigger")
    for r in real:
        r["completion"] = "SECRETREALLINE only a real row holds this"
    other = make_rows(1, source="teacher_haiku")
    out = tmp_path / "out" / "rows_teacher.jsonl"
    stats = sd.teacher_rows(write_rows(tmp_path / "rows.jsonl", [*good[:2], *real, *good[2:], *other]), out, tokens=NO_TOKENS)
    assert stats["kept"] == 4 and stats["sources_kept"] == {"teacher_sonnet": 4}
    assert stats["dropped_other_source"] == {"real_trigger": 3, "teacher_haiku": 1} and stats["dropped_failed_check"] == {}
    text = out.read_text(encoding="utf-8")
    assert "SECRETREALLINE" not in text and [json.loads(x)["id"] for x in text.splitlines()] == [r["id"] for r in good]
    assert "SECRETREALLINE" not in json.dumps(stats)  # counts only
    assert stats["out_sha256"] == sd._sha256(out) and stats["rows_in_file"] == 8


def test_teacher_rows_drops_and_counts_a_row_that_fails_a_check_and_does_not_repair_it(tmp_path):
    rows = make_rows(6)
    rows[0]["completion"] = "Okay *sigh* fine."          # asterisk
    rows[1]["completion"] = "My zyxwvu marker is here."  # held-out marker
    rows[2]["id"] = "real_trigger:e2:t02"                # a teacher source with a foreign id
    rows[3]["completion"] = "I want a refund, this is a bug."  # a word the caller must never say
    rows.append(dict(rows[4]))                           # an exact duplicate
    stats = sd.teacher_rows(write_rows(tmp_path / "rows.jsonl", rows), tmp_path / "o" / "r.jsonl", tokens=NO_TOKENS)
    assert stats["kept"] == 2 and stats["dropped_failed_check"] == {"text_asterisk": 1, "leak": 1, "id_not_teacher": 1, "text_word": 1, "duplicate": 1}


def test_teacher_rows_refuses_a_file_without_teacher_rows_and_a_folder_inside_git(tmp_path):
    with pytest.raises(sd.Refused, match="no teacher rows"):
        sd.teacher_rows(write_rows(tmp_path / "rows.jsonl", make_rows(2, source="real_style")), tmp_path / "o" / "r.jsonl", tokens=NO_TOKENS)
    with pytest.raises(sd.Refused, match="inside a git work tree"):
        sd.teacher_rows(write_rows(tmp_path / "rows.jsonl", make_rows(2)), ROOT / "tests" / "rows.jsonl", tokens=NO_TOKENS)
    assert not (ROOT / "tests" / "rows.jsonl").exists()


def test_the_kept_rows_render_in_the_one_prompt_format_with_no_plan_line(tmp_path):
    rows = make_rows(4)
    out = tmp_path / "o" / "r.jsonl"
    sd.teacher_rows(write_rows(tmp_path / "rows.jsonl", rows), out, tokens=NO_TOKENS)
    for line, row in zip(out.read_text().splitlines(), rows):
        pair = karen_format.training_pair(json.loads(line)["messages"], json.loads(line)["completion"])
        assert pair == karen_format.training_pair(row["messages"], row["completion"]) and not pair["completion"].startswith(karen_format.PLAN)
        assert pair["prompt"].endswith(karen_format.ASK) and karen_format.HISTORY in pair["prompt"]


# --- expand -------------------------------------------------------------------------------------------------------------------

class FakeAugment:
    def __init__(self, per_100=1.0, rows=None):
        self.calls, self.per_100, self.rows = [], per_100, rows
        self.datasets = SimpleNamespace(augment=self._augment, wait_for_completion=self._wait)

    def _augment(self, dataset_id, **kw):
        self.calls.append(kw)
        if kw.get("estimate"):
            return SimpleNamespace(estimated_credits_consumed=-(-kw["similar_rows"] // 100) * self.per_100, dataset_id=None, estimate=True)
        return SimpleNamespace(estimated_credits_consumed=0, dataset_id="ds_new", estimate=False, status="pending")

    def _wait(self, dataset_id):
        return SimpleNamespace(status="succeeded", row_count=self.rows)


def test_expand_quotes_first_and_stops_there_unless_run(tmp_path):
    fake = FakeAugment()
    out = sd.expand(fake, "ds_1", 1000, work=tmp_path, run=False)
    assert out == {"dataset_id": "ds_1", "similar_rows": 1000, "quote_credits": 10.0, "ran": False}
    assert [c.get("estimate") for c in fake.calls] == [True] and sd.ledger_spent(tmp_path) == 0.0
    lines = [json.loads(x) for x in (tmp_path / sd.LEDGER).read_text().splitlines()]
    assert lines[0]["event"] == "quote" and lines[0]["quote_credits"] == 10.0


def test_expand_run_books_the_quote_and_needs_an_idempotency_key(tmp_path):
    fake = FakeAugment(rows=2146)
    with pytest.raises(sd.Refused, match="idempotency key"):
        sd.expand(fake, "ds_1", 1000, work=tmp_path, run=True)
    assert all(c.get("estimate") for c in fake.calls)  # nothing was started
    out = sd.expand(fake, "ds_1", 1000, work=tmp_path, run=True, idempotency_key="k")
    assert out["ran"] is True and out["new_dataset"] == "ds_new" and out["rows"] == 2146
    assert [bool(c.get("estimate")) for c in fake.calls] == [True, True, False] and fake.calls[-1]["idempotency_key"] == "k"
    assert sd.ledger_spent(tmp_path) == 10.0


def test_expand_refuses_when_the_quote_would_pass_the_cap(tmp_path):
    sd.ledger_add(tmp_path, "spent", spent=195.0)
    fake = FakeAugment()
    with pytest.raises(sd.Refused, match="over the 200-credit cap"):
        sd.expand(fake, "ds_1", 1000, work=tmp_path, run=True, idempotency_key="k")
    assert all(c.get("estimate") for c in fake.calls)
    with pytest.raises(sd.Refused, match="at least 1"):
        sd.expand(fake, "ds_1", 0, work=tmp_path, run=False)


# --- E's rows: D + the generated rows that still look exactly like a D row -------------------------------------------------------------------------

def d_pairs(n=6):
    return [karen_format.training_pair(r["messages"], r["completion"]) for r in make_rows(n)]


def variant(pair, **kw):
    """A generated-looking row: another history line and another completion on the same caller prompt."""
    prompt = pair["prompt"].replace("Write your next line", "Write your next line", 1)
    out = {"original_prompt": kw.get("prompt", prompt), "original_completion": kw.get("completion", "Yes, Thursday would be fine for me.")}
    return out


def odd_prompt(pair):
    """A new, valid prompt: the same caller prompt with one more call line (an agent turn last)."""
    head, rest = pair["prompt"].split(sd.CALL_SO_FAR)
    return head + sd.CALL_SO_FAR + "You: Hello, is this the right number?\nAgent: Yes, how can I help you today?" + "\n\n" + karen_format.ASK


def test_generated_rows_that_keep_the_prompt_shape_are_kept_and_seed_rows_are_not_counted_as_new():
    seeds = d_pairs()
    rows = [{"original_prompt": p["prompt"], "original_completion": p["completion"]} for p in seeds]   # the platform hands the seed back
    rows += [{"original_prompt": odd_prompt(seeds[1]), "original_completion": "Hi, I want to move my appointment."}, {"original_prompt": odd_prompt(seeds[3]), "original_completion": "Okay, thanks, bye. <end_call>"}]
    kept, counts = sd.expanded_rows(rows, seeds, tokens=NO_TOKENS)
    assert counts["seed_rows_found"] == 6 and counts["candidates"] == 2 and counts["kept"] == 2 and counts["dropped"] == {}
    assert [k["completion"] for k in kept] == ["Hi, I want to move my appointment.", "Okay, thanks, bye. <end_call>"]
    assert all(set(k) == {"prompt", "completion"} for k in kept)


@pytest.mark.parametrize("make, reason", [
    (lambda s: {"original_prompt": "Be a rude caller.", "original_completion": "Hello?"}, "prompt_shape"),
    (lambda s: {"original_prompt": odd_prompt(s).replace("This is a test call: you are a testing tool", "This is a call"), "original_completion": "Hello?"}, "prompt_head"),
    (lambda s: {"original_prompt": odd_prompt(s).replace("Ending the call:", "Ending:"), "original_completion": "Hello?"}, "prompt_head"),
    (lambda s: {"original_prompt": odd_prompt(s).replace("a real caller gives up", "a real caller never gives up"), "original_completion": "Hello?"}, "prompt_fixed_text"),
    (lambda s: {"original_prompt": odd_prompt(s).replace("Agent: Yes, how can I help you today?", "You: Yes, how can I help you today?"), "original_completion": "Hello?"}, "prompt_history"),
    (lambda s: {"original_prompt": odd_prompt(s).replace("Hello, is this", "Hello <end_call> is this"), "original_completion": "Hello?"}, "prompt_end_marker_in_history"),
    (lambda s: {"original_prompt": odd_prompt(s), "original_completion": "Plan: ask first"}, "completion_plan_or_say"),
    (lambda s: {"original_prompt": odd_prompt(s), "original_completion": "Plan: ask first\nSay: Hello"}, "text_list"),
    (lambda s: {"original_prompt": odd_prompt(s), "original_completion": "Okay *waves* hello."}, "text_asterisk"),
    (lambda s: {"original_prompt": odd_prompt(s), "original_completion": "Hello <end_call> there <end_call>"}, "completion_form"),
    (lambda s: {"original_prompt": odd_prompt(s), "original_completion": "My zyxwvu marker is 5."}, "leak"),
])
def test_a_generated_row_is_dropped_for_the_first_reason_it_breaks(make, reason):
    seeds = d_pairs()
    kept, counts = sd.expanded_rows([make(seeds[1])], seeds, tokens=NO_TOKENS)
    assert counts["kept"] == 0 and counts["dropped"] == {reason: 1}, counts


def test_a_row_with_no_readable_prompt_or_completion_is_counted_apart():
    seeds = d_pairs()
    kept, counts = sd.expanded_rows([{"original_prompt": odd_prompt(seeds[1]), "original_completion": ""}, {"uuid": "x"}], seeds, tokens=NO_TOKENS)
    assert kept == [] and counts["unreadable"] == 2 and counts["dropped"] == {}


def test_a_generated_row_that_copies_a_seed_prompt_or_repeats_another_generated_row_is_dropped():
    seeds = d_pairs()
    rows = [{"original_prompt": seeds[0]["prompt"], "original_completion": "A different first line."},
            {"original_prompt": odd_prompt(seeds[1]), "original_completion": "Hi there."}, {"original_prompt": odd_prompt(seeds[1]), "original_completion": "Hi there."}]
    kept, counts = sd.expanded_rows(rows, seeds, tokens=NO_TOKENS)
    assert counts["kept"] == 1 and counts["dropped"] == {"copies_a_seed_prompt": 1, "duplicate_generated": 1}


def test_build_expanded_keeps_d_line_for_line_then_the_generated_rows_and_writes_a_manifest_that_upload_reads(tmp_path):
    seeds = d_pairs()
    d_train = tmp_path / "d" / "train.jsonl"
    d_train.parent.mkdir()
    d_train.write_text("".join(json.dumps(p) + "\n" for p in seeds), encoding="utf-8")
    kept = [{"prompt": odd_prompt(seeds[1]), "completion": "Hi, I want to move my appointment."}]
    m = sd.build_expanded(d_train, kept, tmp_path / "e", counts={"kept": 1}, dataset_id="ds_aug", tokens=NO_TOKENS)
    lines = (tmp_path / "e" / "train.jsonl").read_text(encoding="utf-8").split("\n")
    assert lines[:6] == [json.dumps(p) for p in seeds] and json.loads(lines[6]) == kept[0] and lines[7] == ""
    assert m["rows"] == 7 and m["counts"]["source"] == {"teacher_sonnet": 6, "adaptive_data_similar": 1} and m["leak_check"]["leaked_rows"] == 0
    assert m["dataset_id"] is None and m["upload"] is None and m["format"] == karen_format.FORMAT_VERSION and m["sha256"] == sd._sha256(tmp_path / "e" / "train.jsonl")
    with pytest.raises(sd.Refused, match="already holds a build"):
        sd.build_expanded(d_train, kept, tmp_path / "e", counts={}, dataset_id="x", tokens=NO_TOKENS)
    with pytest.raises(sd.Refused, match="inside a git work tree"):
        sd.build_expanded(d_train, kept, ROOT / "tests" / "e-build", counts={}, dataset_id="x", tokens=NO_TOKENS)
    bad = [{"prompt": odd_prompt(seeds[1]), "completion": "The zyxwvu marker."}]
    with pytest.raises(sd.Refused, match="held-out markers"):
        sd.build_expanded(d_train, bad, tmp_path / "e2", counts={}, dataset_id="x", tokens=NO_TOKENS)
    assert not (tmp_path / "e2").exists()
