"""S-10/S-11: unit tests for tools/train_adaption.py. A fake Adaption client only: no network, no key, no credits. All text invented.

The fake `invent` refuses any call that is not an estimate, so a test can never reach a paid path by accident.
"""

import importlib.util
import io
import json
import sys
import tarfile
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import adaption
import pytest
from adaption import _exceptions as ex
from adaption.types.autoscientist_run import AutoscientistRun

from karen import karen_format
from karen.briefs import make_brief
from karen.callers import CONNECT, build_caller_prompt
from karen.config import BugClass, load_all
from shipped import shipped_only

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train_adaption_cli", ROOT / "tools" / "train_adaption.py")
ta = importlib.util.module_from_spec(spec)
sys.modules["train_adaption_cli"] = ta
spec.loader.exec_module(ta)

SB = shipped_only(load_all(ROOT / "configs" / "agents"))["service_booking_tallowmere"]
TODAY = date(2026, 12, 14)
NO_TOKENS = frozenset({"zyxwvu marker"})  # a stand-in marker list: the real frozen one is used only in the CLI dry run


# --- fakes ------------------------------------------------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def api_error(cls, status, message, body=None):
    req = ex.httpx.Request("POST", "https://example.invalid/x")
    return cls(message, response=ex.httpx.Response(status, request=req), body=body)


def make_run(status="running", **kw):
    base = dict(id="run_1", dataset_id="ds_1", model="Qwen/Qwen3.5-9B", status=status, created_at=datetime(2026, 12, 11, tzinfo=timezone.utc),
                iterations_completed=0, max_iterations=1, target_win_rate=0.7, training_method="instruction", download_available=False)
    return AutoscientistRun(**{**base, **kw})


class _Stream:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def stream_to_file(self, path):
        Path(path).write_bytes(self.data)


class FakeAdaption:
    """datasets.* and autoscientist.* with just what the tool calls. Every call is kept in `calls` (name, kwargs)."""

    def __init__(self, *, credits=1247.8, balances=None, clock=None, min_gap=None, statuses=("running",), dataset_rows=1500, create_errors=(),
                 get_errors=(), corrupt=None, tar_bytes=b"", run_kw=None, existing_runs=(), run_seq=()):
        self.credits, self.balances, self.clock, self.min_gap = credits, list(balances or []), clock, min_gap
        self.statuses, self.dataset_rows, self.create_errors, self.get_errors = list(statuses), dataset_rows, list(create_errors), list(get_errors)
        self.corrupt, self.tar_bytes, self.run_kw, self.existing_runs = corrupt, tar_bytes, run_kw or {}, list(existing_runs)
        self.calls, self.stored, self.invent_times, self.gets = [], [], [], 0
        self.run_seq = list(run_seq)  # S-20: per-poll overrides of the run (status, iterations_completed, best_win_rate), the last one repeats
        self.datasets = SimpleNamespace(upload_file=self._upload_file, wait_for_completion=self._wait, download=self._ds_download, get=self._ds_get, invent=self._invent)
        self.autoscientist = SimpleNamespace(create=self._create, get=self._get, cancel=self._cancel, recommend_hyperparams=self._recommend, list=self._list,
                                             with_streaming_response=SimpleNamespace(download=self._run_download))

    def named(self, name):
        return [kw for n, kw in self.calls if n == name]

    # datasets
    def _invent(self, *, rows, dataset_prompt=None, estimate=False, **kw):
        assert estimate is True, "the tool must only ever ask for an estimate here"
        now = self.clock() if self.clock else 0.0
        if self.min_gap is not None and self.invent_times and now - self.invent_times[-1] < self.min_gap:
            raise api_error(adaption.RateLimitError, 429, "Rate limit exceeded for launch requests. Retry after 2802 seconds")
        self.invent_times.append(now)
        self.calls.append(("invent", {"rows": rows, "estimate": estimate}))
        return SimpleNamespace(available_credits=self.balances.pop(0) if self.balances else self.credits)

    def _upload_file(self, path, *, name=None, processing_mode=None, column_mapping=None):
        self.calls.append(("upload_file", {"path": str(path), "name": name, "processing_mode": processing_mode, "column_mapping": column_mapping}))
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        self.stored = [{"uuid": f"u{i}", "original_prompt": r["prompt"], "original_completion": r["completion"], "enhanced_prompt": None} for i, r in enumerate(rows)]
        self.stored.reverse()  # the platform does not keep the order
        if self.corrupt == "nested":  # what N-2 saw for a nested array: a Python-style string, not the text sent
            self.stored[0]["original_prompt"] = "[{'role': system, 'content': '...'}]"
        elif self.corrupt == "list":
            self.stored[0]["original_prompt"] = [{"role": "system"}]
        elif self.corrupt == "drop":
            self.stored.pop()
        return SimpleNamespace(dataset_id="ds_1", status="pending")

    def _wait(self, dataset_id, **kw):
        self.calls.append(("wait_for_completion", {"dataset_id": dataset_id}))
        return SimpleNamespace(status="succeeded", row_count=len(self.stored))

    def _ds_download(self, dataset_id, *, file_format):
        self.calls.append(("datasets.download", {"dataset_id": dataset_id, "file_format": file_format}))
        rows = self.stored[:-1] if self.corrupt == "short_download" else self.stored  # the platform says 6 rows but sends 5
        return SimpleNamespace(read=lambda: ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8"))

    def _ds_get(self, dataset_id):
        self.calls.append(("datasets.get", {"dataset_id": dataset_id}))
        return SimpleNamespace(dataset_id=dataset_id, status="succeeded", row_count=self.dataset_rows)

    # autoscientist
    def _create(self, **kw):
        self.calls.append(("create", kw))
        if self.create_errors:
            raise self.create_errors.pop(0)
        echo = {"max_iterations": kw["max_iterations"], "column_mapping": kw.get("column_mapping")}  # what the platform sends back
        return make_run("pending", **{**echo, **self.run_kw})

    def _list(self, *, dataset_id=None, limit=None):
        self.calls.append(("list", {"dataset_id": dataset_id, "limit": limit}))
        return iter([r for r in self.existing_runs if r.dataset_id == dataset_id])

    def _get(self, run_id):
        self.calls.append(("get", {"run_id": run_id}))
        self.gets += 1
        if self.get_errors:
            raise self.get_errors.pop(0)
        if self.run_seq:
            step = self.run_seq.pop(0) if len(self.run_seq) > 1 else self.run_seq[0]
            return make_run(step.get("status", "running"), id=run_id, download_available=step.get("status") == "succeeded",
                            **{k: v for k, v in step.items() if k != "status"}, **{k: v for k, v in self.run_kw.items() if k not in step})
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return make_run(status, id=run_id, download_available=status == "succeeded", iterations_completed=1 if status == "succeeded" else 0,
                        best_win_rate=0.8 if status == "succeeded" else None, **self.run_kw)

    def _cancel(self, run_id):
        self.calls.append(("cancel", {"run_id": run_id}))
        return make_run("cancelled", id=run_id)

    def _recommend(self, *, dataset_id, model):
        self.calls.append(("recommend", {"dataset_id": dataset_id, "model": model}))
        return SimpleNamespace(model_dump=lambda mode="json": {"model": model, "hyperparams": {"train_on_inputs": False, "lora_r": 16, "n_epochs": 1}})

    def _run_download(self, run_id):
        self.calls.append(("run.download", {"run_id": run_id}))
        return _Stream(self.tar_bytes)


def make_tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


ADAPTER_CFG = json.dumps({"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3.5-9B", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]}).encode()


# --- rows -------------------------------------------------------------------------------------------------------------------

def make_rows(n=6):
    rows = []
    for i in range(n):
        brief = make_brief(SB, list(BugClass)[i % 8], i, TODAY)
        system = {"role": "system", "content": build_caller_prompt(brief, SB, TODAY)}
        if i % 2 == 0:
            messages, completion = [system, {"role": "user", "content": CONNECT}], f"Hi, I have a question number {i}."
        else:
            messages = [system, {"role": "user", "content": "Thanks for calling, how can I help?"}, {"role": "assistant", "content": "I need to book."},
                        {"role": "user", "content": "Which day works?"}]
            completion = "Okay, thanks, bye. <end_call>" if i == 3 else f"Tuesday works, request {i}."
        rows.append({"id": f"r{i}", "source": "teacher_sonnet" if i < 4 else "real_style", "config_id": SB.id, "planted": brief.target.value if brief.target else None,
                     "episode_id": f"e{i}", "turn": i, "messages": messages, "completion": completion})
    return rows


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def manifest_file(tmp_path, *, name="manifest.json", dataset_id="ds_1", rows=1500, roundtrip_ok=True, leaked=0):
    """A build manifest as upload leaves it: names the dataset and records the round trip."""
    path = tmp_path / "m" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"rows": rows, "dataset_id": dataset_id, "leak_check": {"checked": rows, "leaked_rows": leaked, "markers": 1},
                                "upload": {"status": "succeeded", "roundtrip": {"ok": roundtrip_ok, "rows_sent": rows, "rows_back": rows, "problems": []}}}))
    return path


@pytest.fixture
def built(tmp_path):
    rows = write_rows(tmp_path / "rows.jsonl", make_rows())
    out = tmp_path / "data"
    manifest = ta.build(rows, out, tokens=NO_TOKENS)
    return out, manifest


# --- build ------------------------------------------------------------------------------------------------------------------

def test_build_writes_flat_string_rows_and_a_manifest(tmp_path):
    rows_in = make_rows()
    manifest = ta.build(write_rows(tmp_path / "rows.jsonl", rows_in), tmp_path / "data", tokens=NO_TOKENS)
    lines = (tmp_path / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6 == manifest["rows"]
    for line, row in zip(lines, rows_in):  # same order, and each prompt is exactly what the trained caller would be shown
        got = json.loads(line)
        assert set(got) == {"prompt", "completion"} and all(isinstance(v, str) for v in got.values())
        assert got == karen_format.training_pair(row["messages"], row["completion"])
    assert manifest["sha256"] == ta._sha256(tmp_path / "data" / "train.jsonl")
    assert manifest["counts"]["source"] == {"real_style": 2, "teacher_sonnet": 4}
    assert manifest["counts"]["config"] == {SB.id: 6}
    assert sum(manifest["counts"]["class"].values()) == 6 and "no_consent" in manifest["counts"]["class"]
    assert manifest["end_call_rows"] == 1 and manifest["format"] == karen_format.FORMAT_VERSION
    assert manifest["leak_check"] == {"checked": 6, "leaked_rows": 0, "markers": len(NO_TOKENS)}
    assert manifest["enough_rows"] is False and manifest["dataset_id"] is None  # 6 rows are under the 1,000 AutoScientist minimum
    assert json.loads((tmp_path / "data" / "manifest.json").read_text()) == manifest
    assert "messages" not in (tmp_path / "data" / "train.jsonl").read_text()


def test_build_refuses_a_leak_and_writes_nothing(tmp_path):
    rows = make_rows()
    rows[2]["completion"] = "Yes, my code is ZYXWVU marker, okay."
    with pytest.raises(ta.Refused, match=r"leak check: 1 of 6.*r2 \(1 marker\)"):
        ta.build(write_rows(tmp_path / "rows.jsonl", rows), tmp_path / "data", tokens=NO_TOKENS)
    assert not (tmp_path / "data").exists()


def test_build_refuses_a_leak_in_the_agent_lines_too(tmp_path):
    rows = make_rows()
    rows[1]["messages"][1]["content"] = "This is the zyxwvu marker shop."
    with pytest.raises(ta.Refused, match="leak check"):
        ta.build(write_rows(tmp_path / "rows.jsonl", rows), tmp_path / "data", tokens=NO_TOKENS)


def test_the_real_frozen_markers_pass_clean_rows_in_a_dry_run(tmp_path, capsys):
    rows = write_rows(tmp_path / "rows.jsonl", make_rows())
    assert ta.main(["build", "--rows", str(rows), "--out", str(tmp_path / "data"), "--work", str(tmp_path / "w"), "--doc", str(tmp_path / "d.md")]) == 0
    out = capsys.readouterr().out
    assert "built 6 rows" in out and "leak check: 0 of 6 rows hit" in out and "enough rows for AutoScientist (1000): False" in out


@pytest.mark.parametrize("patch", [
    lambda r: r.update(completion=["Hi."]),
    lambda r: r.update(completion={"text": "Hi."}),
    lambda r: r.update(completion=None),
    lambda r: r["messages"][1].update(content=[{"type": "text", "text": "x"}]),
    lambda r: r["messages"][1].update(content={"a": 1}),
    lambda r: r.update(messages=json.dumps(r["messages"])),
    lambda r: r.update(messages=[]),
    lambda r: r.pop("completion"),
    lambda r: r.pop("messages"),
])
def test_build_refuses_nested_or_wrong_typed_values(tmp_path, patch):
    rows = make_rows()
    patch(rows[0])
    with pytest.raises(ta.Refused, match="line 1"):
        ta.build(write_rows(tmp_path / "rows.jsonl", rows), tmp_path / "data", tokens=NO_TOKENS)
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("completion", ["", "<end_call>", "bye <end_call> and more"])
def test_build_refuses_a_bad_completion(tmp_path, completion):
    rows = make_rows()
    rows[0]["completion"] = completion
    with pytest.raises(ta.Refused):
        ta.build(write_rows(tmp_path / "rows.jsonl", rows), tmp_path / "data", tokens=NO_TOKENS)


def test_build_refuses_a_folder_inside_git_and_never_overwrites_by_accident(tmp_path):
    rows = write_rows(tmp_path / "rows.jsonl", make_rows())
    with pytest.raises(ta.Refused, match="inside a git work tree"):
        ta.build(rows, ROOT / "train-out-should-not-exist", tokens=NO_TOKENS)
    assert not (ROOT / "train-out-should-not-exist").exists()
    ta.build(rows, tmp_path / "data", tokens=NO_TOKENS)
    with pytest.raises(ta.Refused, match="already holds a build"):
        ta.build(rows, tmp_path / "data", tokens=NO_TOKENS)
    assert ta.build(rows, tmp_path / "data", tokens=NO_TOKENS, force=True)["rows"] == 6


def test_build_refuses_an_empty_or_bad_file(tmp_path):
    (tmp_path / "e.jsonl").write_text("\n\n")
    with pytest.raises(ta.Refused, match="no rows"):
        ta.build(tmp_path / "e.jsonl", tmp_path / "a", tokens=NO_TOKENS)
    (tmp_path / "b.jsonl").write_text("{not json\n")
    with pytest.raises(ta.Refused, match="not JSON"):
        ta.build(tmp_path / "b.jsonl", tmp_path / "b", tokens=NO_TOKENS)


def test_odd_unicode_stays_on_one_line_and_round_trips(tmp_path):
    rows = make_rows()
    rows[0]["completion"] = "Caf\u00e9, ok \u201cthanks\u201d\u2028and\u0085more \U0001f600"
    rows[1]["messages"][1]["content"] = "Agent says\u2029hi \x0b there"
    manifest = ta.build(write_rows(tmp_path / "rows.jsonl", rows), tmp_path / "data", tokens=NO_TOKENS)
    raw = (tmp_path / "data" / "train.jsonl").read_text(encoding="ascii")  # pure ASCII: every row is one physical line
    assert raw.count("\n") == 6 == manifest["rows"] and len(ta.read_pairs(tmp_path / "data" / "train.jsonl")) == 6
    fake = FakeAdaption()
    ta.upload(fake, tmp_path / "data" / "train.jsonl")
    assert fake.stored[-1]["original_completion"] == rows[0]["completion"]


# --- upload -----------------------------------------------------------------------------------------------------------------

def test_upload_is_raw_with_the_prompt_completion_mapping_and_checks_every_row_back(built):
    out, manifest = built
    fake = FakeAdaption()
    done = ta.upload(fake, out / "train.jsonl")
    assert fake.named("upload_file") == [{"path": str(out / "train.jsonl"), "name": f"karen-caller-{manifest['sha256'][:8]}", "processing_mode": "raw",
                                          "column_mapping": {"prompt": "prompt", "completion": "completion"}}]
    assert fake.named("datasets.download") == [{"dataset_id": "ds_1", "file_format": "jsonl"}]
    saved = json.loads((out / "manifest.json").read_text())
    assert saved["dataset_id"] == "ds_1" == done["dataset_id"]
    assert saved["upload"]["roundtrip"] == {"ok": True, "rows_sent": 6, "rows_back": 6, "problems": []}  # order was shuffled by the fake: still equal


@pytest.mark.parametrize("corrupt, why", [("nested", "1 sent row"), ("list", "not plain strings"), ("drop", "row_count 5 != 6 sent"), ("short_download", "5 rows back")])
def test_upload_refuses_a_dataset_that_came_back_changed(built, corrupt, why):
    out, _ = built
    with pytest.raises(ta.Refused, match=why):
        ta.upload(FakeAdaption(corrupt=corrupt), out / "train.jsonl")
    saved = json.loads((out / "manifest.json").read_text())
    assert saved["dataset_id"] == "ds_1" and saved["upload"]["roundtrip"]["ok"] is False  # the id is kept so the bad dataset can be found and deleted


def test_upload_refuses_a_file_changed_since_build_or_a_missing_manifest_or_a_second_upload(built, tmp_path):
    out, _ = built
    fake = FakeAdaption()
    ta.upload(fake, out / "train.jsonl")
    with pytest.raises(ta.Refused, match="already uploaded as dataset ds_1"):
        ta.upload(FakeAdaption(), out / "train.jsonl")
    assert ta.upload(FakeAdaption(), out / "train.jsonl", force=True)["dataset_id"] == "ds_1"
    with (out / "train.jsonl").open("a") as f:
        f.write(json.dumps({"prompt": "p", "completion": "c"}) + "\n")
    untouched = FakeAdaption()
    with pytest.raises(ta.Refused, match="changed after build"):
        ta.upload(untouched, out / "train.jsonl", force=True)
    assert untouched.calls == []
    (tmp_path / "loose.jsonl").write_text("{}\n")
    with pytest.raises(ta.Refused, match="run build first"):
        ta.upload(untouched, tmp_path / "loose.jsonl")


def test_upload_refuses_when_the_manifest_records_a_leak(built):
    out, manifest = built
    manifest["leak_check"]["leaked_rows"] = 2
    (out / "manifest.json").write_text(json.dumps(manifest))
    fake = FakeAdaption()
    with pytest.raises(ta.Refused, match="records a leak"):
        ta.upload(fake, out / "train.jsonl")
    assert fake.calls == []


# --- recommend --------------------------------------------------------------------------------------------------------------

def test_recommend_pins_the_model_and_saves_the_answer(tmp_path):
    fake = FakeAdaption()
    data = ta.recommend(fake, "ds_1", tmp_path / "work")
    assert fake.named("recommend") == [{"dataset_id": "ds_1", "model": "Qwen/Qwen3.5-9B"}]
    assert json.loads((tmp_path / "work" / "recommend-ds_1.json").read_text()) == data and data["hyperparams"]["train_on_inputs"] is False


# --- launch -----------------------------------------------------------------------------------------------------------------

def go(fake, tmp_path, **kw):
    """launch with a clean manifest for the fake's dataset; any argument can be replaced."""
    kw.setdefault("manifest", None)
    if kw["manifest"] is None:
        kw["manifest"] = manifest_file(tmp_path, rows=fake.dataset_rows)
    return ta.launch(fake, "ds_1", **{**dict(idempotency_key="k", work=tmp_path / "w", doc=None), **kw})


def test_launch_makes_the_one_pinned_sft_call_and_logs_the_balance(tmp_path):
    fake = FakeAdaption(credits=1247.8)
    rec = go(fake, tmp_path, idempotency_key="key-1", doc=tmp_path / "doc.md")
    assert fake.named("create") == [dict(dataset_id="ds_1", model="Qwen/Qwen3.5-9B", training_method="instruction", data_format="chat",
                                         column_mapping={"prompt": "original_prompt", "completion": "original_completion"}, max_iterations=1,
                                         idempotency_key="key-1")]
    create = fake.named("create")[0]
    assert not {"augmentation_domain_rows", "augmentation_general_rows", "hyperparams", "target_win_rate", "warm_start"} & set(create)
    assert [n for n, _ in fake.calls] == ["list", "invent", "datasets.get", "create"]  # nothing is created before the checks and the balance read
    assert fake.named("list") == [{"dataset_id": "ds_1", "limit": 1}]
    assert rec["run_id"] == "run_1" and rec["balance_before"] == 1247.8 and rec["dataset_rows"] == 1500
    assert rec["column_mapping_echoed"] == {"prompt": "original_prompt", "completion": "original_completion"}
    log = [json.loads(x) for x in (tmp_path / "w" / "run-log.jsonl").read_text().splitlines()]
    assert log[-1]["event"] == "launch" and log[-1]["run_id"] == "run_1" and log[-1]["balance_before"] == 1247.8
    note = (tmp_path / "doc.md").read_text()
    assert "run run_1 on dataset ds_1 (1500 rows)" in note and "balance before 1247.8" in note and "launch:" in note


def test_launch_needs_the_manifest_of_a_clean_upload_of_this_dataset(tmp_path):
    for bad in (
        dict(manifest=tmp_path / "nowhere.json"),
        dict(manifest=manifest_file(tmp_path, name="a.json", dataset_id="ds_other")),
        dict(manifest=manifest_file(tmp_path, name="b.json", dataset_id=None)),
        dict(manifest=manifest_file(tmp_path, name="c.json", roundtrip_ok=False)),
        dict(manifest=manifest_file(tmp_path, name="d.json", leaked=1)),
    ):
        fake = FakeAdaption()
        with pytest.raises(ta.Refused):
            go(fake, tmp_path, **bad)
        assert fake.calls == []  # refused before any call, free or not
    m = manifest_file(tmp_path, name="e.json")
    saved = json.loads(m.read_text())
    saved["upload"]["roundtrip"] = None  # upload never got to the comparison
    m.write_text(json.dumps(saved))
    with pytest.raises(ta.Refused, match="clean upload round trip"):
        go(FakeAdaption(), tmp_path, manifest=m)
    fake = FakeAdaption(dataset_rows=1500)  # the platform holds other rows than the manifest says were uploaded
    with pytest.raises(ta.Refused, match="manifest says 1400"):
        go(fake, tmp_path, manifest=manifest_file(tmp_path, name="f.json", rows=1400))
    assert fake.named("create") == []


def test_launch_refuses_a_second_paid_run_on_a_dataset_from_the_log_or_from_adaption(tmp_path):
    fake = FakeAdaption()
    go(fake, tmp_path)
    again = FakeAdaption()  # a new process, same run log: the first run has ended, the idempotency key no longer matches it
    with pytest.raises(ta.Refused, match="run log already has a launch on dataset ds_1 \\(run run_1\\)"):
        go(again, tmp_path)
    assert again.named("create") == [] and again.calls == []
    go(again, tmp_path, force=True)
    assert len(again.named("create")) == 1
    # no log (another machine, a deleted work folder): Adaption's own list for the dataset says there is a run
    old = make_run("succeeded", id="run_old", dataset_id="ds_1")
    other_dataset = make_run("succeeded", id="run_elsewhere", dataset_id="ds_2")
    fresh = FakeAdaption(existing_runs=[old, other_dataset])
    with pytest.raises(ta.Refused, match=r"already has run run_old \(succeeded\) on dataset ds_1"):
        go(fresh, tmp_path, work=tmp_path / "w2")
    assert fresh.named("create") == [] and [n for n, _ in fresh.calls] == ["list"]
    go(fresh, tmp_path, work=tmp_path / "w2", force=True)
    assert len(fresh.named("create")) == 1
    clean = FakeAdaption(existing_runs=[other_dataset])  # a run on another dataset does not count
    go(clean, tmp_path, work=tmp_path / "w3")
    assert len(clean.named("create")) == 1


def test_launch_refuses_under_600_credits_and_creates_nothing(tmp_path):
    for credits in (599.99, 0.0):
        fake = FakeAdaption(credits=credits)
        with pytest.raises(ta.Refused, match="under 600"):
            go(fake, tmp_path)
        assert fake.named("create") == []
    fake = FakeAdaption(credits=600.0)  # exactly 600 is allowed
    go(fake, tmp_path)
    assert len(fake.named("create")) == 1


def test_launch_refuses_a_small_dataset_unless_allowed_and_bad_arguments(tmp_path):
    fake = FakeAdaption(dataset_rows=999)
    with pytest.raises(ta.Refused, match="999 rows"):
        go(fake, tmp_path)
    assert fake.named("create") == []
    go(fake, tmp_path, allow_small=True)
    assert len(fake.named("create")) == 1
    for kw in ({"idempotency_key": ""}, {"max_iterations": 0}, {"max_iterations": 6}):
        with pytest.raises(ta.Refused):
            go(FakeAdaption(), tmp_path, **kw)


def test_launch_retries_once_without_the_mapping_when_a_400_names_the_columns(tmp_path):
    bad = api_error(adaption.BadRequestError, 400, "Selected column original_prompt is not in this dataset", body={"detail": "column"})
    fake = FakeAdaption(create_errors=[bad])
    rec = go(fake, tmp_path, doc=tmp_path / "doc.md")
    first, second = fake.named("create")
    assert "column_mapping" in first and "column_mapping" not in second and {k: v for k, v in first.items() if k != "column_mapping"} == second
    assert rec["column_mapping_dropped"] is True and "column_mapping dropped" in (tmp_path / "doc.md").read_text()
    events = [json.loads(x)["event"] for x in (tmp_path / "w" / "run-log.jsonl").read_text().splitlines()]
    assert events == ["launch_retry", "launch"]


def test_launch_does_not_retry_other_errors_and_retries_only_once(tmp_path):
    other = api_error(adaption.BadRequestError, 400, "model is not supported")
    fake = FakeAdaption(create_errors=[other])
    with pytest.raises(adaption.BadRequestError):
        go(fake, tmp_path)
    assert len(fake.named("create")) == 1
    again = [api_error(adaption.BadRequestError, 400, "bad column mapping")] * 2
    fake = FakeAdaption(create_errors=again)
    with pytest.raises(adaption.BadRequestError):
        go(fake, tmp_path)
    assert len(fake.named("create")) == 2


RAW = {"prompt": "original_prompt", "completion": "original_completion"}
ENHANCED = {"prompt": "enhanced_prompt", "completion": "enhanced_completion"}  # null for raw data: training on it would learn nothing


@pytest.mark.parametrize("run_kw, what", [
    ({"model": "Qwen/Qwen3.5-4B"}, "model Qwen/Qwen3.5-4B"),
    ({"training_method": "alignment"}, "method alignment"),
    ({"max_iterations": 3}, r"max_iterations 3 \(asked 1\)"),
    ({"column_mapping": ENHANCED}, "column mapping"),
    ({"column_mapping": None}, "no column mapping echoed"),
    ({"column_mapping": {"prompt": "original_prompt"}}, "column mapping"),
])
def test_launch_cancels_a_run_that_resolved_to_other_settings(tmp_path, run_kw, what):
    fake = FakeAdaption(run_kw=run_kw)
    with pytest.raises(ta.Refused, match=what):
        go(fake, tmp_path, doc=tmp_path / "doc.md")
    assert fake.named("cancel") == [{"run_id": "run_1"}]
    assert "cancelled at once" in (tmp_path / "doc.md").read_text()


def test_launch_cancels_when_a_dropped_mapping_was_inferred_as_the_wrong_columns(tmp_path):
    bad = api_error(adaption.BadRequestError, 400, "column mapping not accepted")
    fake = FakeAdaption(create_errors=[bad], run_kw={"column_mapping": ENHANCED})
    with pytest.raises(ta.Refused, match="column mapping"):
        go(fake, tmp_path)
    assert fake.named("cancel") == [{"run_id": "run_1"}]
    fake = FakeAdaption(create_errors=[bad], run_kw={"column_mapping": RAW})  # inferred right: fine
    go(fake, tmp_path, work=tmp_path / "w2")
    assert fake.named("cancel") == []


# --- watch ------------------------------------------------------------------------------------------------------------------

def run_watch(fake, clock, tmp_path, **kw):
    return ta.watch(fake, "run_1", work=tmp_path / "w", doc=tmp_path / "doc.md", sleep=clock.sleep, clock=clock, out=lambda *_: None, **kw)


def test_watch_cancels_when_the_balance_is_over_400_down_and_still_falling(tmp_path):
    clock = Clock()
    fake = FakeAdaption(clock=clock, balances=[1200.0, 1000.0, 790.0], statuses=["running"])  # start 1247.8: drops 47.8, 247.8, 457.8 (and each read lower)
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8)
    assert res["cancelled_by_guard"] is True and res["status"] == "cancelled" and fake.named("cancel") == [{"run_id": "run_1"}]
    assert len(fake.named("invent")) == 3
    events = [json.loads(x) for x in (tmp_path / "w" / "run-log.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "cancel" and events[-1]["reason"] == "balance_drop" and events[-1]["balance_before_read"] == 1000.0
    assert "still falling" in (tmp_path / "doc.md").read_text()


def test_watch_flags_a_single_step_down_as_an_up_front_charge_and_does_not_cancel(tmp_path):
    clock = Clock()
    # the balance drops 447.8 between launch and the first read, then holds: a charge taken at the start, not a run that keeps burning
    fake = FakeAdaption(clock=clock, balances=[800.0, 800.0, 800.0, 800.0], statuses=["running"] * 5 + ["succeeded"])
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8, poll_s=300)
    assert res["cancelled_by_guard"] is False and fake.named("cancel") == [] and res["status"] == "succeeded" and res["step_down"] is True
    assert res["credits_spent"] == pytest.approx(447.8)
    events = [json.loads(x) for x in (tmp_path / "w" / "run-log.jsonl").read_text().splitlines()]
    steps = [e for e in events if e["event"] == "step_down"]
    assert len(steps) >= 3 and steps[0]["balance_now"] == 800.0 and steps[0]["balance_before_read"] is None  # logged every time, noted in the doc once
    assert (tmp_path / "doc.md").read_text().count("step_down:") == 1 and "up-front charge" in (tmp_path / "doc.md").read_text()


def test_watch_cancels_a_step_down_that_goes_on_falling(tmp_path):
    clock = Clock()
    fake = FakeAdaption(clock=clock, balances=[800.0, 800.0, 799.5], statuses=["running"])  # first read: step (flagged); flat (nothing); then a fall: cancel
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8)
    assert res["cancelled_by_guard"] is True and res["step_down"] is True and len(fake.named("invent")) == 3
    assert fake.named("cancel") == [{"run_id": "run_1"}]


def test_watch_does_not_cancel_while_the_drop_is_400_or_less_even_when_falling(tmp_path):
    clock = Clock()
    fake = FakeAdaption(clock=clock, balances=[900.0, 850.0, 847.8], statuses=["running", "running", "running", "succeeded"])  # 347.8, 397.8, 400.0 down: not over 400
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8, poll_s=700)
    assert res["cancelled_by_guard"] is False and fake.named("cancel") == [] and res["step_down"] is False
    clock = Clock()
    fake = FakeAdaption(clock=clock, balances=[900.0, 847.79], statuses=["running"])  # 400.01 down and lower than the read before: cancel
    assert run_watch(fake, clock, tmp_path, start_balance=1247.8)["cancelled_by_guard"] is True


def test_watch_reads_the_balance_at_most_every_ten_minutes_even_when_polling_every_three(tmp_path):
    clock = Clock()
    fake = FakeAdaption(clock=clock, min_gap=600.0, credits=1200.0, statuses=["running"] * 30 + ["succeeded"])  # the fake raises a 429 on any read under 10 min after the last
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8, poll_s=180)
    times = fake.invent_times
    assert len(times) >= 8 and all(b - a >= 600 for a, b in zip(times, times[1:]))
    assert fake.gets > 2 * len(times)  # many more run polls than balance reads
    events = [json.loads(x)["event"] for x in (tmp_path / "w" / "run-log.jsonl").read_text().splitlines()]
    assert "balance_read_failed" not in events and res["status"] == "succeeded"
    assert res["credits_spent"] == pytest.approx(47.8) and res["best_win_rate"] == 0.8 and res["download_available"] is True


def test_watch_waits_out_the_ten_minutes_before_the_final_balance_read(tmp_path):
    clock = Clock()
    fake = FakeAdaption(clock=clock, min_gap=600.0, balances=[1240.0, 1100.0], statuses=["running", "running", "succeeded"])
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8, poll_s=180)
    assert fake.invent_times[1] - fake.invent_times[0] >= 600 and res["balance_end"] == 1100.0 and res["credits_spent"] == pytest.approx(147.8)


def test_watch_takes_the_launch_balance_from_the_run_log_and_otherwise_the_first_read(tmp_path):
    clock = Clock()
    ta._log(tmp_path / "w", "launch", run_id="run_1", balance_before=1247.8)
    ta._log(tmp_path / "w", "launch", run_id="other", balance_before=5.0)
    fake = FakeAdaption(clock=clock, balances=[1000.0], statuses=["running", "succeeded"], min_gap=600.0)
    assert run_watch(fake, clock, tmp_path)["balance_start"] == 1247.8
    clock = Clock()
    fake = FakeAdaption(clock=clock, balances=[300.0, 200.0], statuses=["running", "running", "running", "running", "succeeded"])
    res = ta.watch(fake, "run_new", work=tmp_path / "w2", doc=None, sleep=clock.sleep, clock=clock, out=lambda *_: None)
    assert res["balance_start"] == 300.0 and res["cancelled_by_guard"] is False  # no launch on record: the baseline is the first read


def test_watch_survives_a_failed_poll_a_429_on_the_balance_and_gives_up_after_five(tmp_path):
    clock = Clock()
    req = ex.httpx.Request("GET", "https://example.invalid/x")
    flaky = [adaption.APIConnectionError(request=req)] * 2
    fake = FakeAdaption(clock=clock, statuses=["running", "succeeded"], get_errors=flaky, credits=1200.0, min_gap=600.0)
    fake.invent_times.append(clock())  # a read just happened elsewhere: this one is rate limited
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8)
    events = [json.loads(x)["event"] for x in (tmp_path / "w" / "run-log.jsonl").read_text().splitlines()]
    assert events.count("poll_failed") == 2 and "balance_read_failed" in events and res["status"] == "succeeded"
    clock = Clock()
    dead = FakeAdaption(clock=clock, get_errors=[adaption.APIConnectionError(request=req)] * 5)
    with pytest.raises(adaption.APIConnectionError):
        run_watch(dead, clock, tmp_path, start_balance=1247.8)
    assert dead.named("cancel") == []


def test_watch_stops_at_the_timeout_and_leaves_the_run_alone(tmp_path):
    clock = Clock()
    fake = FakeAdaption(clock=clock, credits=1240.0, statuses=["running"])
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8, timeout_s=2000, poll_s=180)
    assert res["timed_out"] is True and fake.named("cancel") == [] and "still running" in (tmp_path / "doc.md").read_text()


def test_watch_records_the_best_win_rate_each_time_it_or_the_iteration_count_changes(tmp_path):
    clock = Clock()
    seq = [{"iterations_completed": 0}, {"iterations_completed": 1, "best_win_rate": 0.41}, {"iterations_completed": 1, "best_win_rate": 0.41},
           {"iterations_completed": 2, "best_win_rate": 0.41}, {"iterations_completed": 3, "best_win_rate": 0.55},
           {"status": "succeeded", "iterations_completed": 3, "best_win_rate": 0.55}]
    fake = FakeAdaption(clock=clock, credits=1247.8, run_seq=seq, run_kw={"max_iterations": 3})
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8, poll_s=180)
    assert [(h["iterations_completed"], h["best_win_rate"]) for h in res["win_rate_history"]] == [(1, 0.41), (2, 0.41), (3, 0.55)]
    events = [json.loads(x) for x in (tmp_path / "w" / "run-log.jsonl").read_text().splitlines()]
    assert [e["best_win_rate"] for e in events if e["event"] == "win_rate"] == [0.41, 0.41, 0.55]
    assert "after 3: 0.55" in (tmp_path / "doc.md").read_text()


def test_watch_max_drop_is_a_flag_and_a_smaller_one_cancels_sooner(tmp_path):
    clock = Clock()
    fake = FakeAdaption(clock=clock, balances=[1200.0, 1090.0, 1089.0], statuses=["running"])  # 157.8 and 158.8 down: over 150, still falling
    assert run_watch(fake, clock, tmp_path, start_balance=1247.8, max_drop=150.0)["cancelled_by_guard"] is True
    assert ta._parser().parse_args(["watch", "--run", "r"]).max_drop == ta.MAX_DROP
    assert ta._parser().parse_args(["watch", "--run", "r", "--max-drop", "150"]).max_drop == 150.0


def test_watch_reports_a_failed_run(tmp_path):
    clock = Clock()
    fake = FakeAdaption(clock=clock, balances=[1247.8, 1247.8], statuses=["failed"])
    res = run_watch(fake, clock, tmp_path, start_balance=1247.8)
    assert res["status"] == "failed" and res["credits_spent"] == 0 and fake.named("cancel") == []


# --- download ---------------------------------------------------------------------------------------------------------------

def test_download_unpacks_the_two_adapter_files_and_logs_their_sha256(tmp_path):
    tar = make_tar({"karen/adapter_config.json": ADAPTER_CFG, "karen/adapter_model.safetensors": b"WEIGHTS", "karen/tokenizer.json": b"{}", "../../escape.txt": b"no"})
    fake = FakeAdaption(statuses=["succeeded"], tar_bytes=tar)
    rec = ta.download(fake, "run_1", tmp_path / "adapters", work=tmp_path / "w", doc=tmp_path / "doc.md")
    dest = tmp_path / "adapters" / "run_1"
    assert (dest / "adapter_model.safetensors").read_bytes() == b"WEIGHTS" and (dest / "adapter_config.json").read_bytes() == ADAPTER_CFG
    assert sorted(p.name for p in dest.iterdir()) == ["adapter-manifest.json", "adapter_config.json", "adapter_model.safetensors", "artifact.tgz"]
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path.parent / "escape.txt").exists()
    import hashlib
    assert rec["files"]["adapter_model.safetensors"] == hashlib.sha256(b"WEIGHTS").hexdigest()
    assert rec["archive_sha256"] == hashlib.sha256(tar).hexdigest()
    assert rec["adapter_config"] == {"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3.5-9B", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]}
    assert json.loads((dest / "adapter-manifest.json").read_text()) == rec
    events = [json.loads(x) for x in (tmp_path / "w" / "run-log.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "download" and events[-1]["files"] == rec["files"]
    with pytest.raises(ta.Refused, match="already holds an adapter"):
        ta.download(fake, "run_1", tmp_path / "adapters", work=tmp_path / "w", doc=None)
    ta.download(fake, "run_1", tmp_path / "adapters", work=tmp_path / "w", doc=None, force=True)


def test_download_also_takes_the_tokenizer_config_and_training_state_when_the_archive_has_them(tmp_path):
    tok = json.dumps({"chat_template": "{{ messages }}"}).encode()
    tar = make_tar({"adapter_config.json": ADAPTER_CFG, "adapter_model.safetensors": b"W", "tokenizer_config.json": tok, "trainer_state.json": b"{}", "tokenizer.json": b"{}"})
    rec = ta.download(FakeAdaption(statuses=["succeeded"], tar_bytes=tar), "run_1", tmp_path / "a", work=tmp_path / "w", doc=None)
    dest = tmp_path / "a" / "run_1"
    assert (dest / "tokenizer_config.json").read_bytes() == tok and (dest / "trainer_state.json").exists() and not (dest / "tokenizer.json").exists()
    assert sorted(rec["files"]) == ["adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json", "trainer_state.json"]


def test_download_prefers_the_top_level_file_when_a_name_is_twice_in_the_archive(tmp_path):
    tar = make_tar({"checkpoint-1/adapter_model.safetensors": b"OLD", "adapter_model.safetensors": b"BEST", "adapter_config.json": ADAPTER_CFG})
    ta.download(FakeAdaption(statuses=["succeeded"], tar_bytes=tar), "run_1", tmp_path / "a", work=tmp_path / "w", doc=None)
    assert (tmp_path / "a" / "run_1" / "adapter_model.safetensors").read_bytes() == b"BEST"


def test_download_refuses_a_run_without_an_artifact_and_an_archive_without_the_adapter(tmp_path):
    fake = FakeAdaption(statuses=["running"])
    with pytest.raises(ta.Refused, match="no artifact"):
        ta.download(fake, "run_1", tmp_path / "a", work=tmp_path / "w", doc=None)
    assert fake.named("run.download") == []
    fake = FakeAdaption(statuses=["succeeded"], tar_bytes=make_tar({"adapter_config.json": ADAPTER_CFG, "notes.txt": b"x"}))
    with pytest.raises(ta.Refused, match="no adapter_model.safetensors"):
        ta.download(fake, "run_1", tmp_path / "a", work=tmp_path / "w", doc=None)


# --- command line -----------------------------------------------------------------------------------------------------------

def test_the_cli_runs_each_step_against_a_fake_client_and_reports_a_refusal(tmp_path, capsys):
    common = ["--work", str(tmp_path / "w"), "--doc", str(tmp_path / "doc.md")]
    manifest = str(tmp_path / "data" / "manifest.json")
    rows = write_rows(tmp_path / "rows.jsonl", make_rows())
    assert ta.main(["build", "--rows", str(rows), "--out", str(tmp_path / "data"), *common]) == 0
    fake = FakeAdaption(statuses=["succeeded"], credits=700.0, dataset_rows=10)
    assert ta.main(["upload", "--file", str(tmp_path / "data" / "train.jsonl"), *common], client=fake) == 0
    assert "dataset ds_1: 6 rows back" in capsys.readouterr().out
    assert ta.main(["recommend", "--dataset", "ds_1", *common], client=fake) == 0
    assert ta.main(["balance", *common], client=fake) == 0 and "700 credits" in capsys.readouterr().out
    launch_args = ["launch", "--dataset", "ds_1", "--manifest", manifest, "--idempotency-key", "k", *common]
    assert ta.main(launch_args, client=fake) == 1  # the platform holds 10 rows, the manifest says 6
    assert "REFUSED: dataset has 10 rows, the manifest says 6" in capsys.readouterr().out and fake.named("create") == []
    fake.dataset_rows = 6
    assert ta.main(launch_args, client=fake) == 1  # 6 rows: under the 1,000 minimum
    assert "REFUSED: dataset has 6 rows, under the 1000" in capsys.readouterr().out and fake.named("create") == []
    assert ta.main([*launch_args, "--allow-small"], client=fake) == 0
    assert "launched run run_1" in capsys.readouterr().out and len(fake.named("create")) == 1
    assert ta.main([*launch_args, "--allow-small"], client=fake) == 1  # a second launch on the same dataset
    assert "already has a launch" in capsys.readouterr().out and len(fake.named("create")) == 1


def test_the_cli_prints_only_the_error_class_and_status_of_a_failure_and_logs_the_message(tmp_path, capsys):
    secret_text = "request echoed: SENSITIVE-CALL-TEXT sk-fake-key"
    fake = FakeAdaption()
    fake.datasets.invent = lambda **kw: (_ for _ in ()).throw(api_error(adaption.BadRequestError, 400, secret_text))
    assert ta.main(["balance", "--work", str(tmp_path / "w"), "--doc", str(tmp_path / "doc.md")], client=fake) == 1
    out = capsys.readouterr().out
    assert out.startswith("FAILED: BadRequestError 400") and "SENSITIVE" not in out and "sk-fake" not in out and str(tmp_path / "w" / "run-log.jsonl") in out
    entry = json.loads((tmp_path / "w" / "run-log.jsonl").read_text().splitlines()[-1])
    assert entry["event"] == "command_failed" and entry["cmd"] == "balance" and entry["status"] == 400 and secret_text in entry["message"]
    fake.datasets.invent = lambda **kw: (_ for _ in ()).throw(KeyError("odd"))  # a code error: class only too
    assert ta.main(["balance", "--work", str(tmp_path / "w")], client=fake) == 1
    assert capsys.readouterr().out.startswith("FAILED: KeyError (")


def test_the_cli_needs_the_key_from_the_environment_and_never_prints_it(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    assert ta.main(["balance", "--work", str(tmp_path)]) == 1
    assert "ADAPTION_API_KEY is not set" in capsys.readouterr().out
    monkeypatch.setenv("ADAPTION_API_KEY", "sk-fake-S10-key-1234567890")
    assert ta.make_client() is not None
    src = (ROOT / "tools" / "train_adaption.py").read_text()
    assert "print(os.environ" not in src and "ADAPTION_API_KEY\"]" not in src
