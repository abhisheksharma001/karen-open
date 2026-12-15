"""S-20: the models.yaml blocks of Karen D and E are copies of caller_lora2 (run 2) with only the adapter, its sha256, the port, the kind and the serve target changed."""

import subprocess
from pathlib import Path

import pytest

from karen.llm import load_models

ROOT = Path(__file__).resolve().parents[1]
SERVE = ROOT / "tools" / "serve.sh"
OWN = {"lora_gguf", "lora_sha256", "sha256", "port", "score_kind", "serve_target"}
D = ("caller_lora_s20d", "karen_s20d", 8418, "85ae86de-7c6a-4cf6-b477-204daf8900d1", "1fa5edf4393d04786c0c1d3cea04d5eee7b29b94d87caef877493eedea400eac")
E = ("caller_lora_s20e", "karen_s20e", 8419, "788f4ce5-ddec-481d-9e1c-bb88ab680ffb", "c3d144e1020a598020c7f2a51e16ebd8a15457c2f0aa5a5079d79c5c302cb7a1")


def serve(*args, env=None):
    import os
    return subprocess.run(["bash", str(SERVE), *args], capture_output=True, text=True, env={**os.environ, **(env or {})}, timeout=30)


@pytest.mark.parametrize("name, kind, port, run, sha", [D, E])
def test_the_block_is_run_2s_block_with_only_the_adapter_port_kind_and_serve_target_changed(name, kind, port, run, sha):
    m = load_models()
    b2, b = m["caller_lora2"], m[name]
    assert set(b) == set(b2) and {k for k in b if b[k] != b2[k]} == OWN
    assert (b["score_kind"], b["serve_target"], b["port"]) == (kind, name, port)
    assert (b["temperature"], b["top_p"], b["max_tokens"], b["thinking"], b["ctx"]) == (0.7, 0.9, 120, False, 8192)
    assert (b["client_class"], b["caller_class"]) == ("karen.callers.LocalCaller", "karen.karen_format.KarenPromptCaller")
    assert b["lora_sha256"] == b["sha256"] == sha and b["lora_gguf"].endswith(f"/karen-adapter/{run}/karen-lora-f16.gguf")
    taken = {v["port"] for k, v in m.items() if isinstance(v, dict) and k != name and "port" in v} | {8415}
    assert port not in taken and (b2["lora_sha256"], b2["port"]) == ("9ecef84174179b066c904f3ece74f76755ef32910278e9eaa6749638cd4b1e4f", 8416)  # run 2's block is untouched


@pytest.mark.parametrize("name, kind, port, run, sha", [D, E])
def test_serve_sh_reads_the_block_and_refuses_a_missing_or_wrong_adapter_before_starting_anything(tmp_path, name, kind, port, run, sha):
    st = serve("status", name)
    assert st.returncode == 0 and f"port: {port}" in st.stdout
    gone = serve("start", name, env={"KAREN_LORA_GGUF": str(tmp_path / "no-such.gguf")})
    assert gone.returncode == 1 and "LoRA file not found" in gone.stdout
    other = tmp_path / "other.gguf"
    other.write_bytes(b"not this adapter")
    wrong = serve("start", name, env={"KAREN_LORA_GGUF": str(other)})
    assert wrong.returncode == 1 and "LoRA sha256 differs" in wrong.stdout and sha in wrong.stdout


def test_the_smoke_script_names_both_kinds_starts_no_server_and_plays_three_episodes_into_a_scratch_folder():
    text = (ROOT / "tools" / "smoke_s20.sh").read_text()
    assert subprocess.run(["bash", "-n", str(ROOT / "tools" / "smoke_s20.sh")]).returncode == 0
    assert "--limit 3 --out" in text and "runs/scored" in text and "karen_s20d|karen_s20e" in text
    assert not [ln for ln in text.splitlines() if not ln.lstrip().startswith("#") and ("serve.sh start" in ln or "llama-server" in ln)]
    assert subprocess.run(["bash", str(ROOT / "tools" / "smoke_s20.sh"), "karen_run2"], capture_output=True, text=True).returncode == 2
