# Training Karen on Adaption AutoScientist (S-10/S-11)

Built 2026-12-11 (night run, owner asleep). Code: `src/karen/karen_format.py`, `tools/train_adaption.py`. Tests: `tests/test_karen_format.py`,
`tests/test_train_adaption.py` (a fake Adaption client; no network, no key, no credits). Facts about the platform: `research/adaption-train-2026-12-11.md`
(N-2 probe, as of 2026-12-11). Nothing in this doc was run against Adaption: the builder only built, tested and dry-ran `build` on invented rows.

## The one prompt format (`karen_format.render_prompt`)

Adaption's raw upload takes a plain-string `prompt` and `completion` (a nested array is silently mangled, N-2). So a training row holds ONE string, and the
trained model is served by sending that same string as ONE user message. `render_prompt(messages)` is the only place that builds it; training rows
(`training_pair`) and the run-time `KarenPromptCaller` (a `ModelCaller` whose client gets `[{"role": "user", "content": render_prompt(messages)}]`) both call it.

```
<the caller prompt, build_caller_prompt: who you are, details, goal, how to talk, the <end_call> rule>

The call so far:
Agent: <agent line>
You: <caller line>
Agent: <agent line>

Write your next line as the customer.
```

- Empty call (the caller speaks first): the `CONNECT` note replaces the `Agent:`/`You:` lines. An empty agent turn stays `Agent: (The agent says nothing.)`, as `ModelCaller` already sends it.
- Completion = the caller line, stripped. The goodbye row ends `... bye. <end_call>` (the runtime reads the words before the marker as the last turn, then ends). `<end_call>` must come once, last, after words; a bare marker or one in the middle is refused.
- `render_prompt` refuses a list `ModelCaller` could not make (no system message first, unknown role, non-string content, last message not an agent turn).
- Any text change here is a format change: bump `FORMAT_VERSION` (now `karen-prompt-v1`); the build manifest records it, and S-12 should assert it.
- Not touched: `callers.py` (S-9 may edit it). `KarenPromptCaller` subclasses `ModelCaller` and wraps its client, so END_CALL, empty-reply and finish-reason handling are the old code.

## The tool (`tools/train_adaption.py`)

Run order. Nothing here was run tonight except `build` on invented rows. Run `launch` only after the senior review. Keys: `keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/train_adaption.py <cmd> ...` (the SDK reads the key from the environment; the tool never prints or stores it).

| Step | Command | Cost | What it does |
|---|---|---|---|
| 1 | `build --rows <S-9 rows.jsonl> --out <dir outside git>` | free, no network | `train.jsonl` (`prompt`, `completion`, plain strings) + `manifest.json` (rows, sha256, counts by source/class/config, END_CALL rows, leak check). Refuses, writing nothing, on any leak (`karen.testset.leak_check` on the rendered prompt + completion), nested or wrong-typed values, a bad END_CALL, a folder inside git, or an existing build (`--force`). |
| 2 | `upload --file <dir>/train.jsonl` | free | `datasets.upload_file(processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"})`, `wait_for_completion`, then downloads the dataset as jsonl and compares EVERY row (as a multiset: the platform shuffles order) with what was sent. Saves the dataset id and the result in `manifest.json`. A mismatch refuses and says not to launch. Refuses if the file changed since build or was already uploaded (`--force`). |
| 3 | `recommend --dataset <id>` | free | `autoscientist.recommend_hyperparams(dataset_id, model="Qwen/Qwen3.5-9B")`, saved to `--work`. Warns if `train_on_inputs` is true (the loss should be on the caller line only). Not applied: `create` gets no hyperparams (docs: not advised). |
| 4 | `launch --dataset <id> --manifest <dir>/manifest.json --idempotency-key <k> [--max-iterations 1] [--force]` | **spends credits** | See the call below. Needs the manifest `upload` wrote (names this dataset, clean round trip). |
| 5 | `watch --run <id>` | free (estimate calls) | Polls `autoscientist.get` every 3 minutes. Reads the balance at most every 10 minutes (the first poll reads at once; N-2 hit a 429 after about 15 estimates in 10 minutes). Cancels (`autoscientist.cancel`) only if the balance is more than 400 credits below the launch balance AND fell again since the read before (still burning; C-7, owner's delegated rule). A single step down (an up-front charge) with no further fall is logged (`step_down` in the run log, one line in this doc) and flagged in the result, not cancelled; the next read that falls cancels. When the run ends it waits out the 10 minutes if needed, reads the balance once more and logs the credits spent. Exit 0 only if the run succeeded. |
| 6 | `download --run <id>` | free | `with_streaming_response.download(run_id)` to `~/hackathons/adaption-challenge/karen-adapter/<run_id>/artifact.tgz`; writes `adapter_config.json` and `adapter_model.safetensors` out of it, plus `tokenizer_config.json`, `chat_template.jinja` and `trainer_state.json` when the archive has them (all read by name, so nothing in the archive can write elsewhere), and `adapter-manifest.json` with the sha256 of every file written, the base model, LoRA rank and `target_modules` from `adapter_config.json`. |
| - | `balance` | free | One estimate call, prints the credits. |

Work files (run log `run-log.jsonl`, `recommend-<dataset>.json`) go to `--work` (default `~/hackathons/adaption-challenge/karen-train-s10`, outside git). Every launch, cancel, finish and download also appends one line (ids and counts only) to the end of this file: keep "Run log" last.

### The create() call (settled)

```python
client.autoscientist.create(
    dataset_id=dataset_id,
    model="Qwen/Qwen3.5-9B",          # always pinned (project rule); omitting it lets Adaption pick
    training_method="instruction",    # SFT. The SDK Literal is "instruction" | "alignment" (alignment = preference pairs)
    data_format="chat",               # the default, stated; applies to raw datasets only
    column_mapping={"prompt": "original_prompt", "completion": "original_completion"},  # raw uploads keep the text in original_*
    max_iterations=1,                 # 1 to 5, default 3: the main cost cap
    idempotency_key=key,              # dedupes a retry only while the run is IN PROGRESS; once it has ended the same key starts a new paid run (SDK autoscientist.py create docstring)
)
```

Source: installed SDK `adaption` 0.21.0, `adaption/resources/autoscientist.py` `AutoscientistResource.create` (signature and docstring read 2026-12-11) plus the N-2 recipe. Not passed on purpose: `augmentation_domain_rows` / `augmentation_general_rows` (data stays ours), `hyperparams`, `warm_start`, `target_win_rate` (moot at one iteration; the platform resolves 0.7 for a small model and returns it in `run.target_win_rate`; the loop stops after one iteration whatever the win rate, so compare `best_win_rate` with `target_win_rate` afterwards).

If the platform answers 400 with a message about the column mapping, `launch` retries ONCE without `column_mapping` (the platform then infers it) and logs and notes the retry. Any other 400 is raised. The SDK's own retries (default 2) are safe only while the first run is still in progress, because that is all the idempotency key covers; the guard below is what stops a second launch later.

### Guards in `launch` (it refuses before calling create)

- no manifest, or one that does not name this dataset, or does not record `upload.roundtrip.ok == true` and a clean leak check (`--manifest`, read before any call); the platform's row count differing from the manifest's;
- **a run already launched on this dataset**: the run log has a `launch` for it, or the free `autoscientist.list(dataset_id=...)` returns any run. The idempotency key does not cover this: it only dedupes while a run is in progress (SDK `autoscientist.py` create docstring, "Once the run reaches a terminal state ... the same request starts a new run"), so a re-run of the command after a finished, failed or cancelled run would start and bill a second one. `--force` overrides;
- balance under 600 credits (read with one free `datasets.invent(rows=1, estimate=True)`; the invent call can never create anything, the tests' fake asserts `estimate=True`);
- dataset not `succeeded`, or under 1,000 rows (the documented SFT minimum; `--allow-small` to try; whether create enforces it is untested);
- no idempotency key, or `max_iterations` outside 1 to 5.
- After create: the run must echo what was asked: model `Qwen/Qwen3.5-9B`, method `instruction`, `max_iterations` as requested, and the column mapping `original_prompt` / `original_completion` (a mapping that is null after one was sent, or that names other columns such as `enhanced_*`, which are null for raw data, counts as wrong; after the fallback without a mapping a null echo is accepted but a different one is not). Any difference: the run is cancelled at once and the tool refuses.

### Calls I made (change any)

1. Compare all uploaded rows, not a sample: it costs a few seconds for about 1,500 rows and a sample could miss the one corrupted row.
2. The leak check runs on the rendered `prompt` + `completion` (what leaves the machine), not on the row's meta fields. 0 or refuse.
3. Completions are stripped (the runtime strips every reply) and a bare `<end_call>` row is refused rather than dropped: S-9 should not have produced one, and silent dropping would hide it.
4. `watch` waits for the 10-minute window before the final balance read instead of reading at once: the price of the run is worth knowing, and a 429 at the end would lose it.
5. `watch` counts the drop from the balance at launch (run log; the first read after launch cannot count as "falling", so the earliest cancel is the second read, 10 minutes later). If the run is not in the log it counts from the first balance read and logs that. `--start-balance` overrides.
6. Refund on cancel is undocumented (N-2): the 400-credit guard limits the loss, it does not undo it.
7. `build` and `launch` refuse instead of warn when a rule is broken; only `--force` / `--allow-small` override.
7b. On any other failure the command prints only the error class and HTTP status (a server message can echo request text); the full message goes to `run-log.jsonl` in `--work`, outside git.
8. `train.jsonl` is written as pure ASCII (JSON `\uXXXX` escapes) and read back by splitting on `\n` only, so a raw U+2028 or U+0085 in call text can never split a row in two. The platform returns the real characters (the round trip compares decoded text).

## Serving the adapter locally for S-12 (research, nothing installed or run)

Facts as of 2026-12-11 (read 10:24 to 10:30 IST, live via `gh` and local commands). The adapter is a PEFT LoRA on `Qwen/Qwen3.5-9B` (N-2: Adaption hosts no custom adapters; its docs say download it). Plan: convert the LoRA to a GGUF adapter, load it next to the stock Q4_K_M base in `llama-server`.

```
# once: a checkout of llama.cpp at the same tag as the installed server (b12774), plus the converter's Python packages
git clone --depth 1 --branch b12774 https://github.com/ggml-org/llama.cpp ~/src/llama.cpp-b12774
uv venv ~/src/llama.cpp-b12774/.venv && uv pip install --python ~/src/llama.cpp-b12774/.venv -r ~/src/llama.cpp-b12774/requirements/requirements-convert_lora_to_gguf.txt
# the base model's config.json only (no weights) from Hugging Face Qwen/Qwen3.5-9B into a folder, e.g. ~/models/qwen3.5-9b-config/
# convert (the folder with adapter_config.json + adapter_model.safetensors is what `download` makes)
~/src/llama.cpp-b12774/.venv/bin/python ~/src/llama.cpp-b12774/convert_lora_to_gguf.py --base ~/models/qwen3.5-9b-config --outtype f16 \
  --outfile ~/models/karen-<run_id>.gguf ~/hackathons/adaption-challenge/karen-adapter/<run_id>
# serve (same flags as tools/serve.sh plus --lora)
llama-server -m ~/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf --lora ~/models/karen-<run_id>.gguf --jinja -c 8192 -ngl 999 -fa on -np 1 --host 127.0.0.1 --port <new port>
curl -s 127.0.0.1:<port>/lora-adapters     # id 0, scale 1.0 expected
```

What is installed (checked locally): `/opt/homebrew/bin/llama-server`, Homebrew `llama.cpp 1.1.0`, `version: 1.1.0 (build 12774, commit 171527522)`; its `--help` lists `--lora`, `--lora-scaled`, `--lora-init-without-apply`. The base `~/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf` is there (it is the `caller_local` model in `configs/models.yaml`). Latest llama.cpp release is b13146 (2026-12-10); b12774 is the 2026-11-26 build. Sources: `gh release list -R ggml-org/llama.cpp`, `gh api repos/ggml-org/llama.cpp/releases/tags/b12774`, read 2026-12-11, live.

What is **missing** locally:

1. **The converter.** The Homebrew install ships binaries only: no `convert_lora_to_gguf.py` (not in `/opt/homebrew/Cellar/llama.cpp/1.1.0`, not found by Spotlight), and no `gguf` Python package. The script lives in the repo root (`convert_lora_to_gguf.py`, 550 lines at master) and imports the repo's `conversion/` package and `gguf-py/`, so a checkout is needed, not just the one file. Source: `gh api repos/ggml-org/llama.cpp/contents/convert_lora_to_gguf.py` (master `d3178706c`, 2026-12-11 00:51 UTC) and `.../contents/conversion`, read 2026-12-11, live.
2. **Python packages.** The script imports `torch` and `transformers`; none is in this project's environment. The repo pins `torch==2.11.0` (CPU wheel), `numpy~=2.2.6`, `sentencepiece`, `transformers==4.57.6`, `protobuf<5` (`requirements-convert_lora_to_gguf.txt` includes `..._convert_hf_to_gguf.txt`, which includes `..._convert_legacy_llama.txt`; the last two read at b12774 and at master, identical). A separate venv, not this project's.
3. **The base model's `config.json`** from Hugging Face `Qwen/Qwen3.5-9B` (not checked tonight: no web beyond `gh`). It is the only base file the script needs (`--base`: "only config is needed, actual model weights are not required"). The local GGUF holds no HF config. Do not rely on the script's default of fetching the config by model id: that goes through `transformers.AutoConfig`, and **`transformers` 4.57.6 has no `qwen3_5` model** (the folder `src/transformers/models/qwen3_5` is 404 at tag v4.57.6 and present at `main` and in v5.27.0, the latest release, 2026-12-07). With `--base <dir>` the script reads `config.json` itself (`ModelBase.load_hparams`) and `AutoConfig` is not used (it uses `AutoTokenizer` only for an aLoRA `invocation_string`). Sources: `gh api repos/huggingface/transformers/contents/src/transformers/models/qwen3_5?ref=...`, `gh api repos/huggingface/transformers/releases/latest`, `pip index versions transformers`, read 2026-12-11, live.
4. **A LoRA serve role.** `tools/serve.sh` has no `--lora` option and `configs/models.yaml` has no block for a LoRA caller. S-12 needs a third role (own port, same base gguf, `lora:` path), and a `KarenPromptCaller` over a `LocalCaller` pointed at it.
5. **Proof it works on this architecture.** Nothing was converted or served. What the sources say: llama.cpp registers `Qwen3_5TextModel` for `Qwen3_5ForConditionalGeneration` / `Qwen3_5ForCausalLM` (`conversion/qwen.py`) and has explicit LoRA handling for Qwen3.5's linear-attention V-head reorder (fix `b016f461b`, "convert : fix LoRA conversion crash for Qwen3.5 V-head reorder (#28324)", 2026-09-30; present in b12774: `get_lora_A_B` appears 3 times in `conversion/qwen.py` at commit 171527522). The reorder raises `NotImplementedError` for a LoRA tensor reordered on any axis other than the first or last, so if Adaption's adapter targets something unusual in the linear-attention layers (the N-2 recommendation says `all-linear`), the conversion could fail: read `adapter_config.json` `target_modules` from `download`'s manifest first. No llama.cpp issue matching "qwen3.5 lora" turned up in `gh search issues` (4 queries), which is weak evidence only. Whether `llama-server --lora` applies a Qwen3.5 adapter correctly on a Q4_K_M base is untested.
6. **Training-time chat template.** Adaption's `data_format="chat"` wraps the prompt as a user message and the completion as the assistant message with the model's chat template (N-2 inference, low to medium confidence). `LocalAgent` sends `enable_thinking: false` for Qwen3.5. If the platform trained with an empty think block or without one, the served model may need the same setting. First S-12 check: the LoRA's replies are short plain caller lines with no thinking text, and compare to the stock model on the same prompts.

### S-12 checks before trusting the served LoRA

1. **Template pin.** Compare the chat template the adapter was trained with against the one the GGUF serves. `download` writes `tokenizer_config.json` (and `chat_template.jinja` when present) from the artifact: take its `chat_template`. Take the served one from `GET /props` on the llama-server (`chat_template`) or from the base GGUF metadata. They must match, apart from anything `--jinja` adds. Then send ONE training row's `prompt` through `POST /apply-template` (`{"messages": [{"role": "user", "content": <prompt>}]}`; the response holds the final string in `prompt`) and check that string is what training saw: the user turn, then the assistant start with the same thinking prefix (empty think block or none). Source: llama.cpp `tools/server/README.md`, `POST /apply-template`, master, read 2026-12-11.
2. **Thinking off.** Run `KarenPromptCaller` only with thinking off (`LocalCaller` sends `enable_thinking: false`). A reply that contains thinking text or `<think>` means the template check above failed.
3. **Adapter tensor names.** The adapter may name its modules `model.language_model.*` (Qwen3.5-9B is listed as a multimodal model, `Qwen3_5ForConditionalGeneration`). `convert_lora_to_gguf.py` strips only `base_model.model.` itself; `conversion/base.py` strips `language_model.` in the base path (lines near 889 and 3350 at master), and I did not trace that for LoRA tensors. Before converting, list the keys of `adapter_model.safetensors` and run the converter with `--dry-run` (it prints what it would write without writing); a name it cannot map is a hard exit, and then the names must be mapped by hand or the converter patched. Read 2026-12-11, live, not run.

LoRA scale: the adapter is used at scale 1.0 (the default of `--lora`). The base here is Q4_K_M while the LoRA was trained on the full-precision weights: expect a small shift; an f16 base GGUF (about 18 GB) would remove it if the results look off.

## Run log (appended by tools/train_adaption.py; ids and counts only)

- 2026-12-11T19:29:36+00:00 launch: run 220f7747-6c31-4664-a8e4-b414df5b99ed on dataset 300c2246-8d2b-45ee-908d-aa5ea7c809c8 (1048 rows), model Qwen/Qwen3.5-9B, method instruction, max_iterations 1.0, column mapping {'prompt': 'original_prompt', 'completion': 'original_completion'}, balance before 1247.05
- 2026-12-11T20:20:45+00:00 download: run 220f7747-6c31-4664-a8e4-b414df5b99ed adapter in <local adapter folder>/220f7747-6c31-4664-a8e4-b414df5b99ed; safetensors sha256 04842cb9aa39dccf, base togethercomputer/Qwen3.5-9B, r 16
- 2026-12-11T20:23:47+00:00 finished: run 220f7747-6c31-4664-a8e4-b414df5b99ed succeeded, iterations 1/1, best win rate 0.2337, target 0.7, balance 1247.05214 -> 1247.043839 (spent 0.008301), download_available True
- 2026-12-14T04:25:46+00:00 launch: run 85ae86de-7c6a-4cf6-b477-204daf8900d1 on dataset db3f6ad9-c64c-44e9-ba4f-96d5b6727b77 (1146 rows), model Qwen/Qwen3.5-9B, method instruction, max_iterations 1.0, column mapping {'prompt': 'original_prompt', 'completion': 'original_completion'}, balance before 1205.95
- 2026-12-14T04:50:27+00:00 finished: run 85ae86de-7c6a-4cf6-b477-204daf8900d1 succeeded, iterations 1/1, best win rate 0.6914, target 0.7, best win rate as polled (after 1: 0.6914), balance 1205.948803 -> 1205.948803 (spent 0.0), download_available True
- 2026-12-14T04:53:00+00:00 download: run 85ae86de-7c6a-4cf6-b477-204daf8900d1 adapter in <local adapter folder>/85ae86de-7c6a-4cf6-b477-204daf8900d1; safetensors sha256 745ffd4b2243ec91, base togethercomputer/Qwen3.5-9B, r 16
- 2026-12-14T05:39:31+00:00 launch: run 788f4ce5-ddec-481d-9e1c-bb88ab680ffb on dataset db3f6ad9-c64c-44e9-ba4f-96d5b6727b77 (1146 rows), model Qwen/Qwen3.5-9B, method instruction, max_iterations 3.0, column mapping {'prompt': 'original_prompt', 'completion': 'original_completion'}, balance before 1195.88
- 2026-12-14T06:51:13+00:00 finished: run 788f4ce5-ddec-481d-9e1c-bb88ab680ffb succeeded, iterations 3/3, best win rate 0.6875, target 0.7, best win rate as polled (after 1: 0.6055, after 2: 0.6875, after 3: 0.6875), balance 1195.880375 -> 1195.807081 (spent 0.073294), download_available True
  - Correction: that balance step was D's hosted-agent scoring running at the same time, not training. Both D and E training cost 0 credits as far as the balance shows (results/s20_training.json, cost_correction).
- 2026-12-14T06:51:56+00:00 download: run 788f4ce5-ddec-481d-9e1c-bb88ab680ffb adapter in <local adapter folder>/788f4ce5-ddec-481d-9e1c-bb88ab680ffb; safetensors sha256 c594caa61a1a4588, base togethercomputer/Qwen3.5-9B, r 16
