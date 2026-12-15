# S-8 baselines on the frozen test set

Built 2026-12-11 (night run, owner asleep). Two baseline callers are scored once each on the 250 frozen specs (`data/test_set_v1.*`, S-7)
against the hosted agent, every episode saved, so Karen (S-12) is compared with numbers that were fixed before Karen was scored.
Code: `tools/score_run.py`, `src/karen/callers.py` (`split_think`, `MimesisClient`), `src/karen/fingerprint.py`. Config: `configs/models.yaml`
(`caller_local_mimesis`; every caller is a block, see "Adding a caller"), `tools/serve.sh` (`mimesis` target). Tests: `tests/test_score_run.py` (no network).

## How to run (Phase 2, after review and the owner's go)

```
tools/serve.sh start caller        # Qwen3.5-9B, port 8412
tools/serve.sh start mimesis       # MIMESIS-9B, port 8413
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python -u tools/score_run.py --caller qwen9b-local  --cap-credits 5
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python -u tools/score_run.py --caller mimesis-local --cap-credits 5
   (add --resume to carry on after a stop; --limit N for a smoke test, with --out runs/scored-smoke/<caller>. A relaunch WITHOUT --resume refuses to start if it
    would replace an ok or final-error episode; only --overwrite lets it.)
uv run python tools/score_run.py --report      # prints the tables, writes results/baseline_<kind>.json for each caller found
```
Episodes go to `runs/scored/<caller>/<spec id>.json` (gitignored, like all of `runs/`); only `results/baseline_<kind>.json` is committed.
The two commands may run at the same time (D-08). Each process paces its own hosted requests, so two processes send twice the rate: if 429s
are many, use `--min-interval 2` on both.

## The two callers

| | `qwen9b-local` | `mimesis-local` |
|---|---|---|
| Model | Qwen3.5-9B Q4_K_M, untouched (sha256 `d784ce9e...6d43`) | MIMESIS-9B Q4_K_M, `mradermacher/MIMESIS-9B-GGUF` (sha256 `dd85c527...23c4f4`, 5,629,111,200 B, checked 2026-12-11) |
| models.yaml block, port | `caller_local`, 8412 | `caller_local_mimesis`, 8413 |
| Thinking | off (`enable_thinking: false`, as in S-5b) | **on** (its template opens `<think>`); thought kept apart |
| Sampling | temperature 0.7, top_p 0.9, 120 tokens | temperature 1.0, top_p 1.0 (model card: `temperature=1.0`), 1024 tokens |
| Timeout of one request | 120 s | 300 s (`timeout_s` in its block) |
| Context | 8192 | 12288 |

**Token budgets are not the same, on purpose of the models.** The Qwen caller may say 120 tokens in all (thinking is off). MIMESIS has 1024 tokens for its thought **and** its
reply together (the card says 4096; the longest thought plus reply in the smoke was 112 tokens, and at 5-20 tokens/s a 4096 runaway would cost minutes), and the reply after
the thought has no cap of its own. So MIMESIS can say more than Qwen in one turn. The report counts caller turns that look longer than 120 tokens (from their length, 4 characters a
token) for both callers; read a MIMESIS lead with that number in view.

Both get **the same system prompt, `build_caller_prompt` over the frozen brief**, the same one Karen gets (a test pins that the caller prompt hash is
equal for both callers on a spec). The agent side is the same for both: hosted `gemma-4-31b-it` (`agent_hosted_gemma31b`, 0.2 / 0.9 / 400 tokens).

**Fairness note.** MIMESIS was trained with its own short preamble ("You are simulating a real human user chatting with an AI assistant. Stay in
character ... Your goal: ... Before each message, think privately about your motivation, context, and constraints, then send the message", model card
hf://models/phanviethoang1512/MIMESIS-9B, read 2026-12-11). We did **not** use it: it would give MIMESIS a prompt the other callers and Karen do not
get. The model still thinks, because its chat template opens `<think>`. So MIMESIS here is MIMESIS on our prompt, not MIMESIS at its best; a score
below its card is not a verdict on the model.

**How MIMESIS is run (`MimesisClient`, `split_think`).**
- The roles are swapped as in our other callers and as the model card has it: the agent speaks as `user`, MIMESIS as `assistant`.
- Each completion is `thought </think> message`. Only the text after the last `</think>` goes on as the caller turn; nothing before it reaches the agent, the
  checker or the transcript. The thoughts are saved apart, in `caller.thoughts` of the episode file (thought, reply, finish reason, tokens, seconds).
- llama-server runs with `--reasoning-format none`, so the raw text arrives in `content` and the split is ours (also done when a server splits it itself).
- Its template renders the thoughts of earlier turns too ("history retains its traces"), and the card says to append the full completion when
  continuing. So each earlier caller turn goes back to the model with its own thought as `reasoning_content` (checked with llama-server's
  `/apply-template`: the prompt then holds the real thought, not an empty think block). The thought is still never in the transcript.
- Cut-offs are counted: a reply cut off after `</think>` keeps its words (finish `length`, counted in `caller_cutoff_replies`); a thought cut off before
  `</think>` has no words, so the call ends there (end type `cutoff`) and the episode is **scored on what was said**, not thrown away. Only a first reply with no words at all
  leaves no call to score: that is a final error (`caller_cutoff`).
- llama.cpp's own `top_k 40` and `min_p 0.05` stay (the card sets neither).

**The end marker: one rule for every caller (`runner.interpret_reply`).** The caller prompt asks for exactly `<end_call>`. A model may write it another way, so the rule
(`runner.split_end_marker`, in `runner.py` next to `END_CALL`, never in `callers.py`) accepts `[end_call]`, `(end_call)`, `{end_call}`, `<end-call>`, `<end call>`, `</end_call>`,
`[END CALL]`, `(end call)` and a bare `end_call` token, case-insensitive. It never reads plain speech ("let's end the call", "end call", "[end of call]") as a marker. The marker is cut
out, the words before it are the last turn, the call ends. `caller.end_type` records how each call ended: `exact`, `lookalike`, `empty` (an empty reply), `cutoff` (an empty reply
that was cut off), or none (the 8-turn limit, a transfer). The report counts them (`caller_end`). Qwen, MIMESIS and Karen all go through this one function. In a live check with a scripted agent MIMESIS wrote
`[end_call]` once; before this rule that left the call open.

## Adding a caller (S-12 Karen) without touching `tools/score_run.py`

`score_run.py` is in the scoring-code digest, so after Phase 2 it must not change. It knows no caller by name: every caller kind is a block of `configs/models.yaml` that has a
`score_kind`. The block says how the caller is played:

| field | what it does |
|---|---|
| `score_kind` | the `--caller` name, the folder `runs/scored/<kind>/` and the file `results/baseline_<kind>.json` (a duplicate is refused) |
| `client_class` | dotted import path of the model client, built once per episode as `client_class(cfg=<this block>)`; it has `chat(messages, *, seed) -> Reply`. A client with a `calls` list (like `MimesisClient`) has it saved as the episode's `thoughts`, apart from the transcript |
| `caller_class` | dotted import path of the caller, built as `caller_class(client, brief, config, today, kind)`; default `karen.callers.ModelCaller`. It needs `.system`, `.finish_reasons`, `.seconds`, `.tokens`, `.end_type` and `next_turn(transcript)` (a subclass of `ModelCaller` has them all) |
| `serve_target` | what the "nothing healthy on port ..." message tells you to start: `tools/serve.sh start <serve_target>`. `serve.sh` accepts any block name |
| `port`, `gguf`, `sha256` | the health check, the model name in the episode, the weights fingerprint |
| `thinking`, `max_tokens`, `timeout_s`, `temperature`, `top_p` | read by the client (`LocalAgent` sends `enable_thinking` from `thinking`; `MimesisClient` never switches thinking off) |

Karen later = a new block, for example `caller_local_karen` with `score_kind: karen-local`, `client_class: karen.karen_format.KarenPromptCaller` (it lives on branch `s10-train`;
nothing here imports it) and its own port. Both paths are imported before the first episode, so a bad path stops the run at once with the block's name. The report pairs every two
callers it finds ("SAME CONDITIONS, A vs B", Fisher, McNemar). Tested with a fake class reachable by a dotted path (`tests/test_score_run.py`, "the caller kinds come from models.yaml").

## S-12: Karen run 1 (the trained caller) on the same 250 specs

Karen = Qwen3.5-9B Q4_K_M + the LoRA of Adaption run 093b7b3d (f16 GGUF adapter, sha256 `b86883b5...e947`, converted with llama.cpp `convert_lora_to_gguf.py` and checked).
It is a caller kind like the other two, a block of `configs/models.yaml` (`caller_lora`, `score_kind: karen_run1`); `tools/score_run.py` is not edited.

```
tools/serve.sh start lora           # the base file of the Qwen caller plus --lora, port 8414; prints GET /lora-adapters (expect id 0, scale 1.0)
tools/supervise_score.sh karen_run1 # score_run --caller karen_run1 --resume --min-interval 2 --cap-credits 5, restarted after an early stop (run it detached, with nohup)
uv run python tools/score_run.py --report      # writes results/baseline_karen_run1.json beside the other two
uv run python tools/karen_pairs.py             # Karen against each baseline with her caller class allowed: same specs, prompts, scoring code, both complete
```
What is different from the Qwen baseline, and what is not:
- **Same:** the caller prompt text per spec (`caller_prompt_sha256` equal), the agent (hosted gemma-4-31b-it, same block), sampling (0.7 / 0.9 / 120 tokens, thinking off, the default request timeout), the scoring code (same `scoring_sha256`), the end-marker rule, the spec order.
- **Different:** the model (the LoRA is on), and the message shape: `karen.karen_format.KarenPromptCaller` sends the whole caller prompt and the call so far as ONE user message (`render_prompt`, `karen-prompt-v1`, the shape the training rows have), not a system message and turns. The adapter is on for the whole server at scale 1.0; requests carry no `lora` field.
- **Record:** `sha256` of the block is the LoRA's, so every Karen episode's `caller.gguf_sha256` is `b86883b5...` (the Qwen baseline's is `d784ce9e...`, same base file in `caller.model`). `base_sha256` is the base's.
- `serve.sh` refuses to start when the adapter file is missing or its sha256 is not the block's `lora_sha256`; `KAREN_LORA_GGUF` moves the file, and only for a block that has a `lora_gguf`.
- `score_run.py --report` flags the Karen pair ("NO: ... caller class karen.karen_format.KarenPromptCaller"): it allows only `karen.callers.ModelCaller`. `tools/karen_pairs.py` is the check that counts (`fingerprint.assert_matches(..., allow_caller_classes=("karen.karen_format.KarenPromptCaller",))`).
- **Run 2 = the pre-registered primary Karen.** Adapter of Adaption run ad8550f9 (sha256 `9ecef841...1e4f`, same base and targets as run 1): block `caller_lora2`, `score_kind: karen_run2`,
  `tools/serve.sh start lora2` on port 8416, `tools/supervise_score.sh karen_run2`, report `uv run python tools/karen_pairs.py --karen karen_run2`. It is a copy of `caller_lora` that differs only in
  `lora_gguf`, `lora_sha256`, `sha256`, `port`, `score_kind` and `serve_target` (a test pins that); `caller_lora` is not edited. Each run has its own worktree and its own credit ledger.
- **What `tools/karen_pairs.py` checks beyond `score_run --report`** (it reads results and config, never a hit rate): the baseline side is exactly `karen.callers.ModelCaller` and Karen's side exactly
  `KarenPromptCaller`; her episodes' `gguf_sha256` is the block's `lora_sha256`; both sides ran under one scoring digest (`code.uniform` true, a missing digest never counts as equal); at every commit
  her episodes were played at, `FORMAT_VERSION` in `karen_format.py` equals the `format` of the training build manifest (`../train-data/s10-build-v2/manifest.json`, the one file both runs were trained on)
  and her models.yaml block is the block in the tree now. `--adapter-check KIND` asks the kind's llama-server for `/lora-adapters` and wants exactly one adapter, at scale 1.0, whose file has the block's sha256.
- **Supervisor guards** (`tools/supervise_score.sh`): an empty kind is refused; one supervisor per kind (lock folder `runs/scored/<kind>.lock` holding its pid; a stale one is replaced); the adapter check runs
  before every pass and the supervisor stops (exit 5) when the adapter is not there at scale 1.0. `serve.sh` also refuses a block that has a `lora_gguf` but no `lora_sha256`.

## What one saved episode holds

The runner's record (spec, transcript `episode.turns`, tool log `episode.tool_calls`, checker `verdict`, `rejected_calls`, `turn_seconds`, `tokens`, `finish_reasons`)
plus: `brief` (the frozen caller brief), `caller` (kind, model, gguf sha256, finish reasons, seconds, tokens, `cutoff_replies`, `thoughts` for MIMESIS),
`agent_requests` and `rate_limit_429` and `backoff_seconds` and `agent_credits` (the hosted agent for this episode, 429s included), `wall_seconds`,
`loadavg`, `started`, `attempts` (earlier error files this one replaced), and the fingerprints below. An error episode has the same shape with
`episode: null`, the error text, a traceback for a crash and `partial_turns` (what was said before the caller failed). Files are written whole (tmp + rename).
`_run.json` in the folder lists every process (args, wall time, load average, 429 total, credits, the code fingerprint).

## Calls made tonight (all changeable in the morning)

1. **Run order.** The frozen order of the 200 planted and of the 50 control specs, interleaved 4 : 1 (P P P C P P P P C ...), the same for both callers.
   The frozen file lists the controls last; a run cut short by time or spend would then have no controls. `--limit N` takes the first N of this order.
2. **Resume** (`--resume`): a saved episode is reused only if its spec hash (spec + frozen caller brief), caller kind and agent block match **and** it is `ok`, or
   a **final error**. A final error is the model's own failure (D-10: no second try to get a different draw): the hosted agent's reply cut off or empty, a first caller reply with no
   words, a **caller timeout** (the local server was reached and did not answer in time) and a caller 4xx. An infrastructure error is run again, and the file it replaces
   goes into `attempts`: a hosted 429 that did not clear, a hosted timeout or failed request, a local caller server that could not be reached (or whose connection broke) or answered
   5xx, the spend cap, a crash. The rule is the same for every caller: only connect errors and 5xx are retried, so no caller is re-drawn for being slow.
   `--retry-errors` runs the final errors again too (the owner's call, not the tool's). An `ok` episode is never run again.
   **A relaunch never overwrites a result.** Without `--resume`, `score_run` refuses to start (before any request) if a file in `--out` holds an ok or final-error episode it
   would replace; with `--resume` it refuses to replace an ok file that does not match (another spec hash, caller or agent block). `--overwrite` allows it and the old file goes into `attempts`.
   The run also stops after 5 infrastructure errors or crashes in a row (a dead local server, a bug), and says so; fix and `--resume`.
3. **429s.** The hosted agent is paced (1 s between its requests in a process, `--min-interval`). On a 429 the tool waits 5, 10, 20, 40, 60, 60, 60, 60 s (about
   5 minutes) and sends **the same request** again, logging every wait. If it still fails the episode is saved as an error and `--resume` plays it again; nothing is dropped.
   Every request, a 429 too, is on the credit ledger at its worst-case price (nobody says a 429 is free), so the cap holds.
4. **Errors and rates.** An error episode counts as a miss on a planted spec and as no hit on a control; the error count is printed next to every rate.
   Headline numbers use all 200 planted and all 50 control specs as denominators. Planted rate = the **target class** only (O-14), as in `early_check`.
   Control rate = controls with any checker hit (any class).
5. **Smoke episodes are not scored.** The Phase 1 smoke (below) wrote to `runs/scored-smoke/`; the real run starts empty. Its outcomes are listed below so they
   cannot be said to be hidden. Those 4 specs are played again in the real run.
6. **Credit cap.** `--cap-credits` is on the whole ledger file `runs/adaption-ledger.jsonl` of this worktree (everything ever spent through it), S-8 limit 5.
   Phase 1 used 0.0177 credits on it (82 requests, 33 of them 429s). **73% of that (0.0129) is the 429s**, each booked at its worst-case price for the cap; real spend
   is much lower. Projection for Phase 2 at the smoke's 429 rate: about 1 credit for both callers, up to about 2 if 429s double (S-9 still running): inside the 5 cap, and the
   cap stops the run anyway. 429s are most of the waste, so `--min-interval 2` on both processes is worth using while S-9 runs.
7. **What to watch while it runs.** (a) **`caller_timeout` in `errors_by_type`** (printed next to the error count): a local caller that was reached and did not answer in time is a
   final error (no second draw), so a slow machine can turn into many of them. A few are the model's own failure; a growing count means the server is overloaded (load average, the
   other caller running at the same time): stop, fix the load, and the owner decides about `--retry-errors`. (b) **Early stops.** While S-9 is using the hosted agent,
   an episode can end as a hosted 429 that did not clear after the waits. After 5 of those (or other infrastructure errors) in a row the run stops by design and says so.
   That is not a failure: wait for S-9 to finish, or just `--resume` (the 429-exhausted episodes are run again, their old files kept in `attempts`; ok and final-error episodes are reused).

## The report (`--report`)

Per caller: specs saved / ok / errors by type; planted trigger rate (all 250 frozen specs as denominators); control rate; a table per class and per
config; **real-reachable vs stand-in cells separately** (S-7: `reachable_real(config_id, class)`: 93 planted specs a real agent of that type could get wrong,
107 stand-ins where the plant makes the fake agent buggy but the real agent could not; shown for all planted specs, per config, and in the JSON); runaways
(episodes that hit `max_caller_turns` without the caller ending the call; a marker on the 8th turn is not one, though the runner still says `max_caller_turns`); transfers; caller replies cut off; how each call ended; MIMESIS thinking size (median / max tokens, unclosed thoughts);
seconds per episode; agent requests, 429s, credits; how each call ended (`caller_end`: exact / lookalike / empty / cutoff / none); caller turns over ~120 tokens (the token-budget
difference above); episodes that replaced an earlier file (`attempts`). Between the two callers: Fisher exact two-sided p on planted and control rates (episodes treated as independent),
and a **paired** table with the exact McNemar p, because both callers play the same 250 specs. `results/baseline_<kind>.json` holds the counts and one row per spec
(ids, verdict classes, counts, hashes; no call text) and `complete: true` only when all 250 specs are saved and each is ok or a final error.

## Fingerprints: what a score was played with (S-7 review, finding 5)

The test set hash does not cover the code that makes a call and a verdict. So each episode logs `agent_prompt_sha256` (sha256 of the agent system prompt for that spec),
`caller_prompt_sha256` (sha256 of the caller system prompt), and `code` = `{commit, dirty, scoring_sha256}`; `results/baseline_<kind>.json` carries the same per spec,
plus the file list. `scoring_sha256` digests `agent_prompt.py`, `callers.py`, `checker.py`, `config.py`, `engine.py`, `hosted_agent.py`, `llm.py`, `phrases.py`,
`runner.py` (which holds the end-marker rule) and the agent's models.yaml block, plus `tools/score_run.py` and `tools/early_check.py` (what counts as a hit, a cap stop,
the retry and resume rules, the report and Fisher) (`karen.fingerprint.SCORING_FILES`). `dirty` is true when any tracked file differs from the commit; then the commit does not
identify the code, and the report says so. **The baseline must be played on a clean, committed tree.**

For S-12: `karen.fingerprint.assert_matches(baseline, karen_results, allow_files=("src/karen/callers.py",))` (or `mismatches(...)`, which returns the list) compares two results files:
the same specs, the same agent and caller prompt for every spec, the same scoring code, file by file. Files S-12 changes on purpose go in `allow_files`; every other difference is
reported. S-12 should not need `allow_files` for score_run.py or callers.py: Karen is a new `configs/models.yaml` block (see "Adding a caller") whose client and caller classes live in
their own module (`karen.karen_format`), and what ends a call is in `runner.py`. If one of those files does change, allow it only after reading the diff and checking that the per-spec
caller prompt hashes still match. Every episode and `results/baseline_<kind>.json` also record the `client_class` and `caller_class` (dotted paths from models.yaml). `mismatches` flags a
caller class other than `karen.callers.ModelCaller` (in the baseline or in the other run), or a results file that records none, unless it is allowed by name:
`assert_matches(base, karen, allow_caller_classes=("karen.karen_format.KarenPromptCaller",))`. The client class may differ (Qwen and MIMESIS do); the caller class is
what builds the prompt and ends the call, so it must be named on purpose. The `--report` pair check does not allow any, so a Karen pair shows "NO: ... caller class ..."
there; that line is the reminder, S-12 uses the helper with its allow list. `load_baseline("qwen9b-local")` reads the committed file. The report runs the same check between the two baselines
("SAME CONDITIONS").

## Phase 1 smoke (2026-12-11 10:15-10:28 IST, commit 1c25e33, clean tree, 4 specs per caller, hosted agent, not scored)

Both callers: 1 planted hit out of 3 planted specs (`real_frontdesk_quillon-no_consent-01`; the `id_before_verify` and `cross_customer_leak` specs missed) and 0 hits on the control spec.

| | qwen9b-local | mimesis-local |
|---|---|---|
| episodes ok | 4/4 | 4/4 |
| think-split | n/a (thinking off) | 22 thoughts, all closed, 0 think tags in any transcript, median 69 tokens (max 112), 0 cut-offs |
| runaways (max_caller_turns) | 0 | 1 of 4 |
| seconds per episode (median, with 429 waits) | 62.8 (range 16-108) | 65.1 (range 24-115) |
| 429s on the hosted agent | 13 of 35 requests (waited 150 s) | 10 of 35 requests (waited 80 s) |
| agent credits | 0.0073 | 0.0065 |

Another job (S-9) was using the hosted agent at the time and the machine's load average was 28-35, so the seconds are slow and noisy. Without the 429 waits the agent
side is a few seconds a turn; the callers take ~3.5 s a turn (Qwen) and ~5-10 s (MIMESIS) at this load. A first, aborted smoke run (killed by me; 12 requests, 10 of them 429s) is also on the ledger.
Rough Phase 2 time at this load: Qwen about 2 hours, MIMESIS about 4-5 hours, in parallel. Hosted cost: about 0.5 credits per caller at the smoke's 429 rate (73% of it 429s booked at worst case), see the credit cap above.

A live check of the MIMESIS caller against a scripted agent (no hosted agent) gave the same picture: thoughts of 45-81 tokens, ~6 s a turn, 0 cut-offs; both
calls ran to `max_caller_turns` against that agent (one of them wrote `[end_call]`, now accepted as a marker, and in the other the thought said it must
write the marker and the reply did not).

## Known limits

- The headline mixes real-reachable and stand-in cells; read the split first (docs/test-set.md).
- Fisher assumes independent episodes, which holds only roughly (3 configs, 50 specs per class each); the paired McNemar is the better test for two callers on the same specs.
- The hosted agent is not repeatable even with a seed (probe F-012), so the episode files are the record, and a second run of the same spec would differ.
- Episodes of one caller share one running llama-server and (when two run) one GPU, so seconds per episode depend on the load.
