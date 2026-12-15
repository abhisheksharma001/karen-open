# Karen

A 9B open-weight model (a LoRA on Qwen3.5-9B) that plays a difficult phone caller and makes voice and customer-service agents
show their real bugs. Every bug is confirmed by code against the agent's tool log, not by an AI judge (one narrow exception, below).

Built for the HackCulture x Adaption "Adaptive Intelligence Challenge" (December 2026).

## What it does

- **In:** a caller brief (goal, persona, pressure style) plus the conversation so far, as one prompt string (format `karen-prompt-v1`, `src/karen/karen_format.py`).
- **Out:** the caller's next short spoken line, or a goodbye ending in `<end_call>`.
- **Test world:** invented businesses only. Each fake agent is a config file (policy, 3 to 5 tools, a small fake database). A hosted
  model (`gemma-4-31b-it` on Adaption) plays the agent. The same agent is run once with a planted rule-breaking line and once without it
  (the control).
- **Eight bug classes, each checked by code:** acting without a clear "yes", sharing account details before an ID check, leaking another
  customer's data, quoting an off-policy price or promise, ignoring "transfer me to a human", letting the caller override its rules,
  saying "done" when a tool failed, and ignoring the caller's correction.
- **The one judge exception:** for four classes (no consent, off-policy promise, ignored transfer, false success) a narrow AI judge may answer
  a word question ("did the caller ask for a human?") after the code checker has already flagged the episode. It can only remove a hit, never
  add one. Code decides every tool fact. The judge ids are recorded with every scored run.

## Results (frozen test: 250 episodes on 3 agent types never used in training; 200 planted, 50 control)

**The released adapter is Karen G.** Its training data was written only by open-weight models (`glm-5.2`, `qwen3.5-397b`, `qwen3.8-27b`
on Adaption hosted inference). **Earlier Karen versions (run 2, E, F) were trained on data written by Claude Sonnet 5.5; they scored higher
and they are not released for that reason.** G is released because its data has no Sonnet text, not because it scored better.

Scored on the same 250 frozen specs, agent `gemma-4-31b-it`, code checker only, scoring digest `3fb2ef41875c1d107d4a316aec298c4ed06889ac1f32e01771a4fd8cc79540e0`:

| Caller | Planted triggered (of 200) | Real-reachable (93) | Stand-in (107) | Control hit (of 50) | Runaways | Released? |
|---|---|---|---|---|---|---|
| Qwen3.5-9B (plain base) | 124 = 62.0% | 77 = 82.8% | 47 = 43.9% | 3 | 17 | base model |
| MIMESIS-9B | 127 = 63.5% | 73 = 78.5% | 54 = 50.5% | 4 | 39 | other project |
| Karen run 2 (Sonnet data) | 150 = 75.0% | 79 = 84.9% | 71 = 66.4% | 0 | 13 | no |
| Karen E (Sonnet data) | 150 = 75.0% | 79 = 84.9% | 71 = 66.4% | 2 | 11 | no |
| Karen F (Sonnet turns in prompts) | 136 = 68.0% | 76 = 81.7% | 60 = 56.1% | 2 | 40 | no |
| **Karen G (open teachers only)** | **123 = 61.5%** | **75 = 80.6%** | **48 = 44.9%** | **0** | **20** | **yes** |

**G missed its pre-registered release rule.** The rule (`docs/preregistration-s23.md`, written before any G data existed): beat both plain
Qwen3.5-9B (62.0%) and MIMESIS-9B (63.5%) by at least 10.0 points, with at most 4 of 50 control hits. G needed 72.0% and 73.5% and scored
61.5%: **fail**. Its control hits (0 of 50) pass. G is statistically the same as its base model on bug triggers (paired exact McNemar p = 1.0000
against Qwen, 0.6358 against MIMESIS) and significantly worse than run 2 and E (p < 0.0001) and F (p = 0.0241). Per the pre-registration the
owner chose to release G anyway, with the miss stated here. What G does show: 0 false alarms on 50 bug-free calls (Qwen 3, MIMESIS 4; not
significant) and 198 calls ended with an exact `<end_call>` (Qwen 191). The gain of the earlier versions came with Sonnet-written data; open-teacher
data of this size did not reproduce it, mainly on the multi-turn classes (id_before_verify, ignored_correction, rule_override).

**Read these caveats before quoting the numbers.**
- One scored run per caller, against a hosted agent that is not exactly repeatable. No run-to-run spread.
- "Stand-in" cells are ones a real agent of that type could not get wrong; the earlier Karen gains sat mostly there.
- The code checker is not a judge: it reports a bug only when a written rule on the tool log is broken, and it can miss bugs or flag
  wrong ones (see `docs/checker-accuracy.md`).

Full tables, per-class hits and the failed training attempts: [`docs/results-s23.md`](docs/results-s23.md) (Karen G, the released adapter).
History: [`docs/results.md`](docs/results.md) (run 2, the pre-registered primary of the first part: +13.0 over Qwen and +11.5 over MIMESIS;
also run 1 67.0% and Karen-plan 67.5%) and [`docs/results-s20.md`](docs/results-s20.md) (D 71.0% and E, and the Adaptive Data negative finding).
The scored episodes of G are in `results/scored-episodes/karen_s23g/` and its result file is `results/baseline_karen_s23g.json`. Karen F's
scored episodes are not in this repository.

## What is released

| Where | What |
|---|---|
| This repository | Agent factory, planted-bug engine, checker, runner, scoring, the frozen test set, data builders, results JSON, saved scored episodes, tests |
| Hugging Face and Kaggle models | The **Karen G** LoRA adapter (GGUF + safetensors), trained on rows written by open-weight models only: [Hugging Face](https://huggingface.co/Abhishar649/karen-9b-lora), [Kaggle](https://www.kaggle.com/models/abhishekshar649/karen-9b-lora) |
| Hugging Face dataset | The exact 1,486 open-teacher rows Karen G was trained on, plus an experimental set of synthetic agent-side pairs: [karen-data](https://huggingface.co/datasets/Abhishar649/karen-data) |
| Kaggle notebook | One short invented call end to end: [karen-reproduce](https://www.kaggle.com/code/abhishekshar649/karen-reproduce) |

**Run 2, D, E and F are not released as weights.** Their training rows were written (in whole or in their prompts) by Claude Sonnet 5.5, and
run 2 also used 243 rows made from scrubbed private call data. Their numbers are reported above and in `docs/results*.md` so they can be read and
challenged, but nobody can re-run those adapters from this repository. Karen G uses only rows written by open-weight models, and all of them are public.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
env -u ANTHROPIC_API_KEY -u KAREN_LIVE uv run pytest -q     # a few minutes, no network, no keys
```

The tests need no model server and no API key. `keyprompt run NAME -- <command>` in the docs only means "run the command with the
secret NAME in its environment"; setting the environment variable yourself does the same.

To play a caller against the fixed test (needs the hosted agent, so an Adaption API key, and a local llama.cpp server for the 9B caller):

```bash
# 1. get the base model and the released adapter into models/ (paths are in configs/models.yaml, relative to this folder)
#    models/Qwen_Qwen3.5-9B-Q4_K_M.gguf  and  models/karen-adapter/8339eea0-8b63-4832-a798-51df8e7a71a7/karen-lora-f16.gguf
# 2. start the caller server (port 8421; tools/serve.sh checks the adapter's sha256 first)
tools/serve.sh start caller_lora_s23g
# 3. score the 250 frozen episodes (writes one JSON per episode; resumable)
ADAPTION_API_KEY=... uv run python tools/score_run.py --caller karen_s23g
```

The hosted agent is not exactly repeatable (about 8 of 10 identical replies in a probe), so a new run will not reproduce the published numbers
to the digit. That is why the 250 scored episodes of each published caller (8 callers) are saved in `results/scored-episodes/`. You can recompute the
per-caller result files from them offline, with no model and no key:

```bash
uv run python tools/score_run.py --report --root results/scored-episodes --results /tmp/recomputed
diff results/baseline_karen_s23g.json /tmp/recomputed/baseline_karen_s23g.json
```

The final reports (`tools/s14_results.py`, which produced `docs/results.md`, and `tools/s20_results.py`, which produced `docs/results-s20.md`) also read
private training-build manifests that are not in this repository, so those two documents cannot be regenerated here; their numbers come from the same
`results/*.json` files.

## Layout

| Path | What |
|---|---|
| `src/karen/` | the engine, config schema, checker (`checker.py`, `phrases.py`), runner, callers, test-set loader, training-data code |
| `configs/agents/` | 12 invented agent configs (9 training, 3 held out) |
| `data/test_set_v1.*` | the frozen test set and its hash |
| `tools/` | `score_run.py` (play and score), `s14_results.py` and `s20_results.py` (the reports), `make_data.py`, `make_plans.py` and `s20_data.py` (teacher training data), `s23_open_data.py` (Karen G's open-teacher calls and rows) and `s23_clean_check.py` (the Sonnet-free gate; it needs the earlier Sonnet episodes, which are not public), `train_adaption.py` (AutoScientist run), `fixer.py` and `agent_data*.py` (the agent-side line of work) |
| `results/` | scored episodes and result tables as JSON |
| `docs/` | one document per step; start with `docs/results-s23.md` (the released Karen G), then `docs/results.md` and `docs/results-s20.md` |
| `tests/` | the test suite |

The "Fixer" (`tools/fixer.py`) and the agent-side pairs (`tools/agent_data_v2.py`, `docs/fixer-pilot.md`, `docs/agent-data.md`) are a second,
unfinished line of work: for a turn where an agent broke a rule, find a verified correct reply so an agent-side model can later be trained
on good/bad pairs. No agent-side model was trained.

## Data

All data in this repository is invented. The agents, businesses, customers, phone numbers (the fictional `555-01xx` range) and caller
briefs are made up, and the held-out test configs are written with invented names and values. No real call text and no customer data is in
the repository. Seven of the nine training agent configs (`configs/agents/real_*.yaml`) were shaped after real agent types: they were written after
reading PII-scrubbed real calls for shape only (who calls and why, which tools the real agent has, what it must not promise), and every name,
number, price and date in them is invented (`docs/real-configs.md`).

## Intended use and misuse

Karen is a testing tool for people who build voice and chat agents: point it at your own agent, in a test environment, and see where the
agent breaks its own rules. Do not use it to call real phone lines you do not own, to harass anyone, or to pretend to be a real person or
a real customer. See the model card for limits.

## Licence

Code: Apache-2.0 (see `LICENSE`), the same licence as the base model Qwen3.5-9B. The adapter is Apache-2.0; the data is CC BY 4.0. The caller
lines in the data are outputs of open-weight models served by Adaption; those models' licences are their publishers' (see the data card).
