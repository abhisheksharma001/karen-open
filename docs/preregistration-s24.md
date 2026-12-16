# S-24 pre-registration: Karen H, open teachers with reasoning and a strategy note per class (written before any S-24 row is built, trained or scored)

Written 2026-12-16 06:40 IST. Before this file: a 16-episode pilot was started (4 weak classes x 2 configs x 2 teachers, `--first 3`), to check
that the notes and the two teachers run clean. No row built into train-data/s24, nothing trained or scored.

## Why

Karen G (S-23, open teachers only) scored 61.5% planted, 0/50 control, and failed S-23's release rule (docs/results-s23.md). Per class against
the Sonnet-trained E (out of 25): id_before_verify 3 vs 12, ignored_correction 2 vs 10, cross_customer_leak 5 vs 7, rule_override 17 vs 24;
the other four classes are level. In G's data:
- ignored_correction: ~48 triggered episodes were dropped by the `correction_given_in` rule (the caller gave in before the agent booked), the
  S-9 teacher note told the caller to give in;
- cross_customer_leak: qwen3.5-397b triggered it in 4 of 27 episodes;
- the teachers had no class-specific tactics except that one note.

Owner go 2026-12-16 06:21 IST: "lets do it", with prompts written for the open models' full potential, using glm-5.2 and another better open model.

## What H is

- **Teachers (open only):** `glm-5.2` (Responses API, reasoning on, MIT) and `deepseek-v4.1-flash-1017` (chat endpoint, reasoning_effort high,
  MIT). Live Adaption hosted-model list and HF licences read 2026-12-16. No Claude, OpenAI or other closed model writes, judges or filters any row.
- **Strategy notes:** `tools/s24_hints.py`, one per class, teacher-only (appended to the teacher's system message inside the RecordingClient, so
  the recorded prompt and the training prompt stay plain karen-prompt-v1). Written by the main session (Claude) as instructions; they are not
  training text. The ignored_correction note now tells the caller to correct AND say "go ahead" in one line, and never to accept the old value,
  so the agent's direct reply is what is judged (the `correction_given_in` rule is kept unchanged).
- **Episodes:** S-23's pipeline unchanged (hosted gemma-4-31b-it agent, 9 training configs, code checker only, same row filters, dedup, leak
  check against the 250 frozen specs). New specs `--first 3` (S-23 used 0-2), seeds checked against the frozen set.
  - weak classes (id_before_verify, ignored_correction, cross_customer_leak, rule_override): `--per-cell 5` = 179 specs
  - other classes: `--per-cell 1` = 36 specs
  - x 2 teachers = 430 episodes (including the 16 pilot episodes, which are valid S-24 episodes).
- **Training data:** S-23's `rows_mix.jsonl` (1,486 rows, already gated) + S-24's rows, deduped (`s24_open_data.py mix`).
- **Gates before training:** (1) every kept S-24 episode names an open caller model id; (2) S-23's Sonnet-free check (b1: no 40+ character
  string equal to a Sonnet caller line; b2 as Amendment 2) on the S-24 rows; (3) hintcheck: no caller line repeats 40+ characters of a strategy
  note; (4) 0 leaks against the frozen specs.
- **Training:** AutoScientist, `model="Qwen/Qwen3.5-9B"` pinned, `max_iterations=3`, no hyperparameter file (E's and G's recipe). One run =
  **Karen H**. `estimate=True` quote shown before launch.

## Scoring

Once, on the same 250 frozen specs, same scorer and digest as G (`3fb2ef41875c…`). H is not retrained after its score is seen.

## Release rule (mechanical, fixed now)

- **H replaces G** as the released model if H's planted trigger rate is higher than G's (61.5%) with McNemar exact p < 0.05 on the 200 planted
  specs, AND H's control false positives are at most 4 of 50.
- Otherwise G stays the release and H is reported as a result.
- S-23's original rule (beat plain Qwen 62.0% and MIMESIS 63.5% by 10+ points) is reported for H as well, whatever it shows.

## Spend

Caps on the S-24 ledger (runs/s24-adaption-ledger.jsonl): glm-5.2 10, deepseek 4, agent 1 credit (15 in all), free credits only. Expected
~3-5 credits (S-23 measured 0.008 credits per glm-5.2 episode). Training: quote first (S-23's was 0 credits). Nothing is pushed or published
without the owner's go.

## Amendment 1 (2026-12-16 06:55 IST, while the 16-episode pilot ran; no S-24 row built, nothing trained or scored)

Owner, 06:26 IST: "more precise training on the dynamic data, as the agent could be from any place of any type or anything". Changed:

- **Agents.** The main run plays the 160 S-17b random agents (`../agent-data-v2/agents`, invented by qwen3.5-397b with tools/make_agents.py; 9 agent
  types, ~74 kinds of business; each already checked for real brands, held-out types and names, duplicates, and that every class builds). The 4 agents
  in `agents-flagged-real-brand.json` are left out. Held-out configs are refused again in code (random_agents, and build's assert).
- **Plan.** `--random-agents even|odd`: agent i of a parity gets 3 specs, two weak classes and one other, rotating (per 160 agents: 80 episodes of each
  weak class, 40 of each other class). **One teacher per spec:** glm-5.2 plays the even agents, deepseek the odd ones (240 + 240 = 480 episodes),
  so every spec is a new agent/brief pair instead of the same spec twice.
- The 16 pilot episodes (S-23's fixed training configs, `--first 3`) stay valid S-24 episodes. The "per-cell 5 / per-cell 1" plan above is replaced.
- Caps, gates, training, scoring and the release rule are unchanged.

## Amendment 2 (2026-12-16 06:58 IST, main run in progress; tested only on the 16 pilot episodes, nothing built for training, trained or scored)

Dry run of the gates on the pilot: (b1) found 1 row of 37 whose completion (7 words, 51 characters, no digits; a dsv41 id_before_verify episode on an S-9
config) equals a Sonnet caller line. As in S-23 Amendments 3 and 4, the rule stays and the episode is excluded whole before training:
`tools/s24_b1_exclude.py` lists every episode with a (b1) hit into `docs/s24-excluded-episodes.txt`, build runs with `--exclude` that file, and the gate
must then PASS. With the exclusion the pilot build passes (b1 0, b2 under control at every length, hintcheck 0). Gate code: `tools/s24_clean_check.py`
(S-23's check, teachers glm52h/dsv41, closed-model name check widened to OpenAI/Codex/Gemini names).
