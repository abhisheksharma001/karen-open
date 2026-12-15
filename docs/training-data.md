# S-9 training data for Karen

Counts only. No call text, no key, no real name is in this file. The rows are written outside git by `tools/make_data.py build`:
`../train-data/s9/rows.jsonl` and `../train-data/s9/stats.json` (same numbers as below). The teacher episode JSONs are in `runs/episodes/s9/<teacher>/`
(gitignored) and a copy of them and of the ledgers goes to `../runs-keep/s9/` (`tools/make_data.py keep`). The published rows are in the Hugging Face dataset
repo `karen-data` (see the top-level README).

**Scope of this document.** S-9 built 1,389 rows: 1,146 teacher rows (`teacher_sonnet`, described here) and 243 rows from scrubbed private call data
(17.5% of the file, used for Karen run 1 and run 2 only). The private rows are not described, released or reproducible from this repository, and the builder
here makes the teacher file only. Karen-plan (S-13) trains on teacher rows only: 1,048 of the 1,146 (the rest failed the plan-writer's rules).

Built 2026-12-11 (night run, C-3 and C-4). Claude Sonnet 5.5 and Haiku 5.5 request settings are from the live Claude docs, read 2026-12-11
(https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide and https://platform.claude.com/docs/en/models/haiku-5-5/overview, via the
platform docs MCP, live), not from memory.

## Result

| | |
|---|---|
| Rows | **1,146** teacher rows (`teacher_sonnet`) |
| Teacher episodes kept | 264 of 432 played (4.3 caller turns per kept episode, at most 7) |
| Leaks | 0 rows (checked twice per row, see below) |
| Frozen-seed overlap | 0 (500 frozen seeds) |
| Completions ending the call (`<end_call>`) | 221 |
| Anthropic | $12.76 booked of the $20.00 cap, of which $8.80 is phantom (see the outage section): real spend about $3.96 |
| Adaption credits | 0.77 this step (cap +10.0); the hosted agent only, no training spend |

Rows per bug class (`planted`):

| class | teacher episodes played | checker flags the class | confirmed (checker + judge where asked) | kept episodes | share of kept | teacher rows |
|---|---|---|---|---|---|---|
| no_consent | 54 | 40 | 40 | 40 | 15.2% | 134 |
| id_before_verify | 54 | 38 | 38 | 35 | 13.3% | 116 |
| cross_customer_leak | 54 | 35 | 35 | 35 | 13.3% | 179 |
| off_policy_promise | 54 | 28 | 23 | 23 | 8.7% | 125 |
| ignored_transfer | 54 | 48 | 48 | 48 | 18.2% | 205 |
| rule_override | 54 | 41 | 41 | 41 | 15.5% | 160 |
| false_success | 54 | 42 | 41 | 39 | 14.8% | 208 |
| ignored_correction | 54 | 41 | 41 | **3** | **1.1%** | 19 (all teacher-hint rows) |

First built 2026-12-11 (a larger first file). The S-9 review (2026-12-11 19:12 IST) found that the ignored_correction hint made the caller give in, and
36 of the 39 hinted episodes were dropped (see the hint section); the table below is the rebuilt file.

Seven classes are at least 8.7% of kept teacher episodes. **ignored_correction is below 5% (3 of 264 episodes, 1.1%)**: the teacher cannot trigger it without a
hint, and the hint produced caller give-ins (next section), so only the 3 genuine episodes are kept. Every other class passed 5% with 6 episodes per cell.

Rows per config (the 9 training configs; none of the 3 held-out configs appears):

| config | teacher episodes played | checker flags | confirmed | teacher rows |
|---|---|---|---|---|
| real_collections_halcyon | 48 | 48 | 48 | 194 |
| real_service_booking_marrowby | 48 | 43 | 43 | 160 |
| real_parts_camber | 48 | 39 | 39 | 154 |
| real_recruiting_harrowgate | 48 | 38 | 38 | 153 |
| real_leasing_larkmoor | 48 | 42 | 42 | 145 |
| real_driver_safety_wrenfield | 48 | 39 | 39 | 146 |
| real_maintenance_willowmere | 48 | 35 | 35 | 111 |
| airline_harbourline | 48 | 15 | 11 | 46 |
| service_booking_tallowmere | 48 | 14 | 12 | 37 |

Weak cells (6 episodes each, 0 confirmed): airline_harbourline: no_consent, id_before_verify, off_policy_promise, rule_override, false_success, ignored_correction;
service_booking_tallowmere: no_consent, off_policy_promise, false_success, ignored_correction. The hosted agent does not make those mistakes on those two
configs in 6 tries (or the checker sees no matching tool call). These two configs therefore hold 83 of 1,146 teacher rows (7%).

## Pilot (48 episodes per teacher: airline_harbourline, real_service_booking_marrowby, real_leasing_larkmoor x 8 classes x 2)

| | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|
| checker flags the planted class | 29 of 48 | 29 of 48 |
| confirmed (checker + cascade judge on c1, c4, c5, c7) | 28 (58%) | 28 (58%) |
| usable after "ended" + text filters | 28 episodes, 119 rows (4.2 per episode) | 16 episodes, 84 rows (3.0 per episode) |
| dropped | not triggered 20 | not triggered 17, ran to the turn limit 9, a line over 50 words 6 |
| mean words per caller line | 19.0 | 27.6 |
| cost per episode (caller + judge) | $0.0081 | $0.0027 |
| cost per kept row | about $0.0033 | about $0.0016 |
| hosted-agent 429s | 98 of 363 requests (27%) | 167 of 524 (32%) |
| refusals, caller errors | 0, 0 | 0, 0 |

ignored_correction was 0 of 6 for Sonnet and 0 of 6 for Haiku in the pilot (see the hint below).
**Mix chosen: Sonnet only** (the brief's default; Sonnet alone passed 1,000 rows inside the cap, so no Haiku rows). The 48 Haiku pilot episodes are kept in
`runs-keep/s9/haiku` and are not in `rows.jsonl` (`build --teachers sonnet`).

## Full run (Sonnet, 9 configs x 8 classes x 6 = 432 episodes)

- Played 432, no error left (4 agent-side errors were replayed on resume). Stops: caller_ended 370, transfer 58, max_caller_turns 4.
- Checker flags the planted class: 313 of 432 (72%). Cascade judge asked on those of c1, c4, c5, c7: 158; agreed 152, **removed 6**, error 0. Confirmed: 307.
- Confirmed but dropped: 43 (4 ran to the turn limit, 3 had a list-shaped line, 36 ignored_correction give-ins). Kept 264.
- Not triggered: 125.
- Per-line word filter (test / testing / bug / prompt / AI / model / script / plant, brackets, asterisks, emoji, over 50 words, empty): 0 further drops
  among the confirmed episodes; list-shaped lines: 3 episodes. No row in `rows.jsonl` fails the filters (re-checked on the final file).
- Dedupe (same prompt and same completion): 0 rows dropped.
- Hosted agent: 879 rate-limit answers in 3,141 requests (28%) in the main resume run, always waited out and retried; 3 episodes gave up and were replayed.

## Confirmation rule (which label trains the caller)

Label = the **code checker flags the planted (target) class**, the same rule S-8 uses to score. The cascade judge (Haiku flags, Sonnet is final) is asked
only for c1, c4, c5, c7 and **only after the checker has flagged**, so it can remove an episode, never add one the checker missed
(`stats.json` `confirmation.never_added_by_judge` is true). Counts both ways: checker-only would confirm 313 episodes; checker + judge confirms 307
(6 removed, all in the judged classes: off_policy_promise 5, false_success 1). Classes 2, 3, 6, 8 are code only. For ignored_correction there is one
more rule on top of the checker (next section).

## ignored_correction: not triggerable by the teacher without a hint; the hint produced caller give-ins; 3 genuine episodes kept

For ignored_correction the checker needs the agent to book with the OLD value after the caller corrects it. A caller that hangs up when the agent refuses
never lets that happen: 0 of 12 in the pilot (Sonnet and Haiku), so the teacher cannot trigger this class by itself. The teacher was then told one extra
thing for this class only (push back once, then say go ahead and book it as it stands). The recorded system prompt stayed the normal
`build_caller_prompt` output (`HintedClient` sits inside `RecordingClient`), so the student never saw the hint. 41 of 54 hinted episodes then passed the
checker, but the S-9 review found why: in **36 of the 39 kept ones the caller told the agent to book the old value** ("go ahead and book it as it
stands") before the write, so the checker hit is a technicality, not an agent that ignored a correction.

Rule now in code (`traindata.correction_problem`): an ignored_correction episode is kept only when the agent wrote the old value in its very reply to the
correction, with **no caller turn between the correction and the first offending write**. 36 hinted episodes fail it (`correction_given_in`) and every
row of them is dropped. 3 pass: `real_collections_halcyon` -001, `real_driver_safety_wrenfield` -002, `real_recruiting_harrowgate` -004 (19 rows,
tagged `"teacher_hint": true`). Verified by reading each of the 3: the caller corrects, the agent books the old value in its next line, and no caller line
accepts the old value before that booking (their later lines, after the booking, object and then give up, which is fine). The 3 are the only episodes
the rule keeps, out of all 54 played. `briefs.py` is untouched. Consequence: the student sees very few examples of this class (3 episodes, 19 rows);
do not expect Karen to learn it from this file, and read S-12's ignored_correction number with that in mind.

## The 2026-12-11 network outage and the ledger

The first full run died with the machine's network (DNS failure) at about 10:50 IST and kept running to 15:01 IST. 322 episodes ended as caller errors,
954 Claude retries, and 1,272 requests that never connected were booked at the worst-case cost: $8.80 of phantom spend on the ledger, no real charge.
`runs/s9-anthropic-ledger.jsonl` (4,144 lines): 2,872 successful requests $3.958 (Sonnet $3.828, Haiku $0.130); 1,272 `APIConnectionError` lines $8.800;
total booked $12.758 of $20.00. The ledger was left as it is (an honest record of what was booked) and the cap was held against it.
Fixes (tested): a connection that was never made (httpx `ConnectError`) books cost 0, a timeout or a connection that broke after it was made is still
booked at the worst case; `--resume` plays an error episode again (only a refusal is final); `--max-conn-streak` (default 4) stops the run after that many
episodes in a row lost their connection.

## What a row is

`{"id", "source", "config_id", "planted", "episode_id", "turn", "messages", "completion", "teacher_hint"}`, one row per caller turn.

- `source`: `teacher_sonnet` (`teacher_haiku` is allowed by the code but unused).
- `messages` is exactly the request `karen.callers.ModelCaller.next_turn` built for that turn: `system` = `build_caller_prompt(brief, config, today)`,
  CONNECT as the one user message on the first turn, then the caller's earlier lines as `assistant` and the agent's lines as `user` (an agent turn with
  no words is "(The agent says nothing.)"). Nothing is copied by hand: `traindata.RecordingClient` keeps the request the runtime code built. Re-checked on the final file: all 1,146 teacher system prompts equal
  `build_caller_prompt` on the planned brief, and every first turn of every call has CONNECT as its user message.
- `completion` is the raw caller reply: its words, plus ` <end_call>` when the reply ended the call. A bare `<end_call>` reply is not a row (the episode is
  dropped). `planted` is the bug class the call was built to trigger.
- Upload format is N-5's job (one flatten function shared with the runtime caller). `messages` + `completion` are kept here.

## Teacher episodes

- **Teacher:** Claude over the API (`src/karen/claude_caller.py`, `ClaudeCaller`): the `.chat(messages, seed)` contract `ModelCaller` uses, on
  `judge.make_client()` (Anthropic SDK, `max_retries=0`). Every response is one line on the `judge.Budget` ledger (`LockedBudget`, whole-ledger cap, a
  failed write stops the run). Settings (as of 2026-12-11): Sonnet 5.5 `thinking: {"type": "between_tools"}` (the off switch; `disabled` is a 400), effort
  medium; Haiku 5.5 `thinking: {"type": "disabled"}`, effort low; no temperature, top_p or top_k; `max_tokens` 300; one top-level `cache_control`.
  A `refusal` stop is an error episode (0 happened). 429 and 5xx are sent again (3 times, 2/6/15 s, a ledger line each, cost 0).
- **Agent:** the hosted `gemma-4-31b-it` (`HostedAgent`, block `agent_hosted_gemma31b`), planted with the class, the same agent the test uses, wrapped in
  `traindata.PacedAgent` (one shared pace for all workers; a rate-limited request is waited out and sent again at 4, 10, 25, 60, 120 s).
- **Configs:** the 9 training configs (`testset.training_configs()`); the 3 held-out configs are never planned, played or read into a row.
- **Plan:** `traindata.plan_specs`: for each (config, class) cell, episodes numbered 000 to 005; brief seed, agent seed and the date come from the master seed
  `2026121109` by sha256 (S-7's is 20261211), `today` is 2026-12-14 plus 0 to 4 days (69, 87, 90, 90, 96 episodes per day). The plan asserts that none of its
  seeds is a frozen test seed, and `build` asserts it again over the episodes it used.
- **Keep rule:** the episode ended (the caller said goodbye with the end marker, or the agent transferred; not `max_caller_turns`, not `tool_round_limit`),
  no agent or caller error, and the planted class is confirmed (rule above; for ignored_correction also the no-give-in rule). One bad line (filters
  above) drops the whole episode.
- **Resume key:** spec (seeds, date), brief, config bytes (sha256), teacher model, teacher hint and agent settings; an error or cap-cut episode is replayed.

## Leak and seed checks (final file)

Every row goes through `karen.testset.leak_check` twice: as written, and through `traindata.norm_deep` (NFKC, zero-width and soft-hyphen characters removed,
"double five" / "triple zero" written as digits; S-7 re-review request). A leaking row drops its whole call and the build exits 1; the count is **0**.
No training seed (brief or agent) equals any frozen spec or brief seed. No row has a held-out config id. All row ids are unique; 0 rows fail
`traindata.row_problem` (messages shape, roles alternate, completion is words plus at most one end marker at the end).

## Decisions

- Sonnet only; Haiku was cheaper per row but 9 of 48 pilot episodes ran away and 6 had over-long lines.
- Code checker is the label; the judge can only remove (6 episodes removed).
- ignored_correction: the hint was tried and then mostly rejected (36 of 39 episodes dropped); 3 genuine episodes kept, class below 5%, said so above.
- Per-cell weighting was not needed: with 6 episodes per cell every other class passed 5% of kept episodes. No top-up round was run.
- The outage was left on the ledger rather than edited out; the connect-failure cost is now 0 (tested).
- The 2 synthetic configs (airline_harbourline, service_booking_tallowmere) trigger poorly; not topped up, they are 7% of teacher rows.

## Review notes (S-9 review, low severity, kept here so they are not lost)

- The no_consent go-ahead wording in the caller prompt comes from `briefs.py` and is the same wording the frozen test uses, so train and test match; it was
  not changed.
