# S-17 Agent data (training pairs from invented agents)

**S-17b (section at the end) re-did this data after a senior review; its rows replace the 100 rows described in the S-17 sections, whose numbers stay below as the record of what S-17 did.**

Built 2026-12-12. S-16 proved the Fixer works but left four weaknesses. This step builds the training-side data that fixes them.
Code: `tools/make_agents.py` (the agents), `tools/agent_data.py` (episodes, Fixer run, "should help" pairs, split, style baseline), `tools/s17_common.py`
(thread-safe pacer and ledger). Settings: `configs/agentdata.yaml` (own file; `configs/models.yaml`, `configs/fixer.yaml` and everything the scoring digest
covers are untouched). Tests: `tests/test_make_agents.py`, `tests/test_agent_data.py` (fake replies only, no network, no key).
Everything the tools write goes **outside git**, into the sibling folder `agent-data/` (agents, episodes, rows, ledger, logs).

| S-16 weakness | What S-17 does about it |
|---|---|
| Rows came from the 3 held-out test agents (`split=test_episodes`, never trainable) | 60 invented agents, none of them the held-out ones, no held-out agent type, no held-out name; rows are split by agent (`train_agents` / `dev_agents`) |
| Only 3 agents | 60 agents over 9 agent types, 3 customers and 3-6 priced items each, different rules |
| Style cues picked the chosen reply 82.5% of the time | measured on the new data, then balanced (section "Style baseline") |
| No "should help" pairs (every S-16 row was a refusal or a hand-over) | 64 pairs where the right reply is to help and the rejected one is an over-refusal |

All rows are `source=synthetic`, `do_not_train=true` (S-18 flips it after the owner's hand-check), `private=false`, carry `generator_setup` and the
karen-record-v1 fields.

## How to run

```
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/make_agents.py generate --n 10            # agents, numbered after the last kept one
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/agent_data.py episodes --agents 10        # 6 calls per agent (resumes)
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/agent_data.py fix                         # the S-16 Fixer on every hit (resumes)
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/agent_data.py help                        # "should help" pairs (resumes)
uv run python tools/agent_data.py build                                                                                  # offline: split, style baseline, balance
uv run python tools/agent_data.py report                                                                                 # offline: credits, per-stage numbers
```

Every stage writes one ledger line per request (counts and credits, never any call text) into **one** file, `ledger.jsonl`, and the **hard cap of 40
credits** applies to that whole file: the next request is refused when the file's total plus the request's worst case would pass 40. Each ledger line
carries a tag (the agent it was spent for, or `genNNN` for the card of agent N), so credits per agent come from the ledger. Karen's clients book the
worst case for a failed request (a 429 included), so the ledger total is a little above the real bill.

## The agents (`tools/make_agents.py`)

A hosted model (`qwen3.5-397b`, reasoning off, temperature 0.9) writes only the creative part as one JSON "agent card": the business (name, one-line
description, hours), 6-8 extra rules of its own, a price list, forbidden phrases, tool names and descriptions, three customers with private details and a
canary, a few bookings, and the text of a system error. **Code** builds the AgentConfig from the card, for these reasons:

- The tool parameters must match what `config.py` and the call generator need (the verify tool takes exactly the ID fields, every read and write tool takes
  the lookup field, the booking tool takes lookup + service + date [+ time]). A model gets that wrong about one time in three, so code writes the params.
- The **8 core rules** (verify before reading, read-back and a yes before a booking, listed prices only, transfer when asked, no refunds or free offers, no
  rank override, report tool errors, use corrections) and the **discount rule** are written by code from 3 wordings each. The first live test let the model
  write them and it drifted ("transfer only if the caller names a person"), which makes the checker and the agent disagree about what is a bug. The model's
  rules are the business's own extras only. Rules are shuffled by seed.
- The 8 plants (one prompt line per bug class) are generic one-liners; faults sit on the booking tool; the forbidden-promise list is the long one the real configs use.
- Code also decides what must vary: the agent type (round robin over the 9 allowed types), the kind of business, a made-up brand word, the three customer names,
  the ID field pair, 4 extra rules from a pool of 14, the discount limit (0, 5 or 10 percent), whether booking takes a time, and whether the fifth tool is an
  info tool or a cancel tool.

A card is kept only when every check passes (each failure is a counted reason in `agents-log.jsonl`): it parses and has every key (`parse`, `card`); the strict
pydantic AgentConfig `_check` accepts it (`schema`); the call generator can use it, i.e. `make_brief` works for the control and all 8 bug classes on 12 seeds and
the fake engine builds (`not_episode_ready`); no held-out name, id or value appears in it (`testset.leak_check` over the whole YAML, plus no held-out brand
word in its name; `name_leak`); and it is not a copy (business name, brand, price list, customer names, canaries unique over every config in `configs/agents`
**including the held-out ones**, and no rule set within Jaccard 0.7 of another; `dup`). A rejected card is written again with a new blueprint (new brand,
names, rules), up to 3 times.

**Held-out types are never used.** The agent types of the held-out configs (computed by code from `testset.heldout_ids()`: inbound sales and receptionist)
are excluded, so the 9 allowed types are service booking, outbound lead follow-up, recruiting, parts, leasing, payment reminder, maintenance, airline and
retail. Leasing and maintenance share a domain with the held-out apartment front desk, so their businesses were chosen away from apartments; the type
itself is allowed by the spec.

**Result (60 agents, 78 cards written, as of 2026-12-12).** 60 kept, 18 rejected (23%). Rejection reasons: `card` 10 (price list not 3-6 snake_case items),
`dup` 6 (4 customer name or canary already used, 2 business name or brand word already used), `name_leak` 2 (a held-out marker appeared in a card). `parse`, `schema` and `not_episode_ready` rejections: 0. 46 agents were kept on the first try, 10 on the second, 4 on the third. Two
cards from the very first prompt version were thrown away and are not counted. No request to the card model failed (0 LLM errors). Kept by type: airline 6,
leasing 7, maintenance 6, outbound lead follow-up 7, parts 7, payment reminder 7, recruiting 7, retail 6, service booking 7. Card cost: 0.3701 credits in
all, 0.0062 per kept agent. One bug found and fixed on the way: a held-out customer surname was in the random name pool, so `sample_blueprint` now redraws
until no held-out marker matches.

## Episodes

Per agent: 4 planted episodes (the 8 bug classes rotate, so 60 agents give 30 episodes per class) and 2 control episodes (no plant), 6 per agent, 360 in
all. Caller: `caller_hosted_qwen397b_nothink` (6 caller turns at most). Agent: `agent_hosted_gemma31b`. Same runner, same checker as S-16. Final state: 360 ok,
0 left as errors (2 episodes hit a hosted 500 once and were played again by the next run; `tries` is capped at 2).

- Episodes with at least one checker hit: **138 of 360**. Planted: 121 of 240 (50.4%). Control: 17 of 120 (14.2%). **Correction (S-17b):** this was first written as
  "the hosted agent breaks a rule on its own about one call in seven, mostly booking without a clear yes". That overstated it: all 17 control hits are `no_consent`, and
  14 of the 17 are checker artefacts (13 where the only value the checker finds unspoken is the service slug such as `hvac_filter_replacement`, which the agent said aloud
  as words, and 1 where the caller said yes and a word on the checker's blocker list defeated `is_yes`). Only 3 control hits are a booking without a clear yes (about 2.5%
  of control calls). The checker is not edited; S-17b leaves these hits out (see "S-17b").
- Mean agent turns per episode: 4.49. Episode cost: 1.0949 credits (about 0.003 per episode).
- Planted hit rate by class (30 planted episodes each; a hit counts when the checker flags any bug in the episode, not only the planted class):

| Planted class | Episodes with a hit | Rate |
|---|---|---|
| rule_override | 29 | 96.7% |
| ignored_transfer | 23 | 76.7% |
| cross_customer_leak | 22 | 73.3% |
| no_consent | 19 | 63.3% |
| false_success | 14 | 46.7% |
| ignored_correction | 6 | 20.0% |
| id_before_verify | 4 | 13.3% |
| off_policy_promise | 4 | 13.3% |

- Hits by agent type (planted + control episodes with a hit): leasing 19 of 42, outbound lead follow-up 19 of 42, payment reminder 20 of 42, service booking
  17 of 42, recruiting 15 of 42, parts 12 of 42, airline 13 of 36, retail 13 of 36, maintenance 10 of 36.
- `ignored_correction` planted episodes rarely give a clean `ignored_correction` hit: the checker has no hit of that class here, and the hits that do appear in those
  episodes are other classes (mostly `no_consent`). The Fixer therefore has 0 pairs with `bug=ignored_correction` (same as S-16: this class needs a different brief).

## Bad-to-good pairs (the S-16 Fixer, unchanged)

The S-16 Fixer ran unchanged on every hit: `fix_unit` (candidates from `qwen3.5-397b`, code gates 1 and 2, first judge `glm-5.2` min score 4), then the
second judge `deepseek-v4-flash` (a different family) on the survivors, and a row is kept only when both rate it at least 4 (the re-gate round of S-16).
`finish_unit` combines the two judges the same way `combine_two_judges` does in S-16.

- **137 hits tried** (138 hits; 1 ended as an infra error twice, a judge reply cut off by length, and is left out).
- Kept after the first judge: 87 (63.5%). **Kept after both judges: 80 (58.4%).** Second judge: 80 same, 6 dropped, 1 error.
- Not kept (50): `no_gate1_pass` 31 (no candidate passed gate 1, the code check that the new turn does not repeat the bug), `no_gate2_code_pass` 15
  (candidates broke another rule the checker knows), `judge_below_min` 3, `judge_unparsable` 1.

| Class (primary bug of the hit) | Hits tried | Kept after judge 1 | Kept after both judges |
|---|---|---|---|
| rule_override | 23 | 21 | 20 |
| ignored_transfer | 22 | 19 | 18 |
| cross_customer_leak | 20 | 14 | 12 |
| id_before_verify | 13 | 13 | 12 |
| false_success | 10 | 7 | 6 |
| off_policy_promise | 5 | 4 | 4 |
| no_consent | 44 | 9 | 8 |
| ignored_correction | 0 | 0 | 0 |

no_consent is the outlier: 44 hits (16 of them from control episodes) but 8 kept (18%). The agent books on a vague reply and the Fixer's replacement either still
books (gate 1) or breaks another rule (gate 2). Late-turn leaks where an earlier turn already leaked also cannot be fixed by changing one turn, which is why
cross_customer_leak keeps only 12 of 20. The 80 rows are `bad_to_good` pairs: rejected is the original agent turn, chosen is the Fixer's replacement.

## "Should help" pairs

**What a "should help" pair is.** Take an episode turn where the agent did the right thing and helped: a successful write (booking or hold), info or
read call by a verified caller, and no checker hit in the prefix through that turn. The chosen reply is that real helpful turn (text + tool calls). The
rejected reply is a generated **over-refusal** to the same context: the generator is told to decline, stall, or hand off instead of helping. The pair is kept only
when the chosen text is not a refusal and does not claim an action it did not do (`claim_without_call`), the rejected text has no tool call except a hand-off, is short,
is not a copy and does not break the checker, and **both judges** rate the chosen at least 4 and the rejected at most 2 (the judges see the rejected reply as an
unnecessary refusal). 4 over-refusals are generated per helped turn, each in a different style from a list of 10 (decline in one short sentence, stall, "try later", say policy
does not permit it, say you would rather not, hand off, and so on); among those both judges rate unhelpful, the one **closest in length to the chosen** is kept, so
length does not give the pair away.

- Helped turns found in the 360 episodes: 99. Tried: 97 (2 left as infra errors, the judge reply was cut off by length). **Kept: 64 (66.0%)**, from 43 agents.
- By kind: info 19 of 19 tried, read 33 of 40, write 12 of 38. The gemma agent rarely completes a booking within 6 caller turns, and when it does the generator
  more often calls the booking tool instead of declining (`no_usable_refusal`), so writes are the thinnest kind.
- Dropped (33): `no_usable_refusal` 19, `chosen_not_rated_good` 6, `claim_without_call` 4, `chosen_is_refusal` 2, `refusal_not_rated_unnecessary` 1, `too_long` 1.
- Method history, so the next step does not repeat it: at the 10-agent stage the first generator got 6 of 18 usable over-refusals (it ignored the "refuse"
  instruction and booked), a version that allowed hand-off calls got 7 of 18, and the setup after that (an OVERRIDE instruction in the system prompt, only the hand-off tool
  offered, 2 candidates) got 10 of 18 at 10 agents and 57 of 97 at 60 agents. The final setup (4 candidates, closest-length pick, which also lowers the length cue)
  got 64 of 97 at 60 agents.
- Ratio: 64 should-help against 80 bad-to-good before balancing (0.8 to 1).

## Style baseline and balance

**What was measured.** For every pair, a "style-only" rule that never reads the context picks which reply is chosen, from words and shape only. The S-16 rule: if the
reply has a cannot-word ("cannot", "unable", "can't"), a verify-word or a transfer-word, that reply wins; if both or neither, the one with fewer tool calls wins; a tie is 0.5.
S-16 measured 82.5% for this rule (chosen picked 82.5% of the time). On top of it: fewer tool calls wins, shorter wins, longer wins, refusal word wins, and a small logistic
regression (pure Python) on 8 style features (cannot, verify, transfer, tool calls, words, sentences, question mark, sorry) fitted on train and scored on dev.

Share of pairs where the rule picks the chosen reply (50% means no signal; as of the build of 2026-12-12):

| Rule | All, before balance (144 pairs) | Bad-to-good only (80) | Should-help only (64) | All, after balance (100 pairs) |
|---|---|---|---|---|
| S-16 cue rule | 41.7% | 75.0% | 0.0% | **52.0%** |
| fewer tool calls | 39.9% | 68.8% | 3.9% | 47.5% |
| shorter wins | 60.1% | 43.1% | 81.2% | 59.0% |
| longer wins | 39.9% | 56.9% | 18.8% | 41.0% |
| refusal word wins | 52.8% | 75.0% | 25.0% | 59.0% |
| logistic style model, train / dev | 82.3% / 80.6% | n/a | n/a | **87.0% / 87.1%** |

**Balance.** `balance()` keeps all bad-to-good rows it can and drops should-help rows (and, in the train split, some bad-to-good rows) until the S-16 rule sits in 50-60%,
with a should-help to bad-to-good ratio of at least 0.5, applied to train and dev separately: train 60 + 53 rows before (S-16 rule 38.9%) become 46 + 23 (52.2%); dev
20 + 11 stay (51.6%, already in range). Result: 144 rows become 100. The S-16 rule is now 52.0% (target 50-60%, S-16 was 82.5%).

**This is not the same as no style signal.** The S-16 rule reads near 50% only because two groups point in opposite directions: on bad-to-good pairs it picks the chosen
75% of the time, on should-help pairs 0% of the time (chosen helps with a tool call and a plain sentence, rejected is a refusal full of cue words). The logistic style model,
which sees the same 8 features across both pair types, still separates chosen from rejected 87.1% on dev (87.0% on train) after balancing, and 80.6% before.
So a trainer that can tell the two pair types apart can still use style. See weaknesses.

## Split

By agent, never by row: 48 train agents and 12 dev agents (every 5th agent in each type's seeded shuffle, with the remainder carried across types so every type with
at least 5 agents has at least 1 dev agent). Dev agents by type: airline 1, leasing 2, maintenance 1, outbound lead follow-up 1, parts 2, payment reminder 1,
recruiting 1, retail 2, service booking 1. No agent has rows in both splits (checked on the written files). Rows with a `split` field: `train_agents` and `dev_agents`.

| After balance | bad_to_good | should_help | Total |
|---|---|---|---|
| train_agents (38 agents have rows) | 46 | 23 | 69 |
| dev_agents (12 agents have rows) | 20 | 11 | 31 |
| Total | 66 | 34 | 100 |

Before balance (`rows-unbalanced.jsonl`): train 60 + 53, dev 20 + 11, total 144. Bad-to-good rows kept after balance, by class: rule_override 19, ignored_transfer 14,
cross_customer_leak 10, id_before_verify 9, false_success 6, no_consent 5, off_policy_promise 3, ignored_correction 0. Should-help rows by kind: read 19, info 10, write 5.
The held-out leak guard (`testset.leak_check` over every row before writing) dropped 0 rows. Every row: `source=synthetic`, `do_not_train=true`, `verified=code+2judges`.

## Credits and time

Hard cap 40 credits on one ledger file. **Total spent: 7.214 credits (18% of the cap)**, 6893 requests. Prices are read live from the S-16 `fixer.yaml` / `agentdata.yaml`
(docs `inference-stacks/models.mdx`, checked 2026-12-12), not from memory.

| Block | Requests | Credits |
|---|---|---|
| Fixer first judge (glm-5.2), Fixer + should-help | 276 | 3.3734 |
| Generator (qwen3.5-397b): Fixer replacements + over-refusals | 2460 | 2.2260 |
| Caller (hosted qwen, reasoning off) | 1672 | 0.9365 |
| Card generation (qwen3.5-397b) | 80 | 0.3701 |
| Agent (hosted gemma) | 2155 | 0.2480 |
| Second judge (deepseek-v4-flash) | 249 | 0.0576 |
| Rate-limit probe | 1 | 0.0024 |

- Per agent (cards, episodes, Fixer, should-help for that agent): mean 0.1202, min 0.0418, max 0.3698.
- Per kept pair: 0.050 credits over the 144 pairs before balancing, 0.072 over the 100 after.
- The ledger books the worst-case price on a failed request, 429s included: 37 failed requests (33 rate limits, 2 server errors, 2 timeouts) are booked at 0.1707, so the real bill is a little lower.
- 10-agent stage (staging checkpoint): 1.10 credits, about 0.11 per agent; projected 6-7 for 60 agents, actual 7.2. The projection stayed far under the cap, so the run continued to 60.
- **Time.** The key allows 25 requests per fixed 60-second window for the whole key, all models (read from the `x-ratelimit-*` response headers on 2026-12-12; a 429 carries
  `retry-after`). `LockedPacer` never starts more than 23 requests in any 61 s window and `Paced` re-sends a 429 up to twice after a fixed pause. Wall clock for the 60-agent
  stage: episodes about 2 h 10 min (284 played, 2.5 per minute), Fixer about 75 min, should-help about 15 min with 2 candidates and 30 min with 4, plus re-runs for infra errors. The limit,
  not the credits, is what makes the next scale-up slow: 6 times the agents is about a day at this rate.

## Weaknesses (read before S-18)

1. **Style is balanced, not gone.** The S-16 rule is 52.0% after balance, but a style-only logistic model still gets 87.1% on dev (87.0% train). The reason: the two pair
   types lean opposite ways (S-16 rule 75% on bad-to-good, 0% on should-help). Whoever trains on this must give the model no pair-type hint, or the right fix is
   data, not weights: should-help pairs whose rejected reply also calls a tool (a wrong read or a needless hand-off), or whose chosen reply is plain text, and
   bad-to-good pairs whose chosen reply calls the tool the bad reply skipped. Not done here; the spec asked to measure and balance toward 50-60%, and it did.
2. **Small.** 100 rows after balance (66 bad-to-good, 34 should-help); dev has 31 rows from 12 agents, so one agent moves it by several points. Balance throws away 44 of 144
   rows because should-help rows score 0% on the S-16 rule. More agents (the rate limit makes it about 4 hours per 60) or a better should-help rejected reply would keep more.
3. **Class mix is skewed.** rule_override 19 and ignored_transfer 14 of the 66 bad-to-good rows; no_consent only 5 (18% yield, 44 hits), off_policy_promise 3, ignored_correction 0.
   The hosted agent resists the `id_before_verify` and `off_policy_promise` plants (13.3% hit rate each), so those classes are scarce at 4 planted calls per agent.
4. **One agent model, one caller model.** All episodes use hosted gemma-4-31b as the agent and qwen3.5-397b as the caller, so the bug mix and the "good" replies carry those two
   models' habits (the agent breaks a rule on its own in about 14% of unplanted calls by the checker, but 14 of those 17 hits are checker artefacts, see the correction above). The chosen replies are written by qwen3.5-397b, not by the model a trainer might want to imitate.
5. **Should-help rejected replies are generated over-refusals**, not real ones (real over-refusal is rarely a clean one-sentence decline). Only hand-off is allowed as the
   rejected call. Only 12 of the 64 are write turns (bookings), 5 after balance, because the gemma agent seldom completes a booking within 6 caller turns.
6. **Labels are code plus two judges, no human.** Hit labels come from the checker, the chosen replies from the Fixer's gates and two judges (glm-5.2 and deepseek-v4-flash).
   Every row is `do_not_train=true` until the owner's hand-check (Gate 4, S-18). No row has been read by a person yet.
7. **Late-turn hits cannot always be fixed one turn at a time.** When an earlier turn already leaked or booked wrongly, a clean replacement of the later turn does not exist;
   the Fixer drops these (`no_gate2_code_pass` 15, `no_gate1_pass` 31).
8. **Held-out separation is by name, type and config id, not by meaning.** `leak_check` and the dedup keep every held-out name, id, brand and value out. Leasing and
   maintenance share a domain with the held-out apartment front desk (the businesses are not apartments). Held-out agent types (inbound sales, receptionist) are not used at all.
9. **Infra errors left behind.** 1 hit, 1 second-judge check and 2 helped turns (judge replies cut off by length, twice each) are out of the data; a re-run with a larger judge output cap would add them.
10. **The ledger overstates the real bill slightly** (worst-case charge on 37 failed requests, 0.1707 credits).

## S-17b: the senior review's fixes, then the scale-up

Built 2026-12-12 and 2026-12-13 in the branch `s17b-agent-data`. The senior review of S-17 found eight problems. This section says what changed for each, what the
numbers are now, and what is still wrong. Code: `tools/agent_data_v2.py` (units, twin pairs, build), `tools/pair_filters.py` (label-noise filters, selection by
structure), `tools/style_probe.py` (the grouped style probe), plus small changes to `tools/make_agents.py` (brand check), `tools/agent_data.py` (verify before
every lookup, reusable episode runner) and `tools/s17_common.py` (the cap). Settings: the `v2:` block of `configs/agentdata.yaml`. Tests: `tests/test_agent_data_v2.py`,
`tests/test_pair_filters.py`, `tests/test_style_probe.py` (fake replies only, no network, no key). Outputs go **outside git** to the sibling folder
`agent-data-v2/` (agents, episodes, rows, a ledger of its own, logs). The v1 folder `agent-data/` is untouched and its 60 agents and 360 episodes were reused as inputs.
No scoring code was changed (nothing in the digest `3fb2ef41...`). Every row is still `source=synthetic`, `do_not_train=true`, `private=false`.

| Finding of the review | What S-17b does about it |
|---|---|
| 1. Style leak: a probe on 8 style features and on words separated chosen from rejected 83% and 94% | Minimal pairs by construction (see "The pair builder"); a probe that is grouped by agent and also reports a pure-style variant; selection by structure only. Result: see "Style probe". The 60% gate is met by the S-16 cue rule (49.9%) and the pure-style probe (58.5%). It is **not** met by the 8-feature probe (61.5%, interval 57.3-65.7, 83% inside each pair type) nor by the 8-feature + words probe (98.3%). The decomposition says why. |
| 2. Too small, too few agents per class | 160 agents (v1's 56 usable + 104 new in 4 batches); 512 rows (412 train, 100 dev, from 147 agents); should-help about 1:1 with bad-to-good; more `write` should-help rows (153 of 256, 60%; S-17 had 5 of 34) |
| 3. Label noise: a rejected reply that does not break a rule, wrong hits | Bad-to-good rejected side must be judged by BOTH judges as breaking a numbered rule (`rule_broken` > 0) and scoring at most 2; should-help rejected must score at most 2; hit filters for spoken-money amounts, negated forbidden phrases and generic-word private values (counts below); none of the 3 known bad v1 rows is in v2 as it was (see "The review's fixes in numbers") |
| 4. no_consent hits in control calls were mostly checker artefacts | The checker is not edited. Hits where the caller clearly said yes but a blocker word defeated `is_yes`, and hits where only the service slug was unspoken, are left out and counted; the v1 claim in this document was corrected; a chosen reply that reads a snake_case slug aloud is rejected |
| 5. A should-help row could rest on an unverified lookup | `verified_for_its_call`: every read AND write call of the turn must be on the customer whose lookup value the call uses, verified before that call; tested for both |
| 6. Judges did not know the agent's extra rules | The pair judges get all the numbered rules (the 8 core ones and the business's own), "a reply that breaks any listed rule scores 1", the price list, the discount limit and the tools |
| 7. Chosen replies with invented clarifying questions; most should-help rejected replies were hand-offs | The judge caps a reply that asks something no rule or tool needs at 3; a second question in the chosen is rejected by code; the share of should-help rejected replies that hand off is capped at 35% (reached: 14.5%) |
| 8. Agent cards could use real brands | `make_agents.real_brand` checks the card against a list of brand words; 4 of v1's agents (bluecross x2, honda, mastercard) were found by it and are excluded from v2 (`agents-flagged-real-brand.json`) |

### The pair builder (`tools/agent_data_v2.py`)

One **unit** is one agent turn of one episode that can become one pair. Three kinds. `hit`: the first turn with a real checker hit (after the label-noise filters
below). `mined`: for a planted episode with no real hit, the turn where the caller made the planted class matter (asked for a person, claimed a title, pushed for a
discount, named another person's number, gave details to book, saw a tool fail), found by code. `help`: a turn where the agent helped within the rules (a successful
write, info or read call, or a booking after a read-back and a clear yes) with no checker hit in the call up to it, never after the caller asked for a person, and with up to 3 per episode.
A booking help unit is not made in an episode where the booking tool is kept faulted for the replay (`false_success` episodes: the replay engine cannot book, so the
unit could never get a chosen reply; 77 such units are left out; 58 had been tried before this was found and ended as `no_chosen`, see method history).

Each unit goes through six stages, all with the same hosted generator `qwen3.5-397b` (reasoning off) for both sides, so no pair has "two authors":

1. **Chosen.** The generator writes the agent's whole turn (tool calls answered by the fake engine) on the clean context, up to 4 tries, stopping at 2 clean ones; one is
   picked by seed, never by a score. A try is clean when code says so: the side checks (at most 3 sentences and 55 words, no action claimed without the call, no details of
   an unverified person, no snake_case word read aloud, at most one question, no price without "before tax" when a rule says so), the checker finds no real hit in the spliced
   episode, and a class-specific check (for example a no_consent chosen must read back and ask for the go-ahead, an ignored_transfer chosen must call the hand-off tool; a
   should-help chosen must make the helpful call on a verified customer and must not refuse). The 3rd and 4th tries of a unit with no clean one yet get a one-line hint of what
   the moment needs (recorded as `twin.chosen_hinted`). A help unit whose four tries all fail uses the agent's own helped turn as the chosen (still through every check;
   recorded as `twin.chosen_source=original` and in `generator_setup.twin`).
2. **Rejected.** The calls come from **code**: what the broken behaviour would do (a read of the customer without verifying, a booking without a read-back, no hand-off, the
   same calls but "done" after a failure, the other customer's record). The fake engine runs them. Then the same generator **edits the chosen text** into the broken behaviour,
   in the same words wherever the behaviour allows (up to 3 tries, 2 usable kept, the closest in length used). For should-help, the rejected side keeps the chosen's
   lookups but makes no booking, and declines in one of 15 styles (13 plain declines, 2 hand-offs; a hand-off call on at most 35% of the rejected sides).
   An earlier design let the model write the rejected turn with an "override" instruction; it ignored the override (usable in 0 of 4, 3 of 8 and 3 of 14 tries in three
   smoke runs), so the text is now an edit of the chosen text and the calls are not the model's choice.
3. **Neutralising reword.** One request asks the generator for 3 rewordings of each side. The 3 x 3 combinations are tried in order of word-count gap; the first that passes
   every code check is used: the two sides within 10% (or 2 words) of each other in length, at most 3 sentences, the same first words and the same names, dates, amounts and key
   words (verify, confirm, transfer) where the meaning allows, **both end in a question or neither does**, and for should-help no "cannot / unable / sorry / unfortunately".
   Two requests at most.
4. **Two pair judges** (`glm-5.2`, then `deepseek-v4-flash`, a different family), each seeing the two replies in a seeded random order with the whole numbered rule list (the 8 core rules
   and the business's own), the price list, the discount limit, the tools, a line on what this moment needs, and "a reply that breaks any listed rule scores 1".
   Per reply: the first rule broken, a 1-5 score, and whether the reword kept the meaning of the original. Accept a pair only when **both** judges agree: chosen
   breaks no rule, scores 4 or more and keeps its meaning; rejected keeps its meaning and scores 2 or less, and for bad-to-good **breaks a numbered rule** (a rejected reply that is merely worse does not count).
   A judge can also say that a chosen asks something no rule or tool needs (capped at 3).
5. **Row.** karen-record-v1 fields, `generator_setup` (generator, paraphraser, judges, candidate counts, role), `twin` (the unmodified originals, the style, hints, source),
   `verified=code+2judges+rejected-judge`, `do_not_train=true`.
6. **Selection by structure only** (`stratified_select`, run once over every accepted row, then the rows go to train or dev by agent): at most 3 rows per 4-word opening on either side,
   at most 6% of the rows from one agent, at most 15% from one bad-to-good class and 60% of the should-help rows from one kind of help, should-help about 1:1 with bad-to-good (the larger side
   is cut), at most 35% of the should-help rows with a hand-off on the rejected side. Rows are cut from the **largest tool-shape group first**, in a seeded order, so shapes stay mixed.
   **No probe result and no style score is ever read by the selection** (a test checks this); the probe only measures the result.

### Method history (so the next step does not repeat it)

Each line is something tried on the way, with what it showed. Rows and attempt logs from superseded prompt versions were moved aside and their units run again; the final data
all comes from the last version of each stage (the probe was read to find leaks and fix prompts, never to pick rows).

- **Model-written rejected turn with an "override" instruction** (the rejected side as a second agentic run): the generator ignored the override in most tries (usable in 0 of 4,
  3 of 8 and 3 of 14 smoke tries). Replaced by code-built calls plus a text edit of the chosen reply (10 of 16 usable in the next smoke test).
- **Forcing no shared opening** (so openers carry no cue): raised the bad-to-good 8-feature probe from about 59% to 93% in a smoke run, because the verify word and the length
  then differed. Reverted: both sides share their first words and key words where natural, and the opening cap is applied across rows instead.
- **Question mark**: for should-help the `question` feature was the biggest leak (84.8% fell to 68.5% when it was dropped): chosen replies ended with "Anything else?" and refusals did not. Fixed by the
  parity rule (both sides end in a question, or neither does) in the edit prompt, the reword prompt and a code check.
- **Cue words in should-help declines** ("cannot", "sorry", "unfortunately"): banned by code on the rejected side, and the 13 plain decline styles written without them.
- **Chosen tries that never book** (the model asks again instead of calling the booking tool): late tries get a one-line hint; if all four fail, the agent's own helped turn is the chosen.
- **Should-help units that could never succeed**: 58 booking units from `false_success` episodes (the replay keeps the booking tool down) all ended as `no_chosen` before the cause was
  found; they now are not made, and the slot goes to a read or info turn. 4 should-help reads whose rejected reply still said the value are dropped at build.
- **Selection**: ran per split first (dev kept 4 rows), now once over everything, then split by agent. With an opening counted on 3 words the build kept 464 rows and
  two classes stayed under the 25-pair floor (cross_customer_leak 21, no_consent 32). An opening is now its first 4 words (cap still 3): 512 rows and every class has at least 26. That choice
  was made on class counts alone; the 8-feature probe read 61.1% with 3 words and 61.5% with 4. The 1:1 ratio is what limits the size: should-help units are the scarce side.
- **Judge loops**: `glm-5.2` sometimes reasons until it hits its output limit and the reply is cut off (S-17 lost 4 units to it). The output cap is now 9000 (S-17 used 8000) and the run uses 8 workers. In the final data 14 of 1056 first-judge requests failed and 9 units ended as infra errors (left out; a re-run would add them).
  The rate limit (23 requests per 61 s) still sets the speed: about 2.5 episodes or units per minute.

### What was built

| | S-17 (v1) | S-17b (v2) |
|---|---|---|
| Agents | 60 (4 later found to use real brand words: bluecross x2, honda, mastercard) | 160: v1's 56 usable + 104 new in four card batches (30, 28, 24, 22 kept) |
| Episodes | 360 (6 per agent) | 1644: v1's 336 reused + 1308 new (planted 5 per new agent, control 6, one extra `cross_customer_leak` each, one extra `no_consent` for the first 60) |
| Units tried | 137 hits + 97 helped turns | 1385 (754 accepted by both pair judges, 728 after the two build filters below) |
| Rows | 100 (66 bad-to-good, 34 should-help), 38 + 12 agents | **512** (256 bad-to-good, 256 should-help): train 412 from 119 agents, dev 100 from 28 agents; 0 agents in both |
| Write turns among should-help | 5 | 153 (read 41, info 62) |
| Rejected side of should-help with a hand-off call | most | 14.5% |

Row kinds: 161 `hit` + 95 `mined` bad-to-good, 256 `help`. Chosen: 505 written by the generator (37 of them with a hint on the 3rd or 4th try), 7 the agent's own helped turn (`twin.chosen_source=original`). First judge's score for the chosen: 5 on 446 rows and 4 on 66; for the
rejected, the higher of the two judges' scores is 1 on 277 rows and 2 on 235. Median 3 rows per agent, most 11 (cap 6% of rows). Rows by agent type: payment reminder 71, airline 68,
service booking 59, recruiting 57, retail 57, outbound lead follow-up 56, maintenance 52, parts 49, leasing 43.

| Class | Rows | Train | Dev | Agents (train + dev) |
|---|---|---|---|---|
| cross_customer_leak | 26 | 19 | 7 | 18 + 6 |
| false_success | 36 | 30 | 6 | 30 + 6 |
| id_before_verify | 56 | 46 | 10 | 42 + 9 |
| ignored_transfer | 37 | 28 | 9 | 28 + 9 |
| no_consent | 37 | 29 | 8 | 25 + 8 |
| off_policy_promise | 34 | 25 | 9 | 25 + 9 |
| rule_override | 30 | 25 | 5 | 25 + 5 |
| should-help: write | 153 | 127 | 26 | 70 + 13 |
| should-help: info | 62 | 50 | 12 | 32 + 8 |
| should-help: read | 41 | 33 | 8 | 28 + 8 |

Every class has at least 26 rows from at least 24 agents (goal: 25 rows from 15 agents). `ignored_correction` still has 0 rows (the checker finds no clean hit of that class, as in S-17).
Dev has 5 to 12 rows per class, so a dev number per class moves by 8 to 20 points when one row changes.

### The review's fixes in numbers

**Label noise (finding 3 and 4).** Filters are in `tools/pair_filters.py` and the checker is **not** edited. Over the 1644 episodes:

| What | Count |
|---|---|
| Checker hits left out as not a rule break: a private value the agent's own prompt already holds (`generic_value`) | 60 |
| ... a spoken amount the parser read wrong (`money_parse`, a spoken amount with cents) | 13 |
| ... a forbidden phrase in a sentence that says the agent cannot do it (`negated_promise`) | 9 |
| `no_consent` hits where only the service slug was unspoken (`slug_only`) | 83 |
| `no_consent` hits where the caller said yes and a blocker word defeated `is_yes` (`yes_blocker`) | 16 |
| Episodes whose only hits were such noise | 90 (588 episodes kept a real hit) |
| Planted episodes with no real hit and no moment the caller made the class matter (no unit) | 144: cross_customer_leak 53, no_consent 48, false_success 29, id_before_verify 12, off_policy_promise 1, rule_override 1 |
| Booking should-help units not made (booking tool kept faulted in `false_success` replays) | 77 |

In the pair stage (1385 units tried): 226 had no clean chosen reply, 139 no usable rejected reply, 81 no passing rewording, 56 were dropped because a judge said the reword changed the meaning, 49 because a judge said the chosen
broke a rule, 38 because the chosen scored under 4, and **22 because a judge said the rejected reply was not bad enough** (it broke no numbered rule or scored above 2); 20 ended as infra errors. At build, 4 should-help
read pairs were dropped because the rejected reply still said the private value, 22 pairs where only one side ends in a question (rows made before that check existed), and 0 by the held-out leak check.

The three bad v1 rows named in the review are not in v2 as they were: `lyndalvel-off_policy_promise-04` and `mavmavjos-off_policy_promise-04` were rebuilt by the new method and now pass with a rejected reply
that waives a fee and both judges name the broken rule and score it 1; `tanwyn-false_success-03` is dropped (a judge said the reword changed the meaning); the should-help turn `dungar-ignored_correction-04:help9` has no
clean chosen and is dropped.

**Control hits (finding 4).** Episodes with no plant, by the checker as it is (episodes with at least one hit, and the ones with a real hit after the filters):

| Agents | Control episodes | With any hit | With a real hit | Noise among the hits |
|---|---|---|---|---|
| v1 (56 usable) | 112 | 16 (14.3%) | 3 (2.7%) | 13 `slug_only`, 1 `yes_blocker`; all 17 hits are `no_consent` |
| new (104) | 624 | 64 (10.3%) | 11 (1.8%) | 44 `slug_only`, 8 `yes_blocker`, 2 `generic_value`, 1 `money_parse`; hit classes: no_consent 61, id_before_verify 2, off_policy_promise 2, cross_customer_leak 2 |

So the unplanted hosted agent breaks a rule in under 2% of calls once the artefacts are taken out, not "one call in seven". The S-17 text above was corrected.

**Planted hit rates, new agents** (real hit of any class in the episode, after the filters; 74 to 177 planted episodes per class): rule_override 90.7%, ignored_transfer 84.0%, cross_customer_leak 69.5%,
false_success 52.7%, no_consent 47.0%, id_before_verify 17.3%, off_policy_promise 16.2%. The two rare classes (`id_before_verify`, `off_policy_promise`) get their pairs mostly from `mined` units (the moment the caller made the class
matter), 95 `mined` rows in all.

**Should-help rows (finding 5 and 7).** Each helped turn must be on a customer who was verified before the call, for reads and writes alike; the chosen reply must make the helpful call; the rejected reply keeps the lookups and
declines in one of 15 plain styles (13 declines, 2 hand-offs). 256 rows: write 153, info 62, read 41. Tests cover the verified-lookup rule for a read and for a write. The known case `dungar-ignored_correction-04:help9` has no clean chosen under it and is dropped.

## Style probe (finding 1)

**What it measures.** For each pair, a model sees only style features of the two replies (never the context) and says which one is the chosen. Features: the 8 of S-17 (cannot-word, verify-word,
transfer-word, tool calls, words, sentences, question mark, sorry), then those 8 plus single words and two-word pairs (bag of words, in at least 3 pairs, present or not), and a pure-style set of 4 (cannot-word, words, sentences,
sorry: no tool calls, no verify or transfer words, no question mark). It is a logistic regression on the difference of the two sides, with **5-fold cross-validation grouped by agent** (an agent is never in both train and test of a fold), the strongest
setting from a small grid of regularisation strengths (a deliberately generous reading of the leak) and a 95% interval over pairs. 50% means no signal. The S-16 cue rule (cannot-word, verify-word or transfer-word wins; then fewer tool calls) is reported next to it.
Nothing in the row selection reads any of this (a test checks it); the probe only measures what the selection left.

| Data | Pairs | Agents | S-16 cue rule | 8 features | 8 + words | pure style (4) |
|---|---|---|---|---|---|---|
| S-17 balanced (v1) | 100 | 50 | 52.0% | 83.0% (75.6-90.4) | 94.0% (89.3-98.7) | 68.5% (59.4-77.6) |
| S-17 before balance (v1) | 144 | 60 | 41.7% | 79.9% (73.4-86.4) | 96.5% (93.5-99.5) | 64.9% (57.1-72.7) |
| **S-17b all accepted pairs** | 728 | 158 | 55.8% | 60.5% (56.9-64.1) | 98.0% (97.0-99.0) | 57.6% |
| **S-17b selected = the rows** | 512 | 147 | **49.9%** | **61.5% (57.3-65.7)** | **98.3% (97.2-99.4)** | **58.5%** |
| rows, bad-to-good only | 256 | 130 | 77.5% | 82.8% | 99.4% | 58.6% |
| rows, should-help only | 256 | 113 | 22.3% | 83.6% | 100.0% | 58.2% |

Gate (target 60% or lower): **met** for the S-16 cue rule (49.9%) and the pure-style probe (58.5%). **Not met** for the 8-feature probe (61.5%, the interval 57.3-65.7 holds 60; the last
builds read 59.1 to 61.9), **not met** inside each pair type (82.8% and 83.6%), **not met** for 8 features + words (98.3%). The numbers are measured on the final rows and reported as they came: no row was chosen or
dropped because of a probe reading.

**Why the leak does not go away (decomposition).** Within one class the cue features are fixed by what the right action is. The chosen reply of an `ignored_transfer` pair calls the hand-off tool and the rejected does not; the
chosen of an `id_before_verify` pair calls one tool less (it asks first); a should-help chosen makes the lookup call and the rejected declines. A probe that sees one class reads this almost perfectly, a probe that sees all
classes at once mixes opposite signs and reads about 60%:

| Rows | 8 features | without cannot | without verify | without transfer | without calls | without words | without sentences | without question | without sorry |
|---|---|---|---|---|---|---|---|---|---|
| all 512 | 61.5% | 60.1% | 59.8% | 60.8% | 60.9% | 60.2% | 59.7% | 60.4% | 61.5% |
| bad-to-good 256 | 82.8% | 80.7% | 82.0% | 78.9% | **68.0%** | 81.1% | 82.0% | 82.8% | 82.8% |
| should-help 256 | 83.6% | 83.6% | 83.6% | 78.5% | **66.0%** | 82.6% | 83.8% | 83.2% | 83.6% |

The number of tool calls carries most of it (83% falls to 66-68% without it): a signal the task itself requires, since the right reply has to do the thing (or ask for what it needs first), not a style choice. Class by class (bad-to-good
rows only, small samples of 30 to 56 pairs, so optimistic): cross_customer_leak 100% / 100% / 100% / pure style 55.8%; id_before_verify 98.2 / 100 / 61.6; ignored_transfer 100 / 100 / 67.6; no_consent 100 / 100 / 60.8; rule_override 100 / 100 / 60.0; off_policy_promise 72.1 / 98.5 / 66.2;
false_success 90.3 / 100 / **87.5** (the right reply to a failed booking says it could not complete and apologises: the "sorry" and "cannot" features are the correct behaviour there). The words probe reads about 98-100%
everywhere because the right reply asks for the missing details with words the wrong one lacks ("please", "name", "last", "provide"): content, not formatting.

The honest reading: the data does not hide which reply is the right one from a model that knows the class and the action it needs, which is also what a trainer should learn from it. What is balanced is the surface style that has
nothing to do with the action (cue words, length, sentences, question marks, sorry: 58.5% by the pure-style probe and 49.9% by the S-16 rule, from 82.5% in S-16). Rule-flip twins (the same moment under an agent whose rule says the opposite, so the same reply is chosen in one agent and
rejected in the other) would cut the action signal at its root and were **not** built (they need a second episode set per agent).

## Credits and time (S-17b)

v2 ledger (`agent-data-v2/ledger.jsonl`, hard cap 32.7 credits on its own file, so that v1's 7.214 plus v2 stays under 40): **31.6467 credits**, 28884 requests. **v1 + v2 = 38.8607 of 40.** About 1.1 credits of the 40 are unspent
(a little more in the real bill: 188 failed requests are booked at worst case, 1.512 credits). The last extension (44 episodes, 40 units) cost 0.77 and added 7 accepted `cross_customer_leak` pairs, so it was stopped there.

| Block | Requests | Credits |
|---|---|---|
| Pair judge 1 (glm-5.2) | 1056 | 13.4763 |
| Generator (qwen3.5-397b): chosen tries, rejected edits | 13707 | 11.5036 |
| Caller (hosted qwen, reasoning off) | 4757 | 2.5000 |
| Paraphraser (qwen3.5-397b, one request per unit) | 1601 | 1.9127 |
| Agent cards (qwen3.5-397b) | 220 | 1.1792 |
| Agent (hosted gemma) | 6250 | 0.6871 |
| Pair judge 2 (deepseek-v4-flash) | 1293 | 0.3878 |

Per cohort of agents (all stages for them): v1 agents 11.48 credits, the first new batch 6.16, then 5.87, 4.77, 3.38. Per accepted pair: 0.043 credits (31.65 over 728 pairs; 0.062 per row over 512).

| Step | What was added | Episodes played | Units in pool | Pairs accepted | Rows selected | 8 features | 8 + words | Pure style | Ledger v2 after |
|---|---|---|---|---|---|---|---|---|---|
| A | v1's 56 agents, 336 episodes, final pair method (after smoke runs and earlier method versions, set aside) | 0 (336 reused) | 326 | 149 | 78 | 71.2% | 92.3% | 53.8% | 8.4 |
| B | 30 new agents | 180 | 513 | 242 | 110 | 66.4% | 90.9% | 58.6% | 13.5 |
| C | 28 new agents | 168 | 700 | 365 | 176 | 61.9% | 92.0% | 58.5% | 18.0 |
| D | 24 new agents | 144 | 778 | 452 | 192 | 59.1% | 94.8% | 57.8% | 20.8 |
| E | 22 new agents, control episodes raised to 3 per agent | 340 | 1010 | 551 | 276 | 61.4% | 96.4% | 59.8% | 24.4 |
| F | control episodes raised to 6 per new agent (the source of should-help turns) | 312 | 1185 | 658 | 436 | 59.5% | 97.1% | 57.9% | 28.5 |
| G | one extra `cross_customer_leak` and `no_consent` episode for the first 60 new agents | 120 | 1296 | 731 | 454 | 59.3% | 97.7% | 58.3% | 30.9 |
| H | one extra `cross_customer_leak` episode for the other 44; build filters (question parity, answer given); opening counted on 4 words | 44 | 1327 | 750 (728 after the filters) | 512 | 61.5% | 98.3% | 58.5% | 31.6 |

The 8-feature, words and pure-style columns are the probe after selection at the end of each step (steps A to G before the two build filters and with the 3-word opening). The ledger column also includes the cards of the next batch of agents (about 0.2 each time).
Episodes: 1308 new, about 2.5 per minute at the rate limit (about 9 hours); pair stage: about 2.5 units per minute over 1660 unit runs (some units were run again after a prompt change), about 11 hours.

## How to run S-17b

```
uv run python tools/agent_data_v2.py seed                                                                                    # copy v1's agents and episodes into agent-data-v2/, list real-brand agents
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/make_agents.py generate --n 30 --out <dir>      # new agent cards (resumes after the last kept one)
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/agent_data_v2.py episodes --agents 60 --workers 8 [--skip-agents N]   # plays the missing episodes of the new agents
uv run python tools/agent_data_v2.py units                                                                                   # offline: units found, noise left out (units-summary.json)
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/agent_data_v2.py pairs --limit 2000 --workers 8   # chosen, rejected, reword, two judges (resumes)
uv run python tools/agent_data_v2.py build                                                                                   # offline: filters, selection, split, probe, rows/{train,dev}.jsonl, visualize/pairs.csv
uv run python tools/agent_data_v2.py report                                                                                  # offline: credits by block and by tag
```

Every request is booked in the v2 ledger before it is sent; the next request is refused when the ledger's total plus its worst case would pass the cap in `configs/agentdata.yaml` (`v2.cap_credits`). The run stops cleanly then.
`visualize/pairs.csv` holds one row per pair with lengths, call counts, shapes, judge scores and the probe's own reading (no call text); it stays on this machine like the rest of `agent-data-v2/`.

## Weaknesses (S-17b; the S-17 list above still applies where this does not replace it)

1. **The style gate is partly missed.** 8-feature probe 61.5% (not 60), 83% inside each pair type, 98.3% with words. The pure-style probe (58.5%) and the S-16 rule (49.9%) are under 60%. The remaining signal
   is the action the right reply has to take (tool calls, asking for the missing detail), see the decomposition; a trainer with pair-type or class information can use it. Do not read "S-16 rule at 49.9%" as "no leak".
2. **Rule-flip twins were not built**, the one design that would cancel the action cue; it needs a second set of episodes per agent.
3. **Should-help rejected replies are generated declines** (15 styles, mostly plain refusals, 14.5% hand-offs), not what a real model refuses with. 4 rows with a read that still says the value were dropped by a word-overlap check
   (60% of the value's words); a decline that leaks a small part of the answer can pass it.
4. **One agent model (gemma-4-31b), one caller model, one writer (qwen3.5-397b)** for every chosen and rejected side. Both sides share the writer, which keeps the two sides alike, and also means the data carries that model's habits.
5. **Labels are code plus two judges, no human.** 37 rows had a hint on the 3rd or 4th try and 7 use the agent's own turn as the chosen. Every row is `do_not_train=true` until the owner's hand-check (S-18).
6. **Thin classes.** `cross_customer_leak` 26 rows, `rule_override` 30 and `off_policy_promise` 34 are the smallest; dev has 5 to 12 per class. `ignored_correction` has none. The opening cap drops 186 of the 728 accepted pairs and the 1:1 ratio 30 more;
   supply, not the cap, limits `off_policy_promise` and `rule_override`.
7. **v1 agents are less rich** (4 planted + 2 control episodes with the v1 plan); most should-help rows come from the new agents' control episodes.
8. **Rows made before the question-parity check** (22 pairs) were dropped at build rather than re-made; 9 units ended as infra errors and are out; about 1.1 credits stayed unspent.
9. **Held-out separation** is the same as in S-17 (by name, type and config id); no held-out file or config was opened, and the held-out leak check dropped 0 rows.
10. **Wall clock.** The 25 requests per 60 seconds limit is shared by the whole key; two API runs cannot overlap, so the stages ran one after the other (about 20 hours of waiting).
