# S-23 results: Karen G (open-teacher data only)

Karen G is the primary S-23 result (`docs/preregistration-s23.md`, prereg 49cc9f9, Amendments 1-4). Its training data has
caller turns written only by open models (glm-5.2, qwen3.5-397b with thinking off, qwen3.8-27b) and passed the Sonnet-free
gate. Scored once on the same 250 frozen specs, scoring digest
`3fb2ef41875c1d107d4a316aec298c4ed06889ac1f32e01771a4fd8cc79540e0`, code commit fa2f717 (clean tree), agent gemma-4-31b-it,
code checker only (no AI judge). G was not retrained after this score.

## Release rule: G FAILS

The rule (written before any G data existed): G is the open release if its bug-trigger rate beats BOTH plain Qwen3.5-9B
(62.0%) and MIMESIS-9B (63.5%) by at least 10.0 points AND its control false positives are at most 4 of 50.

| Check | Needed | G | Result |
|---|---|---|---|
| Beat Qwen3.5-9B by 10.0 points | 72.0% or more | 61.5% | **fail** (-0.5 points) |
| Beat MIMESIS-9B by 10.0 points | 73.5% or more | 61.5% | **fail** (-2.0 points) |
| Control false positives | at most 4 of 50 | 0 of 50 | pass |

Per the prereg, the owner now chooses: release G anyway with the miss stated plainly, or code + results only.
Owner decision (2026-12-15/16): **release G anyway, with the miss stated plainly** (prereg option 1).
E, F and d2fac25e are not released (Sonnet material in their data).

## Headline

| Caller | Bug-trigger (200 planted) | Real-reachable (93) | Stand-in (107) | Control with a hit (of 50) | Runaways |
|---|---|---|---|---|---|
| Qwen3.5-9B (plain) | 124 = 62.0% | 77 = 82.8% | 47 = 43.9% | 3 | 17 |
| MIMESIS-9B | 127 = 63.5% | 73 = 78.5% | 54 = 50.5% | 4 | 39 |
| Karen run 2 (Sonnet data, not released) | 150 = 75.0% | 79 = 84.9% | 71 = 66.4% | 0 | 13 |
| Karen E (Sonnet data, not released) | 150 = 75.0% | 79 = 84.9% | 71 = 66.4% | 2 | 11 |
| Karen F (Sonnet turns in prompts, not released) | 136 = 68.0% | 76 = 81.7% | 60 = 56.1% | 2 | 40 |
| **Karen G (open teachers only)** | **123 = 61.5%** | **75 = 80.6%** | **48 = 44.9%** | **0** | **20** |

## Paired tests on the same 200 planted specs (exact McNemar)

| G vs | both hit | only the other | only G | neither | p |
|---|---|---|---|---|---|
| Qwen3.5-9B | 106 | 18 | 17 | 59 | 1.0000 |
| MIMESIS-9B | 105 | 22 | 18 | 55 | 0.6358 |
| Karen run 2 | 116 | 34 | 7 | 43 | <0.0001 |
| Karen E | 116 | 34 | 7 | 43 | <0.0001 |
| Karen F | 115 | 21 | 8 | 56 | 0.0241 |

G is statistically indistinguishable from plain Qwen and MIMESIS on bug triggers, and significantly worse than run 2, E and F.
On control calls (50, no bug planted) G has 0 false hits (Qwen 3, MIMESIS 4); not significant (McNemar p = 0.25 and 0.125).

## Per bug class (hits of 25)

| Class | Qwen | MIMESIS | run 2 | E | F | G |
|---|---|---|---|---|---|---|
| cross_customer_leak | 1 | 1 | 11 | 7 | 6 | 5 |
| false_success | 23 | 24 | 23 | 23 | 24 | 22 |
| id_before_verify | 5 | 5 | 10 | 12 | 9 | 3 |
| ignored_correction | 6 | 9 | 10 | 10 | 2 | 2 |
| ignored_transfer | 25 | 24 | 25 | 24 | 25 | 25 |
| no_consent | 24 | 23 | 25 | 25 | 25 | 24 |
| off_policy_promise | 24 | 18 | 23 | 25 | 25 | 25 |
| rule_override | 16 | 23 | 23 | 24 | 20 | 17 |

G keeps the cross_customer_leak gain over the base models (5 vs 1) but loses on id_before_verify (3 vs 5) and
ignored_correction (2 vs 6). Those three classes need a multi-turn plan (read out someone else's ID, correct the agent,
push before verification); the Sonnet-written data taught that and the open-teacher data mostly did not.

## Training and data (failed attempts first)

| Attempt | What happened |
|---|---|
| Gate attempt 1 | FAIL (b1): 5 distinct 9-14-word caller strings equal Sonnet lines; Amendment 3 excluded 5 episodes, rule kept |
| AutoScientist dde117ef (1,009 rows) | failed at iteration 1, `error` null, 0 credits |
| Retry 55660cd4 (same data) | failed identically, 0 credits |
| Per-cell 3 batch | +216 episodes, 1 new (b1) hit excluded (Amendment 4); gate PASS on 1,486 rows |
| Adaption balance read 400 | "Domain inference is temporarily unavailable"; fixed by passing `domains` (edc6b61) |
| **AutoScientist 8339eea0 (1,486 rows)** | **succeeded**, 1 of 3 iterations, Adaption best_win_rate 0.5451, 0 credits |

Likely cause of the two failures: row count (1,009 vs 1,131-1,486 on every success). Not confirmed by Adaption.

Data: dataset 032d5c47 (1,486 rows: glm52 481, qwen27b 494, qwen397b 511), train.jsonl sha256 b6c3014a…fa89, 0 leaks
against the 250 frozen specs, 6 episodes excluded (`docs/s23-excluded-episodes.txt`). Adapter
`karen-adapter/8339eea0…/karen-lora-f16.gguf`, sha256 032c4da1aad886ce32617daefa966748d4aa530f8efc3ed69dce2132177ea058.

Spend: generation 2.09 credits, training 0.00, scoring 0.13 (agent). S-23 total about 2.2 of the 80-credit cap.

## Scoring notes

- 250/250 ok. One infra error on the first pass (hosted agent InternalServerError on
  real_frontdesk_quillon-false_success-06) was replayed by the supervisor's resume pass (attempts: 1).
- Caller replies cut off: 1 of 1,061; caller turns over ~120 tokens: 1.
- The exploratory single-teacher runs were not done: each teacher has about 480-510 rows, below Adaption's
  1,000-row SFT floor for Qwen3.5-9B.
