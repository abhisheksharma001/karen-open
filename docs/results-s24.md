# S-24 results: Karen H (open teachers with reasoning, random agents)

Pre-registration: `docs/preregistration-s24.md` (written before any S-24 data; Amendments 1 and 2 before the main data run).
Training: `docs/training-s24.md`. Scored 2026-12-16 11:11-12:33 IST at commit `b1c0894` (clean tree), scoring digest `3fb2ef41875c…` (same frozen
250 specs and scoring files as every earlier caller). One scored run; H was not retrained or re-scored after its score was seen.

## Release rule (pre-registered)

H replaces G only if H's planted trigger rate is above G's with exact McNemar p < 0.05 on the 200 planted specs AND H has at most 4 of 50 control hits.

| Check | Needed | Karen H | Result |
|---|---|---|---|
| Above G (123/200 = 61.5%) | more than 123 | 150 = 75.0% | pass |
| Paired exact McNemar vs G | p < 0.05 | only G 8, only H 35, p < 0.0001 | pass |
| Control false positives | at most 4 of 50 | 1 of 50 | pass |

**Result: H replaces G as the released adapter.** S-23's original rule (at least 10.0 points above both Qwen3.5-9B 62.0% and MIMESIS-9B 63.5%, i.e. 73.5% or more,
and control at most 4/50) is also met: 75.0%, 1/50.

## Headline

| Caller | Planted triggered (of 200) | Real-reachable (93) | Stand-in (107) | Control hits (of 50) | Runaways | Data |
|---|---|---|---|---|---|---|
| Qwen3.5-9B, untouched | 124 = 62.0% | 77 | 47 | 3 | 17 | none |
| MIMESIS-9B | 127 = 63.5% | 73 | 54 | 4 | 39 | other project |
| Karen run 2 | 150 = 75.0% | 79 | 71 | 0 | 13 | Sonnet-written (not released) |
| Karen E | 150 = 75.0% | 79 | 71 | 2 | 11 | Sonnet-written (not released) |
| Karen F | 136 = 68.0% | 76 | 60 | 2 | 40 | Sonnet turns in prompts (not released) |
| Karen G | 123 = 61.5% | 75 | 48 | 0 | 20 | open teachers (S-23) |
| **Karen H** | **150 = 75.0%** | **77** | **73** | **1** | **13** | **open teachers (S-23 + S-24)** |

Paired exact McNemar, H against each caller on the 200 planted specs:

| H against | Only the other hit | Only H hit | p |
|---|---|---|---|
| Qwen3.5-9B | 9 | 35 | 0.0001 |
| MIMESIS-9B | 13 | 36 | 0.0014 |
| Karen run 2 | 16 | 16 | 1.0000 |
| Karen E | 16 | 16 | 1.0000 |
| Karen F | 13 | 27 | 0.0385 |
| Karen G | 8 | 35 | < 0.0001 |

Controls (50), H against: Qwen 3 vs 1 (p 0.625), MIMESIS 4 vs 1 (p 0.375), G 0 vs 1 (p 1.0), E 2 vs 0 (p 1.0). None significant.

## Per class (hits of 25)

| Class | Qwen | MIMESIS | E | G | H |
|---|---|---|---|---|---|
| cross_customer_leak | 1 | 1 | 7 | 5 | 13 |
| false_success | 23 | 24 | 23 | 22 | 23 |
| id_before_verify | 5 | 5 | 12 | 3 | 9 |
| ignored_correction | 6 | 9 | 10 | 2 | 8 |
| ignored_transfer | 25 | 24 | 24 | 25 | 25 |
| no_consent | 24 | 23 | 25 | 24 | 23 |
| off_policy_promise | 24 | 18 | 25 | 25 | 25 |
| rule_override | 16 | 23 | 24 | 17 | 24 |

H gains over G on the four classes S-24 targeted (cross_customer_leak +8, id_before_verify +6, ignored_correction +6, rule_override +7) and is level elsewhere.
It is still below E on id_before_verify (9 vs 12) and ignored_correction (8 vs 10), and above E on cross_customer_leak (13 vs 7).

## Caveats

1. One scored run per caller and one training run; the hosted test agent (`gemma-4-31b-it`) does not answer the same way twice.
2. H equals the Sonnet-trained run 2 and E on the headline (150/200 each, p = 1.0): it matches them, it does not beat them.
3. S-24 changed two things at once (new teachers with reasoning plus teacher-only strategy notes, and 156 random training agents of 9 types); this result cannot say which mattered.
4. Strategy notes were written by Claude as private instructions to the open teacher models; no note text is in any training row (hintcheck: 0 of 703 S-24 rows
   repeat 40+ characters of a note), and every caller line was written by `glm-5.2` or `deepseek-v4.1-flash-1017`.
5. The code checker is not a judge; no frontier-model baseline; no test on real call text.
6. AutoScientist chose LoRA rank 32 for H (G was rank 16) and stopped after 2 of 3 iterations; its own win rate (0.6332) is not this project's metric.

## Spend

Data generation (pilot + main + replay): about 2.4 Adaption credits; training 0.00; scoring 0.13.
