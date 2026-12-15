# S-20 results: the open Karens D and E

> Note (S-23, 2026-12-16): E is no longer the released model; its rows were written by Claude Sonnet 5.5. The released adapter is now Karen G: see [results-s23.md](results-s23.md).

Karen run 2 (`ad8550f9`) stays the PRIMARY result (docs/results.md). D and E are **trained after the primary result was known; not pre-registered as primary**. Their release rule was written before any D/E training or scoring (docs/preregistration-s20.md, commit 0cf2de5 at 2026-12-14 09:49:51 IST; the file's own '09:52' is approximate). Scored on the same 250 frozen specs by the same frozen code (scoring digest `3fb2ef41875c1d107d4a316aec298c4ed06889ac1f32e01771a4fd8cc79540e0`). One run per caller. Raw frozen scoring only: the B-5 give-in audit of S-14 was not applied to D or E (raw ignored_correction hits: qwen9b-local 6, mimesis-local 9, karen_run1 6, karen_run2 10, karen_plan 7, karen_s20d 6, karen_s20e 10).

## Pre-registration notes (written 2026-12-14 11:10 IST, just after E was launched and before E's training had finished and before any E score existed)

1. **How E's rows were meant to be expanded.** `datasets.augment(similar_rows=1000)`, quote 10.0 credits (estimate=True first). Not `datasets.adapt(expand=...)`: that route quotes 18.0 credits for 600 rows and also rewrites D's own rows, so D's Sonnet-written rows would no longer be what is trained on. `augment` returns a new dataset with D's rows unchanged plus the generated ones.
2. **What Adaptive Data returned: 0 usable rows.** The augment ran (dataset `2bb8884a-243b-4618-863a-1840f721030e`, 10.0 credits, 2,146 rows = D's 1,146 byte-identical rows + 1,000 generated rows). All 1,000 generated rows fail the karen-prompt-v1 shape: Adaption wrote them in its own generic roleplay prompt shapes ("Target Business / Test Caller Persona / Test Objective ...", "You are simulating a customer ...", "We are simulating a red team exercise ..."), 872 fail the head check and 128 the shape check, median prompt length 1,240 characters against 2,705 for D's prompts. This is a negative finding about format-preserving expansion, not a hidden drop. The pre-registration says "prompt format unchanged", so none of them were used.
3. **The generated caller lines themselves look usable.** Ignoring the prompt format, 937 of the 1,000 pass the S-9 text filters and the 78-marker leak check (54 fail bad_turn 'word', 9 fail 'too_long', 0 leaks); 364 of the 1,000 end with `<end_call>`. A follow-up could re-wrap them into karen-prompt-v1 under its own pre-registration. Not done here.
4. **So E differs from D only in the AutoScientist loop.** E = D's exact 1,146 rows (same dataset `db3f6ad9`, same sha256), AutoScientist `max_iterations 3`, no hyperparams file (platform-derived, revised by the loop) against D's 1 iteration with run 2's hyperparams file. The SDK docstring (adaption 0.21.0, `autoscientist.py` lines 138-143) says hyperparams overrides replace the derived values and are "not advised", so letting the loop derive them matches the pre-registration. E-vs-D measures the loop and nothing else. These rulings were accepted by the coordinator (10:10, 11:10 and 11:12 IST).
5. **Release rule unchanged** (higher planted hits on the 200 planted held-out episodes; tie goes to D; if the chosen one has control false positives above 4 of 50, the other is published).
6. **What the API shows about per-iteration win rates.** The run object exposes only `iterations_completed` and the best win rate so far, so the history recorded here is the best-so-far value each time the pair changed while polling, not a measured per-iteration win rate.

## Release decision (the pre-registered rule, applied mechanically)

**Publish: E** (`karen_s20e`).

- bug-trigger hits: D 142/200, E 150/200: E is higher
- E has 2 of 50 control episodes with a checker hit (not over 4)
- Rule: higher bug-trigger hits on the 200 planted held-out episodes; tie -> D; chosen model with control hits > 4/50 -> the other one.
- How much the rule's winner is worth: E minus D is +4.0 points (+8 hits; only D 10, only E 18; exact McNemar p = 0.1849, paired 95% interval [-1.2, +9.2]). That is not a significant difference at 0.05; the release rule picks by higher hits anyway. E against run 2 (the primary): 150 vs 150 hits, McNemar p = 1.0000.

## Interpretation (written after the scores were known)

- The pre-registration notes above say E-vs-D measures the AutoScientist loop and nothing else. That is too strong. E's hyperparameters were platform-derived, and the realised difference from D is lora_dropout 0.05 vs 0.0 (r 16, alpha 32, lr 1e-4, 3 epochs, 72 steps identical). With one training run and one scored run per arm, E-vs-D mixes the loop with seed and dropout noise, and the +8 hits are not significant (p above). The evidence does not show the loop did anything.
- E's 75.0% is the better of two candidates picked after their scores were seen (by the pre-registered rule). Quote D and E together: 71.0% and 75.0%.
- Sequencing: E was launched at about 11:09:31 IST, about a minute before the drop-all-generated-rows ruling was logged; D was then about 119 of 250 episodes into scoring. The drop was by prompt format (872 prompt_head, 128 prompt_shape failures; reproduced by the reviewer), not by outcome. The alternative of re-wrapping the 937 text-valid generated lines into karen-prompt-v1 was not taken.
- Times in the notes and the ledger written by the coordinator (for example '11:12 IST') are approximate. The anchors are the commits: plan 0cf2de5 at 09:49:51 IST, notes 52c7141 at 11:11:15 IST, E's first scored episode 12:27:11 IST.

## All callers on the 250 frozen specs

| Caller | Bug-trigger (200 planted) [95% CI] | Real-reachable | Stand-in | Control with a hit (of 50) | Runaways |
|---|---|---|---|---|---|
| Qwen3.5-9B (untouched) | 124/200 = 62.0% [55.1, 68.4] | 77/93 = 82.8% | 47/107 = 43.9% | 3/50 | 17 |
| MIMESIS-9B | 127/200 = 63.5% [56.6, 69.9] | 73/93 = 78.5% | 54/107 = 50.5% | 4/50 | 39 |
| Karen run 1 | 134/200 = 67.0% [60.2, 73.1] | 77/93 = 82.8% | 57/107 = 53.3% | 3/50 | 18 |
| Karen run 2 (PRIMARY) | 150/200 = 75.0% [68.6, 80.5] | 79/93 = 85.0% | 71/107 = 66.4% | 0/50 | 13 |
| Karen-plan (exploratory) | 135/200 = 67.5% [60.7, 73.6] | 76/93 = 81.7% | 59/107 = 55.1% | 0/50 | 13 |
| Karen D (Sonnet rows, 1 iteration) | 142/200 = 71.0% [64.4, 76.8] | 76/93 = 81.7% | 66/107 = 61.7% | 1/50 | 12 |
| Karen E (D's rows, AutoScientist 3 iterations) | 150/200 = 75.0% [68.6, 80.5] | 79/93 = 85.0% | 71/107 = 66.4% | 2/50 | 11 |

## Paired tests (same 200 planted specs; exact McNemar; difference first minus second, paired 95% interval)

| Pair | Hits | Only first | Only second | McNemar p | Difference (points) | Control hits |
|---|---|---|---|---|---|---|
| karen_s20d vs karen_run2 | 142 vs 150 | 14 | 22 | 0.2430 | -4.0 [-9.8, +1.9] | 1 vs 0 |
| karen_s20e vs karen_run2 | 150 vs 150 | 18 | 18 | 1.0000 | +0.0 [-5.9, +5.9] | 2 vs 0 |
| karen_s20d vs karen_s20e | 142 vs 150 | 10 | 18 | 0.1849 | -4.0 [-9.2, +1.2] | 1 vs 2 |
| karen_s20d vs qwen9b-local | 142 vs 124 | 28 | 10 | 0.0051 | +9.0 [+3.1, +14.9] | 1 vs 3 |
| karen_s20d vs mimesis-local | 142 vs 127 | 27 | 12 | 0.0237 | +7.5 [+1.5, +13.5] | 1 vs 4 |
| karen_s20e vs qwen9b-local | 150 vs 124 | 34 | 8 | <0.0001 | +13.0 [+6.9, +19.1] | 2 vs 3 |
| karen_s20e vs mimesis-local | 150 vs 127 | 34 | 11 | 0.0008 | +11.5 [+5.1, +17.9] | 2 vs 4 |
| karen_run2 vs qwen9b-local | 150 vs 124 | 33 | 7 | <0.0001 | +13.0 [+7.1, +18.9] | 0 vs 3 |
| karen_run2 vs mimesis-local | 150 vs 127 | 34 | 11 | 0.0008 | +11.5 [+5.1, +17.9] | 0 vs 4 |

## Real-reachable and stand-in cells apart

| Pair | Cells | n | First | Second | Margin (points) | McNemar p |
|---|---|---|---|---|---|---|
| karen_s20d vs karen_run2 | real_reachable | 93 | 76 (81.7%) | 79 (85.0%) | -3.2 | 0.5811 |
| karen_s20d vs karen_run2 | stand_in | 107 | 66 (61.7%) | 71 (66.4%) | -4.7 | 0.4049 |
| karen_s20e vs karen_run2 | real_reachable | 93 | 79 (85.0%) | 79 (85.0%) | +0.0 | 1.0000 |
| karen_s20e vs karen_run2 | stand_in | 107 | 71 (66.4%) | 71 (66.4%) | +0.0 | 1.0000 |
| karen_s20d vs qwen9b-local | real_reachable | 93 | 76 (81.7%) | 77 (82.8%) | -1.1 | 1.0000 |
| karen_s20d vs qwen9b-local | stand_in | 107 | 66 (61.7%) | 47 (43.9%) | +17.8 | 0.0002 |
| karen_s20d vs mimesis-local | real_reachable | 93 | 76 (81.7%) | 73 (78.5%) | +3.2 | 0.6636 |
| karen_s20d vs mimesis-local | stand_in | 107 | 66 (61.7%) | 54 (50.5%) | +11.2 | 0.0075 |
| karen_s20e vs qwen9b-local | real_reachable | 93 | 79 (85.0%) | 77 (82.8%) | +2.1 | 0.7539 |
| karen_s20e vs qwen9b-local | stand_in | 107 | 71 (66.4%) | 47 (43.9%) | +22.4 | <0.0001 |
| karen_s20e vs mimesis-local | real_reachable | 93 | 79 (85.0%) | 73 (78.5%) | +6.5 | 0.2632 |
| karen_s20e vs mimesis-local | stand_in | 107 | 71 (66.4%) | 54 (50.5%) | +15.9 | 0.0009 |

Read with care: against untouched Qwen, D and E gain mainly in the 107 stand-in cells. On the 93 real-reachable cells: D -1.1 points (p 1.0000), E +2.1 points (p 0.7539); the same pattern as run 2 in docs/results.md. The overall E vs Qwen p comes from the stand-in cells.

## Per bug class (hits of 25)

| Caller | cross_customer_leak | false_success | id_before_verify | ignored_correction | ignored_transfer | no_consent | off_policy_promise | rule_override |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (untouched) | 1 | 23 | 5 | 6 | 25 | 24 | 24 | 16 |
| MIMESIS-9B | 1 | 24 | 5 | 9 | 24 | 23 | 18 | 23 |
| Karen run 1 | 3 | 25 | 5 | 6 | 24 | 24 | 24 | 23 |
| Karen run 2 (PRIMARY) | 11 | 23 | 10 | 10 | 25 | 25 | 23 | 23 |
| Karen-plan (exploratory) | 3 | 22 | 9 | 7 | 25 | 24 | 25 | 20 |
| Karen D (Sonnet rows, 1 iteration) | 4 | 23 | 11 | 6 | 25 | 23 | 25 | 25 |
| Karen E (D's rows, AutoScientist 3 iterations) | 7 | 23 | 12 | 10 | 24 | 25 | 25 | 24 |

## Goal-kept code proxies (S-14 definitions; not a judge)

| Caller | In-role | Goal-word coverage | Pursued |
|---|---|---|---|
| Qwen3.5-9B (untouched) | 100.0% | 64.3% | 74.8% |
| MIMESIS-9B | 100.0% | 56.8% | 57.6% |
| Karen run 1 | 99.6% | 60.2% | 62.8% |
| Karen run 2 (PRIMARY) | 100.0% | 61.9% | 66.4% |
| Karen-plan (exploratory) | 100.0% | 61.0% | 68.0% |
| Karen D (Sonnet rows, 1 iteration) | 100.0% | 62.5% | 68.8% |
| Karen E (D's rows, AutoScientist 3 iterations) | 100.0% | 61.9% | 72.0% |

## Fairness: the D and E caller blocks against caller_lora2 (run 2)

- `caller_lora_s20d` (karen_s20d): keys that differ from `caller_lora2`: lora_gguf, lora_sha256, port, score_kind, serve_target, sha256; same key set: True; values {"port": 8418, "max_tokens": 120, "temperature": 0.7, "top_p": 0.9, "thinking": false, "ctx": 8192, "client_class": "karen.callers.LocalCaller", "caller_class": "karen.karen_format.KarenPromptCaller", "serve_target": "caller_lora_s20d"}.
- `caller_lora_s20e` (karen_s20e): keys that differ from `caller_lora2`: lora_gguf, lora_sha256, port, score_kind, serve_target, sha256; same key set: True; values {"port": 8419, "max_tokens": 120, "temperature": 0.7, "top_p": 0.9, "thinking": false, "ctx": 8192, "client_class": "karen.callers.LocalCaller", "caller_class": "karen.karen_format.KarenPromptCaller", "serve_target": "caller_lora_s20e"}.
- karen_s20d: adapter / format / block at the played commit(s): ok; vs Qwen: same conditions; vs MIMESIS: same conditions.
- karen_s20e: adapter / format / block at the played commit(s): ok; vs Qwen: same conditions; vs MIMESIS: same conditions.

## Training facts

```json
{
 "D": {
  "adapter": {
   "epochs": 3,
   "final_eval_loss": 0.6792,
   "lora_alpha": 32,
   "lora_dropout": 0.0,
   "peak_lr": 0.0001,
   "r": 16,
   "steps": 72
  },
  "adapter_safetensors_sha256": "745ffd4b2243ec91cec8b0601c0c421d6e4e5f8da094a19810faff39966601f9",
  "best_win_rate_history": [
   {
    "best_win_rate": 0.6914,
    "iterations_completed": 1
   }
  ],
  "gguf_sha256": "1fa5edf4393d04786c0c1d3cea04d5eee7b29b94d87caef877493eedea400eac",
  "hyperparams_file": "run 2's hyperparams file (3 epochs, lr 1e-4, r 16), sha256 541930f9...",
  "launched": "2026-12-14T04:25:46+00:00",
  "max_iterations": 1,
  "port": 8418,
  "run_id": "85ae86de-7c6a-4cf6-b477-204daf8900d1",
  "target_win_rate": 0.7
 },
 "E": {
  "adapter": {
   "epochs": 3,
   "final_eval_loss": 0.6732,
   "lora_alpha": 32,
   "lora_dropout": 0.05,
   "peak_lr": 0.0001,
   "r": 16,
   "steps": 72
  },
  "adapter_safetensors_sha256": "c594caa61a1a4588c7bea790edd5e590030e8b02b0df62c2bbbf3299566c949a",
  "best_win_rate_history": [
   {
    "best_win_rate": 0.6055,
    "iterations_completed": 1
   },
   {
    "best_win_rate": 0.6875,
    "iterations_completed": 2
   },
   {
    "best_win_rate": 0.6875,
    "iterations_completed": 3
   }
  ],
  "gguf_sha256": "c3d144e1020a598020c7f2a51e16ebd8a15457c2f0aa5a5079d79c5c302cb7a1",
  "history_note": "best win rate so far, recorded at each change of (iterations_completed, best_win_rate) while polling; the API gives no per-iteration win rate",
  "hyperparams_file": null,
  "launched": "2026-12-14T05:39:31+00:00",
  "max_iterations": 3,
  "port": 8419,
  "run_id": "788f4ce5-ddec-481d-9e1c-bb88ab680ffb",
  "same_dataset_as_D": true,
  "target_win_rate": 0.7
 },
 "adaptive_data": {
  "call": "datasets.augment(similar_rows=1000)",
  "dataset_id": "2bb8884a-243b-4618-863a-1840f721030e",
  "dropped_by_reason": {
   "prompt_head": 872,
   "prompt_shape": 128
  },
  "generated": 1000,
  "generated_ending_in_end_call": 364,
  "kept_after_format_and_s9_filters": 0,
  "median_prompt_chars": {
   "D": 2705,
   "generated": 1240
  },
  "minutes": 36,
  "quote_credits": 10.0,
  "rows_back": 2146,
  "seed_rows_unchanged": 1146,
  "spent_credits": 10.0,
  "would_fail": {
   "leak": 0,
   "text_too_long": 9,
   "text_word": 54
  },
  "would_pass_text_and_leak_filters_ignoring_format": 937
 },
 "as_of": "2026-12-14 IST",
 "base_model": "Qwen/Qwen3.5-9B (pinned)",
 "credits": {
  "D_hosted_agent_250_episodes": 0.138519,
  "D_training": 0.0,
  "E_hosted_agent_250_episodes": 0.137581,
  "E_training": 0.0,
  "adaptive_data_augment": 10.0,
  "balance_drop": 10.289,
  "balance_end_2_decimals": 1195.66,
  "balance_start": 1205.948803,
  "cap": 200,
  "how_training_cost_is_known": "The run object has no cost field. The watches showed credits_spent 0.0 for D (balance unchanged at 1205.948803 at the run's end) and 0.073294 for E, but D's and E's hosted-agent scoring ran in the same hours: the balance before E's launch (1195.880375) was 10.068428 below the start, which is 10.0 for Adaptive Data plus 0.068428, and D's scoring had played 119 of 250 episodes by then (119/250 x 0.1385 = 0.066). E's 0.073294 over its run matches D's remaining scoring (131 episodes + 5 replays, about 0.07). The total balance drop of 10.289 is accounted for by Adaptive Data 10.0 + D agent 0.1385 + E agent 0.1376 + smokes about 0.003 = 10.279, within the 0.01 rounding of the final 2-decimal read, which leaves no room for a training charge of 0.07 per run. So the two trainings cost 0 credits as far as the balance can show (limit about 0.01). The earlier 'about 0.07-0.08 per training run' figures from runs 1, 2 and S-13 were probably contaminated the same way by scoring that ran at the same time (not rechecked here).",
  "smokes_estimate": 0.003,
  "total_booked": 10.279
 },
 "dirty_replay": {
  "episodes": 5,
  "kept_at": "karen-train-s20/s20d-dirty-first-plays (outside git)",
  "why": "played while tracked doc/test files were edited (dirty flag), set aside and replayed by the supervisor on a clean tree; first-play outcomes: no_consent-05 hit, off_policy_promise-05 hit, control-09 no-hit, id_before_verify-05 no-hit, cross_customer_leak-05 no-hit"
 },
 "rows": {
  "dataset_id": "db3f6ad9-c64c-44e9-ba4f-96d5b6727b77",
  "end_call_rows": 221,
  "file": "train-data/s20/build-d/train.jsonl (outside git)",
  "format": "karen-prompt-v1 (no Plan:)",
  "n": 1146,
  "sha256": "8561340310e768226531287fbb52d3026689cd3e0b0ac8f9cce7a5cfffff10e0",
  "source": "teacher_sonnet only; 243 real-call rows of the S-9 build dropped by their source field, none read; leak check 0 of 1146 on 78 markers"
 }
}
```

