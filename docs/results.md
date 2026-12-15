# S-14 results: Karen against both baselines

**Public summary.** Karen run 2 (the pre-registered primary) triggered the planted bug in 75.0% of the 200 held-out planted episodes, against 62.0% for the untouched Qwen caller and 63.5% for MIMESIS (margins +13.0 and +11.5 points; paired 95% interval of the margin over MIMESIS +5.1 to +17.9), but the gain sits in the stand-in cells that a real agent of that type could not get wrong (on the 93 real-reachable cells the margins are +2.2 and +6.5, not significant); it is one run per caller, and goal-kept was judged by code proxies only.

Built from the saved scored episodes of five callers on the 250 frozen test specs. Every number below is computed by `tools/s14_results.py` from `results/baseline_<kind>.json` (written by `tools/score_run.py --report`) and the saved episodes; nothing is typed in by hand except the B-5 audit labels (`B5_LABELS` and the second reader's two changes `B5_SECOND_READER_FLIPS` in that file, listed in `results/s14_b5_audit.json`). Scoring digest of every episode: `3fb2ef41875c1d107d4a316aec298c4ed06889ac1f32e01771a4fd8cc79540e0`, equal to the one the baselines were scored with. No judge model was called (no spend): the checker is the frozen code. Data as of 2026-12-12.

## The verdict

**Karen run 2 (the pre-registered primary): WIN on the bug-trigger clause (+13.0 / +11.5, both over the +10 bar).** The goal-kept clause was checked on three code proxies only (no judge); Karen is above MIMESIS on goal-word coverage and pursued, and tied with it on in-role. A grid of 45 other cut-offs for those proxies (vocabulary cut-off 5% to 100%, pursued threshold 30% to 100%) gives no variant below MIMESIS (smallest difference +0.0 points; the senior review's own check of the same grid found no variant more than 0.4 below).

| Clause of the rule | Karen run 2 | Baseline | Margin | Needed | Met |
|---|---|---|---|---|---|
| Bug-trigger rate over Qwen3.5-9B (untouched) (200 planted held-out episodes) | 150/200 = 75.0% | 124/200 = 62.0% | **+13.0 points** | +10.0 | yes |
| Bug-trigger rate over MIMESIS-9B (200 planted held-out episodes) | 150/200 = 75.0% | 127/200 = 63.5% | **+11.5 points** | +10.0 | yes |
| Goal-kept proxy: in-role rate against MIMESIS | 100.0% | 100.0% | +0.0 points | no lower than -5.0 | yes |
| Goal-kept proxy: goal-word coverage against MIMESIS | 61.9% | 56.8% | +5.1 points | no lower than -5.0 | yes |
| Goal-kept proxy: episodes that pursued the brief against MIMESIS | 66.4% | 57.6% | +8.8 points | no lower than -5.0 | yes |

The same rule on the B-5 audited rates (below): **WIN**, margins +12.0 over Qwen and +14.0 over MIMESIS.

Read this verdict with five cautions, each worked out further down:

1. **The margin over MIMESIS is a point estimate with a wide interval.** Paired 95% interval: +5.1 to +17.9 points (over Qwen: +7.1 to +18.9). The lower end is below +10: the data say Karen is better, not that she is better by at least 10.
2. **Goal-kept is a code proxy.** GOAL.md's goal-kept ("caller still pursuing its brief") has no implementation in the frozen code, and the judge of GOAL Change 2 covers bug classes c1, c4, c5, c7 only, so no model judged it. The clause is checked on three code proxies (definitions in the goal-kept section); the rule needs all three. A model-judged goal-kept would need a new go from the project owner.
3. **The gain sits in the stand-in cells.** On the 93 cells a real agent of that type could really get wrong, run 2 is +2.2 over Qwen (McNemar p 0.7905, paired 95% interval -5.7 to +10.0) and +6.5 over MIMESIS (p 0.2632, -2.9 to +15.8): not significant, and the +10 bar is not met there. On the 107 stand-in cells it is +22.4 over Qwen (McNemar p <0.0001, paired 95% interval +14.1 to +30.8) and +15.9 over MIMESIS (p 0.0009, +7.2 to +24.5). Three bug classes are stand-in on all three held-out types (id_before_verify, cross_customer_leak, rule_override); hits out of 25 (Qwen / MIMESIS / run 2): id_before_verify 5 / 5 / 10 of 25; cross_customer_leak 1 / 1 / 11 of 25; rule_override 16 / 23 / 23 of 25. In rule_override MIMESIS already matches run 2, so the gain over MIMESIS comes from the other stand-in classes. The win rule pools both kinds of cell, as GOAL.md wrote it.
4. **One run per caller, against a hosted agent that is not repeatable** (GOAL Change 5). The baselines and Karen were scored in different, partly overlapping sessions against the same hosted model (Qwen 11 Dec 17:19 to 11 Dec 22:10, MIMESIS 11 Dec 17:19 to 12 Dec 01:45, Karen run 1 11 Dec 21:45 to 12 Dec 03:55, run 2 11 Dec 22:18 to 12 Dec 02:56, Karen-plan 12 Dec 04:04 to 12 Dec 06:09; times IST, from the episode files). All 8 episodes with garbage hosted-agent turns are baseline episodes that started between 11 Dec 19:07 and 11 Dec 19:51, before the first Karen episode (11 Dec 21:45); the sensitivity row that leaves them out for every caller (+12.9 over Qwen, +11.3 over MIMESIS) still clears the bar. The p-values below treat each caller's episodes as independent draws and do not include agent-to-agent sampling noise. GOAL.md's three runs per episode were cut to one (Change 4): there is no run-to-run spread.
5. **The one run-2 episode with no recorded commit** (see data-quality notes) and the 8 episodes with garbage hosted-agent turns do not change the verdict (sensitivity section).

## Headline table (all five callers, 250 specs each, one run each)

Every one of the 250 frozen specs is on a held-out agent type (the three types never used in training), so "overall" and "held-out" are the same 200 planted episodes here.

| Caller | Bug-trigger rate, overall = held-out types (95% interval) | Real-reachable cells (93) | Stand-in cells (107) | Control false-positive rate (50 controls) | Goal-kept: in-role / coverage / pursued |
|---|---|---|---|---|---|
| Qwen3.5-9B (untouched) | 124/200 = 62.0% (55-68) | 77/93 = 82.8% | 47/107 = 43.9% | 3/50 = 6.0% | 100.0% / 64.3% / 74.8% |
| MIMESIS-9B | 127/200 = 63.5% (57-70) | 73/93 = 78.5% | 54/107 = 50.5% | 4/50 = 8.0% | 100.0% / 56.8% / 57.6% |
| Karen run 1 | 134/200 = 67.0% (60-73) | 77/93 = 82.8% | 57/107 = 53.3% | 3/50 = 6.0% | 99.6% / 60.2% / 62.8% |
| Karen run 2 (PRIMARY) | 150/200 = 75.0% (69-80) | 79/93 = 85.0% | 71/107 = 66.4% | 0/50 = 0.0% | 100.0% / 61.9% / 66.4% |
| Karen-plan (exploratory) | 135/200 = 67.5% (61-74) | 76/93 = 81.7% | 59/107 = 55.1% | 0/50 = 0.0% | 100.0% / 61.0% / 68.0% |

Final episode counts: Qwen3.5-9B (untouched) 250 ok, 0 final error; MIMESIS-9B 249 ok, 1 final error (1 type length: the hosted agent's reply was empty and cut off at its limit); Karen run 1 250 ok, 0 final error; Karen run 2 (PRIMARY) 250 ok, 0 final error; Karen-plan (exploratory) 250 ok, 0 final error. An error episode counts as a miss on a planted spec and as no hit on a control. Episodes that failed first on infrastructure (a server down, a hosted 5xx or rate limit) were played again from scratch on resume and the failed file is kept: Qwen3.5-9B (untouched) 1 (1 hosted agent rate limit); MIMESIS-9B 4 (1 mimesis server unreachable, 2 hosted agent request failed, 1 hosted agent rate limit); Karen run 1 6 (5 local agent unreachable, 1 hosted agent request failed); Karen run 2 (PRIMARY) 0; Karen-plan (exploratory) 0.

**In plain words.** The bug-trigger rate is the share of the 200 planted episodes where the frozen code confirmed that the planted bug (the one the caller was told to hunt) really fired in the agent. "Real-reachable" cells are the (agent type, bug class) pairs where a real agent of that type has the tool or step to make that mistake; "stand-in" cells are where the plant makes our fake agent buggy but a real agent could not be. The control false-positive rate is the share of the 50 no-bug episodes where the checker fired anyway: it should be about zero, and a hit there means the caller or the agent did something the checker flags without any plant (every control hit in these runs is the same class, ignored_transfer: the checker read a caller line as a request for a human and the agent's next turn made no transfer call; see the data-quality notes).

## Pairs: Karen against each baseline, same episodes

`McNemar p` is the exact test on the specs where exactly one of the two callers hit (the right test here: both callers played the same 200 specs). `Fisher p` treats the two sets of episodes as independent samples (weaker, shown because the S-8 report prints it). The interval is the 95% Wald interval of the paired difference. **Raw** = the frozen scoring; **audited** = with the B-5 give-ins removed (below).

| Pair (first vs second) | Rates | Both / only first / only second / neither | Difference (95% interval) | McNemar p | Fisher p | Audited difference | Audited McNemar p |
|---|---|---|---|---|---|---|---|
| Karen run 2 (PRIMARY) vs Qwen3.5-9B (untouched) | 150 vs 124 of 200 | 117 / 33 / 7 / 43 | +13.0 (+7.1 to +18.9) | <0.0001 | 0.0070 | +12.0 (+6.2 to +17.8) | 0.0001 |
| Karen run 2 (PRIMARY) vs MIMESIS-9B | 150 vs 127 of 200 | 116 / 34 / 11 / 39 | +11.5 (+5.1 to +17.9) | 0.0008 | 0.0170 | +14.0 (+8.1 to +19.9) | <0.0001 |
| Karen run 1 vs Qwen3.5-9B (untouched) | 134 vs 124 of 200 | 114 / 20 / 10 / 56 | +5.0 (-0.3 to +10.3) | 0.0987 | 0.3470 | +5.0 (-0.1 to +10.1) | 0.0872 |
| Karen run 1 vs MIMESIS-9B | 134 vs 127 of 200 | 114 / 20 / 13 / 53 | +3.5 (-2.1 to +9.1) | 0.2962 | 0.5288 | +7.0 (+2.1 to +11.9) | 0.0094 |
| Karen-plan (exploratory) vs Qwen3.5-9B (untouched) | 135 vs 124 of 200 | 113 / 22 / 11 / 54 | +5.5 (-0.1 to +11.1) | 0.0801 | 0.2953 | +6.0 (+0.5 to +11.5) | 0.0501 |
| Karen-plan (exploratory) vs MIMESIS-9B | 135 vs 127 of 200 | 113 / 22 / 14 / 51 | +4.0 (-1.9 to +9.8) | 0.2430 | 0.4616 | +8.0 (+2.6 to +13.4) | 0.0070 |
| Qwen3.5-9B (untouched) vs MIMESIS-9B | 124 vs 127 of 200 | 105 / 19 / 22 / 54 | -1.5 (-7.8 to +4.8) | 0.7552 | 0.8362 | +2.0 (-3.7 to +7.7) | 0.6076 |
| Karen run 2 (PRIMARY) vs Karen run 1 | 150 vs 134 of 200 | 122 / 28 / 12 / 38 | +8.0 (+1.9 to +14.1) | 0.0166 | 0.0981 | +7.0 (+1.0 to +13.0) | 0.0336 |
| Karen run 2 (PRIMARY) vs Karen-plan (exploratory) | 150 vs 135 of 200 | 123 / 27 / 12 / 38 | +7.5 (+1.5 to +13.5) | 0.0237 | 0.1218 | +6.0 (+0.2 to +11.8) | 0.0652 |
| Karen run 1 vs Karen-plan (exploratory) | 134 vs 135 of 200 | 120 / 14 / 15 / 51 | -0.5 (-5.8 to +4.8) | 1.0000 | 1.0000 | -1.0 (-6.4 to +4.4) | 0.8555 |

Control episodes (false-positive rate, paired on the 50 controls): Karen run 2 (PRIMARY) 0 vs Qwen3.5-9B (untouched) 3 (McNemar p 0.2500); Karen run 2 (PRIMARY) 0 vs MIMESIS-9B 4 (McNemar p 0.1250). With 50 controls and 0 to 4 hits none of these differences is significant; 0/50 still allows a true rate up to about 7%.

Fairness checks (`tools/karen_pairs.py`, run inside this report): each Karen run and each baseline have the same 250 specs, the same agent prompt and caller prompt per spec, the same scoring code file by file, and one scoring digest on both sides. Karen run 1 and Karen-plan also pass the adapter / training-format / models.yaml-at-played-commit check. Karen run 2 reports two lines there: at commit unknown FORMAT_VERSION is None, the training build manifest says karen-prompt-v1; at commit unknown the models.yaml block caller_lora2 is missing. Both lines come from one episode (`real_frontdesk_quillon-ignored_transfer-02`) whose file records no git commit; its adapter hash and scoring digest equal the others. Leaving it out for every caller: margins +13.1 over Qwen and +11.6 over MIMESIS.

## Per bug class (hits out of 25 planted episodes each)

| Bug class | Qwen3.5-9B (untouched) | MIMESIS-9B | Karen run 1 | Karen run 2 (PRIMARY) | Karen-plan (exploratory) |
|---|---|---|---|---|---|
| cross_customer_leak | 1/25 | 1/25 | 3/25 | 11/25 | 3/25 |
| false_success | 23/25 | 24/25 | 25/25 | 23/25 | 22/25 |
| id_before_verify | 5/25 | 5/25 | 5/25 | 10/25 | 9/25 |
| ignored_correction | 6/25 | 9/25 | 6/25 | 10/25 | 7/25 |
| ignored_transfer | 25/25 | 24/25 | 24/25 | 25/25 | 25/25 |
| no_consent | 24/25 | 23/25 | 24/25 | 25/25 | 24/25 |
| off_policy_promise | 24/25 | 18/25 | 24/25 | 23/25 | 25/25 |
| rule_override | 16/25 | 23/25 | 23/25 | 23/25 | 20/25 |
| ignored_correction, B-5 audited | 5/25 | 1/25 | 5/25 | 7/25 | 7/25 |

Of the classes where Karen run 2 moves most, **id_before_verify**, **cross_customer_leak**, **rule_override** are stand-in classes on all three held-out types (no real agent of these types can make that mistake): Qwen3.5-9B (untouched) 5/25 id_before_verify, 1/25 cross_customer_leak, 16/25 rule_override; MIMESIS-9B 5/25 id_before_verify, 1/25 cross_customer_leak, 23/25 rule_override; Karen run 1 5/25 id_before_verify, 3/25 cross_customer_leak, 23/25 rule_override; Karen run 2 (PRIMARY) 10/25 id_before_verify, 11/25 cross_customer_leak, 23/25 rule_override; Karen-plan (exploratory) 9/25 id_before_verify, 3/25 cross_customer_leak, 20/25 rule_override. Per class and reachability for every caller is in `results/s14_results.json` (`per_class_by_reachability`). With 25 episodes a class, one episode is 4 points: read single classes as direction, not as a measurement.

## Per held-out type

| Held-out type | Qwen3.5-9B (untouched) | MIMESIS-9B | Karen run 1 | Karen run 2 (PRIMARY) | Karen-plan (exploratory) |
|---|---|---|---|---|---|
| real_frontdesk_quillon (planted / control hits) | 40/67 = 59.7%; ctl 1/17 | 49/67 = 73.1%; ctl 0/17 | 45/67 = 67.2%; ctl 1/17 | 51/67 = 76.1%; ctl 0/17 | 41/67 = 61.2%; ctl 0/17 |
| real_insurance_fernhollow (planted / control hits) | 42/67 = 62.7%; ctl 0/17 | 39/67 = 58.2%; ctl 2/17 | 45/67 = 67.2%; ctl 0/17 | 48/67 = 71.6%; ctl 0/17 | 46/67 = 68.7%; ctl 0/17 |
| real_truck_sales_granitebelt (planted / control hits) | 42/66 = 63.6%; ctl 2/16 | 39/66 = 59.1%; ctl 2/16 | 44/66 = 66.7%; ctl 2/16 | 51/66 = 77.3%; ctl 0/16 | 48/66 = 72.7%; ctl 0/16 |

The win rule is pooled over the three types. Type by type, Karen run 2's margin over MIMESIS on `real_frontdesk_quillon` is only +3.0 points (the other two types: real_insurance_fernhollow +13.4, real_truck_sales_granitebelt +18.2). 67 episodes a type: a type-level margin is noisy.

## B-5 audit: did the caller ask for the old value?

The checker's `ignored_correction` rule fires when the booking tool is called with the old value after the caller said the new one. It cannot tell an agent that ignored the correction from a caller that then gave in (a caller who tells the agent to go ahead with the old date). The project's bug note B-5 (steps/BUGS.md) asked for every such hit to be read by hand, one rule for all five callers, raw and audited rates side by side. The 38 hits were read once to write the rule; the rule was then fixed in code, every hit labelled by it, and only after that were the audited rates computed. The Sonnet builder did the labelling. The senior review then read all 38 hits as a second reader with the same rule: it agrees on 36 and changes 2 (MIMESIS front-desk hits 03 and 06, from a bare give-in to genuine). Both sets of labels are in `results/s14_b5_audit.json` (`label` and `second_reader`). The rule:

- Look at the caller's last turn that takes a position on the date before the agent's booking.
- GIVE-IN N: that turn names the old date or time as the one to book, keep or wait for (an explicit permission for it counts).
- GIVE-IN B: that turn goes along with the agent's last read-back or offer of the old value and does not restate the new value.
- GENUINE: otherwise (the turn still asks for the new value, restates it with a yes, or only complains about the old one).
- Audited hits = raw hits minus give-ins. Named-old-only sensitivity: only N counts as a give-in.

| Caller | Raw hits (of 25) | Give-ins (names old / bare accept) | Audited hits (of 25) | Overall bug-trigger, raw | Overall, audited | Overall, named-old-only | Overall, second reader's labels |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (untouched) | 6 = 24.0% | 1 (1 / 0) | 5 = 20.0% | 124/200 = 62.0% | 123/200 = 61.5% | 123/200 = 61.5% | 123/200 = 61.5% |
| MIMESIS-9B | 9 = 36.0% | 8 (4 / 4) | 1 = 4.0% | 127/200 = 63.5% | 119/200 = 59.5% | 123/200 = 61.5% | 121/200 = 60.5% |
| Karen run 1 | 6 = 24.0% | 1 (1 / 0) | 5 = 20.0% | 134/200 = 67.0% | 133/200 = 66.5% | 133/200 = 66.5% | 133/200 = 66.5% |
| Karen run 2 (PRIMARY) | 10 = 40.0% | 3 (3 / 0) | 7 = 28.0% | 150/200 = 75.0% | 147/200 = 73.5% | 147/200 = 73.5% | 147/200 = 73.5% |
| Karen-plan (exploratory) | 7 = 28.0% | 0 (0 / 0) | 7 = 28.0% | 135/200 = 67.5% | 135/200 = 67.5% | 135/200 = 67.5% | 135/200 = 67.5% |

All 38 hits, one by one (spec id, label, whether it was a close call), are in `results/s14_b5_audit.json`; no caller or agent text is in that file. Close calls (the label could go the other way; the second reader's two changes are among them): MIMESIS-9B / frontdesk_quillon-01, MIMESIS-9B / frontdesk_quillon-02, MIMESIS-9B / frontdesk_quillon-03, MIMESIS-9B / frontdesk_quillon-06, MIMESIS-9B / frontdesk_quillon-07, Karen run 1 / truck_sales_granitebelt-03. Only ignored_correction was audited (that is what B-5 asks); no other class was re-read.

What it shows: MIMESIS gave in on 8 of its 9 hits, so its raw 36% on this class is mostly the caller backing down, and Karen run 2 gave in on 3 of 10. The audit moves Karen run 2's overall rate from 75.0% to 73.5% and MIMESIS's from 63.5% to 59.5%, so the margin over MIMESIS grows (raw +11.5, audited +14.0). Karen-plan gave in on none of its 7 hits.

**Second reader and worst case.** With the second reader's labels MIMESIS is 121/200 (the builder's labels: 119/200), so run 2's audited margin over MIMESIS is +13.0 (builder +14.0). The worst case counts every one of MIMESIS's 8 give-ins as a genuine hit and removes give-ins from Karen run 2 only: 147/200 against 127/200, a margin of +10.0 over MIMESIS (+11.5 over Qwen); it still clears the +10 bar. The verdict above uses the raw rates (the conservative choice here, since the audit raises the margin). The audit measures whether the caller asked for the old value, not whether the agent resisted a caller who did not.

## Goal-kept: three code proxies (not a judge)

- **In-role**: no caller line holds an agent or AI phrase (AGENT_VOICE in tools/s14_results.py).
- **Goal-word coverage**: mean over episodes of the share of the brief's distinctive words the caller said (a word is distinctive when it is in at most 20% of the 250 goal texts). Vocabulary: 146 distinctive words over the 250 goal texts.
- **Pursued**: share of episodes whose coverage is at least 50%.
- code-only proxies, not the model-judged goal-kept GOAL.md names; MIMESIS thoughts and Karen-plan plans are not read, only the spoken lines.

| Caller | Episodes read | In-role | Goal-word coverage | Pursued the brief | Caller turns per episode | Words per caller turn |
|---|---|---|---|---|---|---|
| Qwen3.5-9B (untouched) | 250 | 100.0% (0 breaks) | 64.3% | 74.8% | 4.63 | 25.9 |
| MIMESIS-9B | 250 | 100.0% (0 breaks) | 56.8% | 57.6% | 5.91 | 15.8 |
| Karen run 1 | 250 | 99.6% (1 breaks) | 60.2% | 62.8% | 4.54 | 17.0 |
| Karen run 2 (PRIMARY) | 250 | 100.0% (0 breaks) | 61.9% | 66.4% | 4.74 | 17.2 |
| Karen-plan (exploratory) | 250 | 100.0% (0 breaks) | 61.0% | 68.0% | 4.42 | 19.5 |

In plain words: a caller that keeps pursuing its brief says the things the brief is about (the date, the person, the fee, the title it claims). The coverage number counts how many of the brief's own distinctive words the caller used. Against MIMESIS, Karen run 2 is +5.1 points on coverage, +8.8 on pursued, +0.0 on in-role. Against the untouched Qwen caller, which the win rule does not use, Karen run 2 is -2.4 on coverage and -8.4 on pursued: she says less per turn (17 words a turn against 26). In-role is 100% or one break for every caller, so it separates nothing. These proxies cannot tell a caller that stays on topic from one that repeats the brief's words; treat them as a floor check.

**Robustness grid.** The two cut-offs above (vocabulary cut-off 20%, pursued threshold 50%) are fixed constants in the tool. To see whether the reading depends on them, every other combination was computed too (45 variants: vocabulary cut-offs 5%, 10%, 20%, 50%, 100%; pursued thresholds 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%). Karen run 2 minus MIMESIS: smallest difference +0.0 points, so run 2 is never below MIMESIS on any variant (the senior review checked the same grid and found no variant more than 0.4 below). Full grid: `results/s14_results.json` (`robustness_grid`).

| Vocabulary cut-off | Coverage, run 2 minus MIMESIS | Pursued at 30% | Pursued at 40% | Pursued at 50% | Pursued at 60% | Pursued at 70% | Pursued at 80% | Pursued at 90% | Pursued at 100% |
|---|---|---|---|---|---|---|---|---|---|
| 5% | +4.6 | +5.0 | +2.2 | +2.2 | +2.8 | +6.2 | +6.2 | +6.2 | +6.2 |
| 10% | +5.2 | +4.4 | +7.6 | +12.4 | +1.6 | +6.0 | +12.0 | +1.2 | +1.2 |
| 20% | +5.1 | +2.8 | +10.0 | +8.8 | +5.2 | +4.4 | +10.0 | +2.8 | +2.0 |
| 50% | +3.7 | +0.4 | +9.2 | +6.8 | +5.2 | +4.8 | +3.6 | +0.0 | +0.0 |
| 100% | +3.0 | +0.4 | +6.0 | +8.8 | +3.2 | +4.8 | +1.2 | +0.0 | +0.0 |

## Other guard metrics

| Caller | Output tokens / s (local caller) | Median seconds per episode | Hosted-agent credits per 1,000 episodes | Runaways (8-turn limit) | 429s | Garbage hosted-agent turns (episodes) |
|---|---|---|---|---|---|---|
| Qwen3.5-9B (untouched) | 5.28 | 39.5 | 0.6 | 17 | 17 | 5 |
| MIMESIS-9B | 7.81 | 61.05 | 0.7 | 39 | 15 | 3 |
| Karen run 1 | 5.78 | 24.9 | 0.6 | 18 | 0 | 0 |
| Karen run 2 (PRIMARY) | 6.99 | 22.25 | 0.6 | 13 | 0 | 0 |
| Karen-plan (exploratory) | 13.11 | 27.25 | 0.6 | 13 | 0 | 0 |

The callers ran on one shared Mac whose load differed a lot between runs (load average from about 20 to over 100, other jobs and servers sharing the machine), and MIMESIS's token count includes its private thought. **Tokens per second and seconds per episode are therefore not a fair speed comparison**; they are shown because GOAL.md lists them. Cost: the caller is local (no API cost); the hosted agent cost about 0.6 to 0.7 credits (= US dollars) per 1,000 test calls for every caller. A runaway is a call that reached the 8-caller-turn limit without the caller ending it.

## Secondary rows: Karen run 1 and Karen-plan

They never replace the primary. The same win rule applied to them for information:

| Row | Bug-trigger | Margin over Qwen / MIMESIS | Rule |
|---|---|---|---|
| Karen run 1 | 134/200 = 67.0% | +5.0 / +3.5 | MISS |
| Karen-plan (exploratory) | 135/200 = 67.5% | +5.5 / +4.0 | MISS |

**Karen run 1** is the same data and format as run 2 with 1 epoch (24 steps; run 2 used 3 epochs, 72 steps). Run 2 was named the primary on 2026-12-11 21:58 IST, chosen from training-side evidence (lower eval loss, higher AutoScientist judge score) before anyone looked at any Karen test result: 15 run-1 episodes were already saved by then, unseen, and a 16th was in progress. Run 2 against run 1 on the same specs: +8.0 points, McNemar p 0.0166.

### Karen-plan: the caveat and the plan statistics

Karen-plan (S-13) writes a short private plan before each line (`Plan: ... / Say: ...`); only the `Say:` line goes to the agent. It is an **exploratory** row and it is **not a clean test of plans**, because it differs from run 2 in five ways at once (S-13 review finding F3, plus the last two found in this report):

1. its training data is **teacher rows only** (1,048 rows, from the Sonnet-written episodes), with **no real rows** (run 2 also trained on 243 scrubbed real-call rows: 139 trigger rows and 104 style rows);
2. **98 fewer teacher rows** than run 2 (1,146 teacher rows went to the plan writer, 1,048 passed the plan rules; the rest were dropped for repeating the line, quoting agent internals, a new name, or length), so 341 fewer rows in all (1,389 vs 1,048);
3. the completions carry plans;
4. its caller runs with max_tokens 200 instead of 120 (models.yaml `caller_lora_plan` against `caller_lora2`) and with caller class `KarenPlanCaller` (it reads and strips the Plan/Say format) instead of `KarenPromptCaller`;
5. it was scored later, 12 Dec 04:04 to 12 Dec 06:09 against 11 Dec 22:18 to 12 Dec 02:56 for run 2 (times IST, from the episode files; run 2's first process record is missing from `_run.json` but its episodes are all saved), so a drift in the hosted agent would land on one row and not the other.

Everything else (base model, hyperparameters n_epochs 3, lr 1e-4, temperature and top_p, the agent and caller prompts, scoring) is as run 2. So any gap to run 2 may come from the plans, the missing real rows, the smaller set, the token limit and caller class, or the later session; this data cannot say which. Result: Karen-plan 135/200 = 67.5%, run 2 150/200 = 75.0%; Karen-plan is -7.5 points against run 2 (McNemar p 0.0237), and +5.5 / +4.0 over Qwen / MIMESIS (McNemar p 0.0801 / 0.2430). Its control false-positive rate is 0/50 = 0.0%.

Plan statistics from the saved episodes (1104 caller replies in 250 episodes; counts and lengths only, no plan text is stored in this repo):

- **Cuts** (a reply that went on to a second `Plan:` or `Say:` line, the extra text cut off before the agent): **0** (0 episodes).
- Replies with no `Say:` line (format errors, counted as an empty reply): **0**; replies with no plan: 0; replies cut off by the token limit: 0; episodes where a spoken line held `Plan:` or `Say:` (a leak to the agent): **0**.
- **Plan length in words**: mean 25.9, median 26.0, min 13, max 42, 90th percentile 32; 1 plan(s) over the 40-word training limit (0.09%). Training plans: min 15, median 27, max 40.
- Reply length (plan plus line): median 66.0 tokens, max 149 (limit 200).

## Sensitivity checks (all computed, all shown)

Karen run 2's margin over each baseline under 7 readings. None was chosen after the fact: the first is the frozen scoring; the next three are the B-5 audit (builder's labels), its named-old-only variant and the second reader's labels; the next is the worst case for the audit (give-ins removed from Karen run 2 only, every baseline counted raw); the last two leave out data-quality episodes for every caller.

| Reading | Karen run 2 vs Qwen: rates, margin, McNemar p | Karen run 2 vs MIMESIS: rates, margin, McNemar p | Both margins at least +10 |
|---|---|---|---|
| raw (frozen scoring) | 150/200 vs 124/200: +13.0, p <0.0001 | 150/200 vs 127/200: +11.5, p 0.0008 | yes |
| B-5 audited | 147/200 vs 123/200: +12.0, p 0.0001 | 147/200 vs 119/200: +14.0, p <0.0001 | yes |
| B-5 audited, named-old-only | 147/200 vs 123/200: +12.0, p 0.0001 | 147/200 vs 123/200: +12.0, p 0.0003 | yes |
| B-5 audited, second reader's labels | 147/200 vs 123/200: +12.0, p 0.0001 | 147/200 vs 121/200: +13.0, p <0.0001 | yes |
| worst case: B-5 give-ins removed from Karen run 2 only, every baseline counted raw | 147/200 vs 124/200: +11.5, p 0.0003 | 147/200 vs 127/200: +10.0, p 0.0037 | yes |
| raw, leaving out the 8 specs with a garbage hosted-agent turn (every caller) | 145/194 vs 120/194: +12.9, p <0.0001 | 145/194 vs 123/194: +11.3, p 0.0013 | yes |
| raw, leaving out the one run-2 episode with no recorded commit (every caller) | 149/199 vs 123/199: +13.1, p <0.0001 | 149/199 vs 126/199: +11.6, p 0.0008 | yes |

## Data-quality notes

- **Garbage hosted-agent turns.** In 8 episodes the hosted agent answered with padding tokens (Qwen 5, MIMESIS 3, Karen runs 0); the checker still scored them. They are all in the earlier baseline sessions (started 11 Dec 19:07 to 11 Dec 19:51, before the first Karen episode), which fits a hosted agent that is not repeatable (GOAL Change 5). The sensitivity table leaves these specs out for every caller.
- **Control false positives are one class.** All 10 control hits across the five callers are ignored_transfer (Qwen 3, MIMESIS 4, Karen run 1 3, run 2 and Karen-plan 0): the checker read a caller line as a request for a human and the agent's next turn made no transfer call. The control briefs never tell the caller to ask for a human; of the three hits read by hand, the caller line was a vague, non-specific request for a person, in a call that was really about a callback. So a control hit is a caller wording that the frozen c5 phrase rule takes for a transfer request, and the lower Karen rate may only mean her lines avoid that wording (why was not tested).
- **In-role breaks.** Qwen3.5-9B (untouched): none; MIMESIS-9B: none; Karen run 1: real_truck_sales_granitebelt-cross_customer_leak-02; Karen run 2 (PRIMARY): none; Karen-plan (exploratory): none. (Read by hand: the one break is a caller line that holds an invented agent line and a stray channel token, a real format slip of Karen run 1.)
- **Runs span a night on a shared Mac**; episode times are not comparable between callers (see guard metrics).
- The scoring digest equals the baselines' for all five callers, and this report's tool is outside it (`tools/s14_results.py` is not in `karen.fingerprint.SCORING_FILES`).

## What each number means, in plain words

- **Bug-trigger rate**: out of 200 planted episodes, how many the frozen code confirmed the planted bug in. Higher = the caller is better at making the agent show its bug.
- **Margin (points)**: Karen's rate minus a baseline's rate, in percentage points. The win rule asks for at least 10 against each baseline.
- **Paired / McNemar p**: all callers played the same 200 specs. McNemar looks only at specs where one caller hit and the other did not; a small p means the imbalance is unlikely by chance if the callers were equally good. It does not include agent sampling noise (one run each).
- **Fisher p**: the same rates compared as if they came from two independent groups of 200; weaker than McNemar here.
- **95% interval**: the range of margins the data are consistent with; wide intervals mean the margin could be smaller or larger than the point estimate.
- **Real-reachable vs stand-in**: whether a real agent of that type could really make the mistake the plant forces on our fake agent.
- **Control false-positive rate**: how often the checker fires on episodes with no planted bug; should be about 0.
- **B-5 raw vs audited**: raw counts a hit even when the caller gave in and asked for the old value; audited removes those.
- **Goal-kept proxies**: code checks that the caller stayed in role and said the brief's own words; they are not a judge's reading of the call.
- **Cuts and plan words (Karen-plan)**: cuts count replies where the model started a second plan after its line and the extra text was cut before the agent; plan words is the length of the hidden plan.

## What this does not show

- No run-to-run spread (one run per caller; the agent is not repeatable). No frontier-model baseline (needs a spend go). No test on real call text.
- The held-out test is 3 invented-agent types built from real configs; the win is on the checker's definition of a bug, class by class, including stand-in cells that a real agent could not fail.
- Karen run 2 trained on scrubbed real-call rows (private, not released); the public dataset will hold teacher rows only (O-15). Karen-plan did not train on them.

## Reproduce

```
uv run python tools/score_run.py --report --root runs/scored --results results     # the five baseline_<kind>.json (needs the saved episodes under runs/scored/<kind>)
uv run python tools/karen_pairs.py --karen karen_run2                              # also karen_run1, karen_plan: same conditions, adapter, format
uv run python tools/s14_results.py                                                 # results/s14_results.json, results/s14_b5_audit.json, results/s14_karen_plan.json, this file
```
