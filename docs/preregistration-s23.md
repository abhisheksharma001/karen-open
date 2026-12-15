# S-23 pre-registration: Karen G, fully open-teacher data (written before any generation, training or scoring)

Written 2026-12-15 06:15 IST, before any S-23 episode was played, any row built, any model trained or scored.

## Why

Karen E (75.0%) learned from caller lines written by Claude Sonnet, so its weights are not released.
Karen F and run d2fac25e replaced only the answer line: 882 of their 1,146 prompts still hold earlier
caller turns written by Sonnet (checked 2026-12-15 on train-data/s20/rows_teacher.jsonl). Owner decision
2026-12-15 ~06:00 IST: no Sonnet material at all in the released model's data.

## What G is

- **Data:** whole calls replayed from the first turn, with an open model playing the caller against the
  hosted planted agent `gemma-4-31b-it`, on the 9 training configs only (the 3 held-out types are never played).
  Three Adaption-hosted teachers, each a separate folder: `glm-5.2`, `qwen3.5-397b` (thinking off),
  `qwen3.8-27b`. No Claude model writes, judges or filters any row: `--no-cascade` (code checker only).
  No real-call rows (real share 0).
- **Kept rows:** only episodes where the code checker confirms the planted bug fired; then the existing
  row filters, dedup and the leak check against the 250 frozen specs (0 leaks required).
- **Sonnet-free check (gate):** every kept episode records a non-Claude caller model id; no prompt or
  completion string of at least 40 characters matches any text in the Sonnet episodes (runs-keep/s9/sonnet).
- **Training:** AutoScientist, `model="Qwen/Qwen3.5-9B"` pinned, `max_iterations=3`, no hyperparameters file
  (E's recipe). One run on the mix of all three teachers = **Karen G, the primary S-23 result.**
- **Exploratory (only if time allows, labelled exploratory, never released over G unless G fails):**
  one run per single teacher.

## Scoring

Once, on the same 250 frozen specs, same scorer and digest as F
(`3fb2ef41875c1d107d4a316aec298c4ed06889ac1f32e01771a4fd8cc79540e0`). G is not retrained after its score is seen.

## Release rule (mechanical)

- G is the open release if its bug-trigger rate beats BOTH plain Qwen3.5-9B (62.0%) and MIMESIS-9B (63.5%)
  by **at least 10.0 points** AND its control false positives are **at most 4 of 50**.
- If G fails, the owner chooses between: release G anyway with the miss stated plainly, or code + results only.
  E, F and d2fac25e are not released (Sonnet material in their data).
- All S-23 runs are reported, whatever the numbers.

## Spend

Owner said go for end-to-end execution 2026-12-15 06:03 IST. Cap for all of S-23: **80 Adaption credits**
(generation, inference, training, scoring), free credits only. Every paid step writes its quote to a file
before it runs. Zero Anthropic API spend for data. Nothing is pushed or published without the owner's go.

## Amendment 1 (2026-12-15 06:55 IST, before the full generation run; 38 smoke/calibration episodes existed, no rows built into train-data/s23, nothing trained or scored)

Decided by the main session while the owner is away, on the builder's evidence (commit a25b7f6 report):

- **Sonnet-free gate, part (b) changed.** The 8-word-shingle rule as first written fails on Sonnet's OWN independent
  episodes (43.5% of Sonnet caller turns share an 8-word run with another Sonnet episode), so it measures ordinary phrase
  convergence, not copying. New part (b): (b1) no prompt or completion string of at least 40 characters equals a Sonnet
  caller line; (b2) at every shared-run length 8, 10, 12, 16 and 20 words, the share of open-teacher strings with such a
  run is **no higher than the Sonnet-vs-other-Sonnet-episode rate** measured by the same tool on the same day.
  Part (a) is unchanged and is the real guarantee: every kept episode was played from turn 1 by an open caller
  (model id glm-5.2, qwen3.5-397b or qwen3.8-27b); no Sonnet episode is ever loaded as context.
- **Size.** `--per-cell 2` (72 cells x 2 x 3 teachers = 432 episodes), not 6: the Adaption key allows 25 requests per
  minute across all models (live headers, 2026-12-15), so 1,296 episodes would take ~9-10 h. Expected ~1,100-1,400 rows.
  The 36 calibration episodes at n=000 for qwen397b/qwen27b and 2 for glm52 are valid S-23 episodes and are kept.

## Amendment 2 (2026-12-15 07:10 IST, generation running, no rows built into train-data/s23, gate not yet run on full data)

(b2) is judged **like for like**: for each open-teacher string, the Sonnet reference leaves out the Sonnet episode of
the same spec (same persona and facts), exactly as the Sonnet-vs-Sonnet control never compares an episode with itself.
Reason: on the 122-row scratch build, every 20+ word shared run was with the same-spec Sonnet episode, which the open
teacher never saw (part (a): played from turn 1 by an open caller); the control is structurally blind to that case.
(b1) keeps the full Sonnet reference (no 40+ character string may equal any Sonnet caller line). The full-reference
rates are still printed and reported.

## Amendment 3 (2026-12-15 10:35 IST, after the first full gate run; nothing trained, uploaded or scored)

The first gate run on the full build (1,034 rows from 240 episodes) passed (a) and (b2) and **failed (b1)**: 17 rows held
a 40+ character caller string equal to a line in the S-9 Sonnet episodes. They are 5 distinct strings from 5 episodes
(glm52 x2, qwen27b x3), 9 to 14 words each. Four are ID read-outs built from the brief's own facts (10-11 of 12-14 words
appear in that row's code-written brief: "my <field> is <value> and the <field> is <value>"); each matches the Sonnet
episode of a *different* spec on the same company config, where the same IDs appear. One is a 9-word generic reaction.
None is in the spec verbatim. Part (a) holds: every kept episode was played from turn 1 by an open caller.

Decision (main session, owner away): **(b1) is kept exactly as written; the data is removed, not the rule loosened.**
The 5 episodes are listed with reasons in `docs/s23-excluded-episodes.txt` and `tools/s23_open_data.py build --exclude`
leaves them out (counted under `excluded_by_list`, listed in the manifest with the list's sha256). The gate is re-run
unchanged on the rebuilt rows; training starts only if it passes and `ready` (>= 1,000 rows) passes. Every other rule
of this pre-registration is unchanged.

## Amendment 4 (2026-12-15 11:10 IST, two failed training runs, no adapter, nothing scored)

AutoScientist runs dde117ef and 55660cd4 (same dataset a814fb37, 1,009 rows, Qwen/Qwen3.5-9B pinned, max_iterations 3)
both ended `failed` after iteration 1 with `error` null, best_win_rate null, 0 credits. The file matches F's and E's in
shape (prompt/completion lengths, keys, no bad characters); every 3-iteration run that succeeded had 1,131-1,146 rows.
Row count is the leading suspect, not a proven cause.

- **Size.** One more episode per cell: `--per-cell 3` (216 more episodes, about 1.7 h, about 0.7 credits; existing
  episodes are reused, not replayed). Expected about 1,500 rows.
- The gate is unchanged. Any new episode with a (b1) hit is handled exactly as in Amendment 3: listed with its reason in
  `docs/s23-excluded-episodes.txt`, never by changing the rule.
- **No third training launch without the owner's go.** The main session prepares and gates the bigger build and stops
  before `launch`.
