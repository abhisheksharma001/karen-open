# S-20 — Open Karen: D and E (Sonnet-only data), AutoScientist + Adaptive Data

Status: GO (Abhishek 2026-12-14 09:49 IST: "go with the plan, clean copy, cc by 4.0 … okay with more 200").
Budget: HARD CAP 200 Adaption credits for this step (own ledger). Builder Sonnet, fresh Sonnet review.
Deadline: submission closes 17 Dec 23:59 IST; target publish 15 Dec.

## PRE-REGISTRATION (written 2026-12-14 09:52 IST, before any D/E training or scoring)
- Karen run 2 (ad8550f9) stays the PRIMARY result. D and E are added rows labelled
  "trained after the primary result was known; not pre-registered as primary".
- Release rule: the open model published on Hugging Face and Kaggle is whichever of D and E has the higher
  bug-trigger rate on the 200 planted held-out episodes (frozen scoring, digest 3fb2ef41…40e0).
  Tie → D (simpler). If the chosen one has control false positives > 4/50, publish the other instead.
- Both D and E are reported in full, whatever the numbers. Neither is retrained after its score is seen.
- No training data comes from the test set or its outcomes. Data = Sonnet-written teacher rows only (+ Adaptive Data
  expansion of them for E). No real call rows anywhere in D or E.

## D — run 2's recipe, Sonnet-only rows
- Rows: the teacher (Sonnet-written) rows of the S-9 build only, karen-prompt-v1 format (no Plan:), same filters as run 2.
- Training: Adaption AutoScientist, Qwen/Qwen3.5-9B, LoRA, run 2's hyperparams file (3 epochs, lr 1e-4, r 16), max_iterations 1.

## E — D's rows + Adaptive Data, AutoScientist loop
- Adaptive Data on D's rows: expand (quote cost with estimate=true first), aimed at more caller variety
  (keep: caller-line-only loss, prompt format unchanged, no test-set content). Check expanded rows with
  testset.leak_check and the S-9 filters; drop failures.
- Training: AutoScientist, same base, max_iterations 3 (let the loop run toward its target win rate);
  record every iteration's win rate.

## Score
- GGUF convert, caller blocks in configs/models.yaml (new ports, same max_tokens/sampling as caller_lora2),
  smoke 3 episodes, then full 250 with tools/supervise_score.sh, D then E (one local model server at a time).
- Report with tools/s14_results.py (add D and E rows), same caveats.

## Rules
Same as S-13/S-17: scoring code untouched (digest), no held-out files, real rows never read beyond filtering by
source field (never print or send their text), key via keyprompt only, Sonnet co-author line, tests pass, no push.
