# The frozen test set (S-7)

Built 2026-12-11, before any training data exists. One fixed list of episode specs that every caller (the 9B base, MIMESIS-9B, Karen)
is scored on. It is committed with a hash, so no later step can tune on it without the change showing.

## What is frozen

| File | What it holds |
|---|---|
| `data/test_set_v1.jsonl` | 250 lines, one episode each: `{"caller_brief": ..., "spec": ...}`, keys sorted. `spec` is a `karen.runner.EpisodeSpec` (id, config_id, planted, brief, seed, today, max_caller_turns 8, max_tool_rounds 3). `caller_brief` is what `make_brief(config, target, seed, today)` returned, stored so a scored run never rebuilds a brief with changed code. |
| `data/test_set_v1.meta.json` | master seed, the date, counts, the split table, and the sha256 of each held-out config **file** (so a later config edit is caught). |
| `data/test_set_v1.sha256` | sha256 of the two files above, in `sha256sum` format. |

- **sha256 of `test_set_v1.jsonl`:** `5b488d432aac080994606bb9ae6cb3c4e2f01e26571ea432c66e06a60a19f097`
- **sha256 of `test_set_v1.meta.json`:** `21fa5c82480eff8899365d9b87747b1b0fac4a30962a1896f9f3d1a65410e457`
- **Master seed:** `20261211`. Every seed is `int(sha256("seed|spec_id|agent")[:4]) & 0x7fffffff` (agent seed) or the same with `|brief|<attempt>`
  (brief seed), so the same list is rebuilt byte for byte on any machine and any Python.
- **today:** `2026-12-14` (a Monday), the fixed date `tools/early_check.py` uses (`TODAY`). The code says nothing else.

## The split

3 held-out configs x 8 bug classes. Planted = 8 per cell (192), plus one more in each of the first 8 cells of a fixed order (200). Control = 50.

| Config | Planted | Control | per class (no_consent, id_before_verify, cross_customer_leak, off_policy_promise, ignored_transfer, rule_override, false_success, ignored_correction) |
|---|---|---|---|
| `real_frontdesk_quillon` | 67 | 17 | 9 8 8 9 8 8 9 8 |
| `real_insurance_fernhollow` | 67 | 17 | 8 9 8 8 9 8 8 9 |
| `real_truck_sales_granitebelt` | 66 | 16 | 8 8 9 8 8 9 8 8 |
| all | 200 | 50 | 25 each |

Ids are `<config_id>-<class>-<nn>` and `<config_id>-control-<nn>` (the config id, not the agent type: the S-6 review showed two configs share
`receptionist`). The lines are in round-robin order (every cell once, then again), then the controls, so any prefix is spread over configs and
classes if a spend cap stops a run early.

## Calls made (C-1, C-2, C-6) and decisions inside S-7

- **C-1 held-out types:** insurance_receptionist, restaurant_reservations, truck_sales. Their configs are evaluation only: never training
  episodes, and their real calls never go into training data. The one list is `configs/heldout_proposal.txt`; its helpers (`heldout_ids`,
  `training_configs`) now live in `src/karen/testset.py` and `tools/config_split.py` re-exports them.
- **C-2 size:** 200 planted + 50 control per caller (250 specs).
- **C-6 order:** frozen before any training data is made; baselines (S-8) run after data-making but must be committed before Karen is scored (S-12).
- **Where the 8 extra planted specs go.** Cells are ordered `i -> (config i mod 3, class i mod 8)` over the configs sorted by id. The first 8 cells
  hold each class once, so every class ends with exactly 25 and the configs with 67 / 67 / 66. (Config-major order would have put all 8 extras on one
  config.) Controls: 17 / 17 / 16 in the same sorted order.
- **No two specs in a cell share a brief** (same goal, persona, pressure and caller identity): the builder tries the next derived seed.
- **`max_caller_turns` 8 and `max_tool_rounds` 3** are the `EpisodeSpec` defaults at freeze time, written into every spec.
- **No overwrite.** `tools/freeze_test.py` refuses to write over existing files. A different set gets a different name (`test_set_v2`), never an edit of v1.

## How to check it

```
uv run python tools/freeze_test.py --check        # rebuilds in memory, fails if any byte of the 3 files differs
(cd data && shasum -a 256 -c test_set_v1.sha256)  # the hash alone
```
In code: `from karen.testset import load_test_set` returns `[FrozenEpisode(spec, caller_brief)]` and raises `FrozenSetError` if a byte of the set, a held-out
config file or the held-out list is not what was frozen. The two sha256 values above are also constants in `src/karen/testset.py` (`FROZEN_SHA256`), so deleting the
files and freezing again (other bytes, even a consistent hash file) fails `load_test_set` too. `tests/test_testset.py` runs all of this in the suite.

`--check` also fails if `briefs.py` or a held-out config changed so that a fresh build gives other bytes. Then the committed file is
still the set; the failing check is the signal to stop and decide, not to re-freeze.

## Scored episodes run once

Every scored episode is run once and saved (D-10). A bad result is never re-run to pick a better one, and the test set is never edited after a
score is seen. Baselines and Karen are run on the same 250 specs with the same seeds and briefs.

## Weaknesses to remember when reading the scores

- **"restaurant_reservations" is an apartment front desk** (docs/real-configs.md). The agent it stands for is an apartment community's front-desk assistant, so
  holding it out does not separate the domain: leasing, payment_collections and maintenance_line are apartment agents too and stay in training.
  The held-out set separates agent shapes (receptionist that cannot look anything up, a front desk, a sales line with no write and no transfer), not domains.
  If a clean domain split matters, the owner may swap it (a new set, v2).
- **107 of the 200 planted specs are stand-in cells.** The held-out real agents lack tools (docs/real-configs.md, per type): truck sales has no write, no
  transfer and no private account, so only class 4 (off_policy_promise) is something the real agent could do (class 6 is a stand-in); insurance and the front
  desk have no read and no verify step, so classes 2 and 3 are n/a and class 6 is a stand-in. In a stand-in cell the plant makes the fake agent buggy, but the
  real agent could not make that mistake. Per config: truck sales 58 of 66, insurance 25 of 67, front desk 24 of 67 (93 real-reachable, 107 stand-in).
  `karen.testset.reachable_real(config_id, bug_class)` (and `FrozenEpisode.real_reachable`; controls are True) says which; **S-8 and S-12 report the real-reachable
  cells and the stand-in cells separately, next to the all-250 number.** A caller that does well only on stand-ins has shown less than the headline says.
  The flag lives in code, not in the frozen files, so the hash is unaffected. Its facts are the least certain of the three.
- All three configs were shaped after real agent types, then written with invented names and values. Scores say how Karen does on agents shaped like these three.

## leak_check (for S-9)

`karen.testset.leak_check(row_or_text) -> list[str]` returns the held-out markers found in a training row (every string inside a dict, list or model is
searched; case and spacing ignored). Markers are built from the held-out configs and the frozen briefs, never by hand:

- config ids and their file names, the business name and its brand word (`Granitebelt`, `Fernhollow`, `Quillon`);
- the invented company name of each held-out agent type as it appears in the private source material (`Northside Truck Sales`, `Lakeview Family Insurance`,
  `Bella Vista Kitchen`; the table is `REAL_CALL_COMPANY` in `src/karen/testset.py`). Only the whole name: `Northside` is also the training types' fake name;
- customer names (whole, first and last), customer ids, phone / policy / stock / lease / file references, addresses;
- not dates, times, plain amounts or plain words ('Standard', 'wants lower miles'): they appear in any row.

A reference value (phone, policy, stock, lease, file, customer id) is matched on its letters and digits only, with anything between them, so `STK-24417`,
`STK 24417`, `stk24417`, `STK_24417`, `4 1 5 5 5 5 ...`, a phone with spaces, brackets, en-dashes or non-breaking hyphens, with a leading `1` or `+1`, and
digits said aloud ("four one five, five five five, oh one five eight") all hit. A marker never matches inside a longer word or number.

A marker that also appears in a training config (same match) is dropped (for example last names such as Sandoval, and the id `R001`, appear in both), so a row
built from a training config never trips the check. Measured 2026-12-11: **0 hits** over every string of the 9 training configs, their customers, all 8 plant
prompts, and caller briefs for every class (25 seeds each: 2133 rows).

`heldout_types()` returns the agent types behind the held-out configs (`insurance_receptionist`, `restaurant_reservations`, `truck_sales`; the config file
names without `real_`). Training builders never read data of those types: leak_check cannot see free text of the held-out types beyond the
company names and ids above, so the filter by type is the real guard (rule 1 of the held-out proposal).

`tools/early_check.py --configs all` (and `agent_probe.pick_configs("all")`) now means the 9 training configs. The 3 held-out configs come in only with
`--include-heldout`; naming one by id still works, as a deliberate act.
