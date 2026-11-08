# STATUS
Current phase: P5
Phase start date: 2026-10-21
Time box (days): 10    Days used: 19 (calendar days since 2026-10-21; DEC-41)

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P5.1 | DONE | 3693d14 | stage 1: A3x_d64_w128_m1_lr1e-3_dev0_s0 selected by Rule S (DEC-39) |
| P5.2 | DONE | c2be3fe | stage 2: A3x_d64_w512_m1_lr1e-3_dev0_s0 selected by Rule S (DEC-40) |
| P5.3 | DONE | c2be3fe | stage 3: A3x_d64_w512_m1_lr1e-3_dev0_s0 selected by Rule S (DEC-42) |
| P5.4 | DONE | c1454e5 | ablation on DEV folds 0 and 1: A1, A1p (and A2, A3 on fold 0) (DEC-44, DEC-45) |
| P5.5 | DONE |  | Rule I (DEC-46): SWA REMOVE, phase-delta REMOVE, F* = A1x_d64_m1; configs/model_fstar.yaml |
| P5.6 | DONE | c1454e5 | stage 5: F* seed 0 on DEV folds 2 and 3 (DEC-44, DEC-46); in Table E1 |
| P5.7 | DONE | c1454e5 | stage 6: F* seeds 1 and 2 on DEV fold 0; A0 seeds removed (DEC-43); in Table E1 |
| P5.8 | TODO |  | removed by DEC-43 (reduction 2) |
| P5.9 | DONE | 852ce30 | train/train_ncmapss.py: RUL regression, MSE on raw Y, early stop on VAL RMSE (DEC-47) |
| P5.10 | DONE | 852ce30 | models/ncmapss_models.py: F*-N (F* architecture, W to context stack, X_s to health stack) and A0-N (DEC-47) |
| P5.11 | DONE | 852ce30 | 6 N-CMAPSS runs complete; Table E2 in docs/results/E2.md |
| P5.12 | DONE | 1f12737 | train/p5_e3.py: latency, state bytes, peak memory vs the transformer of D23; docs/results/E3.md (DEC-48) |
| P5.13 | DONE | 1f12737 | scripts/select_p5.py (name: DEC-38) applies Rule S and Rule I; train/p5_checks.py G5.2 compares it with docs/decisions.md |
| P5.14 | DONE | 1f12737 | docs/results/E1.md, E2.md, E3.md (DEC-48) |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G5.1 | GATE | PASS | 0 | 27 of 27 runs complete (DEC-44 to DEC-47) |
| G5.2 | GATE | PASS | 0 | select_p5.py again = saved output = DEC-39, DEC-40, DEC-42, DEC-46 |
| G5.3 | GATE | PASS | 0 | 10 DEV flights, worst rel. error 2.5e-05, A1x_d64_m1_lr1e-3_dev0_s0 |
| G5.4 | GATE | PASS | 0 | 6 runs saved the check; re-checked on the model file and a TRAIN batch |
| R5.1 | RECORD | value | 0 | docs/results/E1.md |
| R5.2 | RECORD | value | 0 | reduced by DEC-44: in docs/results/E1.md |
| R5.3 | RECORD | not produced | 0 | removed by DEC-43 (reduction 2) |
| R5.4 | RECORD | value | 0 | docs/results/E2.md |
| R5.5 | RECORD | value | 0 | docs/results/E3.md |

## Fallbacks applied
- none

## Blockers
- none. Time box of P5 is over: the user said to continue on 2026-11-06 (DEC-41). Compute budget: the projection is above GPU_BUDGET_HOURS even after reductions 1 and 2, reduction 3 not applied (DEC-43). Plan changes of the user on 2026-11-08: ablation on 2 folds, fewer seed runs (DEC-44). Phase-delta tested as A1p, P8 controls on 2 folds, P10 with seed 0 only (DEC-45). Rule I result: F* = A1x_d64_m1 (DEC-46).

## Backlog lines added this session
- 0

## Earlier phases
- P3 is locked (tag lock-P3, record `locks/P3.md`). The P3 task table is in the git history before the lock commit.
- P4 is locked (tag lock-P4, record `locks/P4.md`). The P4 task table is in the git history before the lock commit.
