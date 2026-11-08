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
| P5.4 | IN_PROGRESS | 8247a70 | ablation: A1 and A1p on DEV folds 0 and 1 (DEC-45); SWA fails Rule I on fold 0, A2 and A3 fold 1 do not run |
| P5.5 | TODO |  | Rule I (DEC-45): SWA by the existing A2 runs, phase-delta as A1p against A1: select_p5.py --stage 4 |
| P5.6 | TODO |  | changed by DEC-44: stage 5, F* seed 0 on DEV folds 2 and 3 |
| P5.7 | TODO |  | changed by DEC-44: stage 6, F* seeds 1 and 2 on DEV fold 0; A0 seeds removed (DEC-43) |
| P5.8 | TODO |  | removed by DEC-43 (reduction 2) |
| P5.9 | TODO | | |
| P5.10 | TODO | | |
| P5.11 | TODO | | |
| P5.12 | TODO | | |
| P5.13 | TODO | | |
| P5.14 | TODO | | |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G5.1 | GATE | not run | 0 | |
| G5.2 | GATE | not run | 0 | |
| G5.3 | GATE | not run | 0 | |
| G5.4 | GATE | not run | 0 | |
| R5.1 | RECORD | not run | 0 | |
| R5.2 | RECORD | not run | 0 | |
| R5.3 | RECORD | not run | 0 | |
| R5.4 | RECORD | not run | 0 | |
| R5.5 | RECORD | not run | 0 | |

## Fallbacks applied
- none

## Blockers
- none. Time box of P5 is over: the user said to continue on 2026-11-06 (DEC-41). Compute budget: the projection is above GPU_BUDGET_HOURS even after reductions 1 and 2, reduction 3 not applied (DEC-43). Plan changes of the user on 2026-11-08: ablation on 2 folds, fewer seed runs (DEC-44). Phase-delta tested as A1p, P8 controls on 2 folds, P10 with seed 0 only (DEC-45).

## Backlog lines added this session
- 0

## Earlier phases
- P3 is locked (tag lock-P3, record `locks/P3.md`). The P3 task table is in the git history before the lock commit.
- P4 is locked (tag lock-P4, record `locks/P4.md`). The P4 task table is in the git history before the lock commit.
