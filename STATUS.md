# STATUS
Current phase: P7
Phase start date: 2026-11-09
Time box (days): 5    Days used: 2

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P7.1 | DONE | d60c81f | audit/erasure.py with the GRL variant (DEC-55). Code and DEC-55: this commit. |
| P7.2 | DONE | f5152ac | Five GRL runs, GRL_l0.01_ds02_s0 to GRL_l3_ds02_s0, seed 0. Run records: the lock commit. |
| P7.3 | DONE | f5152ac | F4_ds02_s0 (GRL lambda 10). Own-head EVAL RMSE 20.28 against 20.46 for the constant predictor: it did not learn the RUL. Run records: the lock commit. |
| P7.4 | DONE | 3c5e3a9 | LEACE row of Table ER1: eraser fit on dev R of F*-N seed 0, Z = the 6 W summaries (AMD-9, Fc dropped). Eraser code: DEC-55. |
| P7.5 | DONE | f5152ac | REGN_ds02_s0 (regime normalization, 6 clusters). Run records: the lock commit. |
| P7.6 | DONE | 3c5e3a9 | R2_W, R2_theta_tilde, RUL probe RMSE and own-head RMSE of each variant, docs/results/ER1.md. |
| P7.7 | DONE | 3c5e3a9 | CR for 8 of 8 variants. CE undefined for 8 of 8 (AMD-10). |
| P7.8 | DONE | 3c5e3a9 | R2_theta_tilde of F*-N seed 0 is -0.283 (p 0.005). CE is undefined because it is <= 0 (AMD-10); PLAN P7.8 alone would not have made it undefined. |
| P7.9 | DONE | 3c5e3a9 | Table ER1 (docs/results/ER1.md, ER1.json) and the plot R7.2 (docs/results/ER1_plot.svg). |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G7.1 | GATE | PASS | 0 | largest relative error 0.00e+00, docs/results/P7_checks.json |
| G7.2 | GATE | PASS | 0 | largest in-sample R2 after the erasure 2.64e-05 (limit 0.01) |
| G7.3 | GATE | PASS | 0 | 7 of 7 runs complete, GRL_l0.01_ds02_s0, GRL_l0.1_ds02_s0, GRL_l0.3_ds02_s0, GRL_l1_ds02_s0, GRL_l3_ds02_s0, F4_ds02_s0, REGN_ds02_s0 |
| R7.1 | RECORD | Table ER1, docs/results/ER1.md and ER1.json | 0 | |
| R7.2 | RECORD | Plot docs/results/ER1_plot.svg. Claim 2 as written: NOT SUPPORTED (0 of 8 variants with CR and CE defined) | 0 | |

## Fallbacks applied
- none

## Blockers
- none

## Backlog lines added this session
- 0

## Earlier phases
- P3 is locked (tag lock-P3, record `locks/P3.md`). The P3 task table is in the git history before the lock commit.
- P4 is locked (tag lock-P4, record `locks/P4.md`). The P4 task table is in the git history before the lock commit.
- P5 is locked (tag lock-P5, record `locks/P5.md`). The P5 task table is in the git history before the lock commit.
- P6 is locked (tag lock-P6, record `locks/P6.md`). The P6 task table is in the git history before the lock commit.
