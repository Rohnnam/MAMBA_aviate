# STATUS
Current phase: P6
Phase start date: 2026-11-08
Time box (days): 8    Days used: 2

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P6.1 | DONE | 40453c9 | F1 (time shortcut) trained, run F1_ds02_s0, VAL RMSE 9.444. Code and DEC-50: this commit. Run records: the lock commit. |
| P6.2 | DONE | 40453c9 | F2 (context only) trained, run F2_ds02_s0, VAL RMSE 22.082. Code and DEC-50: this commit. Run records: the lock commit. |
| P6.3 | DONE | a1b56cb | audit/extract.py (DEC-51). |
| P6.4 | DONE | b3f4235 | Nine models extracted, docs/results/PB0.md, hash list of the 9 representation files. |
| P6.5 | DONE | 90bd02e | audit/probes.py (DEC-52). |
| P6.6 | DONE | 90bd02e | Standardization on dev units, LOUO penalty. |
| P6.7 | DONE | 90bd02e | audit/targets.py, scripts/build_p6_wsummaries.py (AMD-8). |
| P6.8 | DONE | 90bd02e | audit/controls.py, permutation null. |
| P6.9 | DONE | 1a61843 | audit/synthetic.py (code 90bd02e), run: S1 to S4 and G6.2 in docs/results/PB_checks.md. |
| P6.10 | DONE | 453c9ba | Table PB1 (docs/results/PB1.md). Code 440ed63. |
| P6.11 | DONE | e4274cd | Causal check (docs/results/PB2.md). |
| P6.12 | DONE | e4274cd | Within and between variance (docs/results/PB3.md). |
| P6.13 | DONE | 453c9ba | Rule C1 = FALSE (docs/results/PB4.md). |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G6.1 | GATE | PASS | 0 | S1 to S4 (AMD-7), docs/results/PB_checks.md |
| G6.2 | GATE | PASS | 0 | linear R2 0.9877, noise -0.0286 |
| G6.3 | GATE | PASS | 0 | 9 of 9 model files, FstarN_ds02_s0..2 A0N_ds02_s0..2 C1_ds02_s0 F1_ds02_s0 F2_ds02_s0 |
| G6.4 | GATE | PASS | 0 | asserts in audit/probes.py and audit/targets.py |
| R6.1 | RECORD | Table PB1, docs/results/PB1.md and PB1.json | 0 | |
| R6.2 | RECORD | docs/results/PB2.md: slope per sigma HPT_eff_mod 6.318, LPT_eff_mod 0.08095, LPT_flow_mod 0.5059 | 0 | |
| R6.3 | RECORD | docs/results/PB3.md: within-flight 0.6609, between-flight 0.3391 | 0 | |
| R6.4 | RECORD | Rule C1 = FALSE (3 EVAL units), FALSE (unit 11 only); docs/results/PB4.md | 0 | |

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
