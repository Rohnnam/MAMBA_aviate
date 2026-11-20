# STATUS
Current phase: P8
Phase start date: 2026-11-10
Time box (days): 12    Days used: 11

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P8.1 | DONE | 04a4c17 | Out-of-fold file of the four F* fold models, reproduction check passed (docs/results/P8_oof.json). |
| P8.2 | DONE | da7b343 | Operational-only control, DEV folds 0 and 1 (DEC-45 item 3, DEC-61). |
| P8.3 | DONE | da7b343 | Monitoring-only control, DEV folds 0 and 1 (DEC-45 item 3, DEC-61). |
| P8.4 | DONE | 0076794 | audit/matched_pairs.py. Matched pairs are not aircraft pairs (group key = predefined fold). |
| P8.5 | DONE | 0076794 | audit/excess_overlap.py and audit/preconditions.py. |
| P8.6 | DONE | 5831286 | audit/attribution.py. Integrated gradients with Gauss-Legendre 64 nodes (DEC-60), G8.4 PASS. |
| P8.7 | DONE | 5831286 | m, the share of attribution on monitoring and mixed channels. |
| P8.8 | DONE | 0076794 | audit/status.py, Table P8-A. |
| P8.9 | DONE | 76cd342 | Seven suite runs F5a, F5b, F5c, F6, F7a, F7b, F7c (DEC-62). |
| P8.10 | DONE | 76cd342 | Removal tests, 7 of 7 reliant. |
| P8.11 | DONE | 76cd342 | Instance statistics, docs/results/P8_instances.json. |
| P8.12 | DONE | 89d638b | scripts/calibrate.py, two calibrations (DEC-63): as written (score 0) and on widened grids. |
| P8.13 | DONE | 89d638b | configs/audit_thresholds.yaml from the widened calibration. |
| P8.14 | DONE | lock-P8a | Lock of P8a (DEC-64). locks/P8a.md, locks/P8a.sha256. |
| P8.15 | DONE | 8be4bf4, ad9943a | audit/run_clean.py with the lock guard (G8.7). Fix 1 reads the F* weight hashes from P8a_weights.sha256 and adds the read-only --check-inputs (DEC-66). |
| P8.16 | DONE | 02b56ae | Clean audit of the F* out-of-fold data: per fold primary, pooled secondary (DEC-65). |
| P8.17 | DONE | 02b56ae | Identity probe: not available (group key = predefined fold). |
| P8.18 | DONE | 02b56ae | Table AU1, docs/results/AU1.md (R8.3). |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G8.1 | GATE | PASS | 0 | synthetic matched pairs, docs/results/P8A_checks.json |
| G8.2 | GATE | PASS | 0 | excess overlap on synthetic data |
| G8.3 | GATE | PASS | 0 | R_eff on a synthetic covariance |
| G8.4 | GATE | PASS (Gauss-Legendre 64 nodes, max relative error 0.016542864767717318) | 1 of FIX_ATTEMPTS_MAX | 20 flights of DEV fold 0 VAL; the midpoint rule failed first (FB8.2 used, DEC-60) |
| G8.5 | GATE | PASS | 0 | 4 control runs and 7 suite runs complete, 7 removal tests written |
| G8.6 | GATE | PASS | 0 | calibrate.py output equals configs/audit_thresholds.yaml (both calibrations) |
| G8.7 | GATE | PASS (7 of 7 unit cases) | 0 | docs/results/P8E_checks.json |
| R8.1 | RECORD | widened grids: recall 2 of 4, false alarms 0 of 3, 3 of 7 INCONCLUSIVE; as written: score 0 | 0 | docs/results/R8_1.md |
| R8.2 | RECORD | AUROC of the control models, docs/results/P8B_controls.json | 0 |  |
| R8.3 | RECORD | docs/results/AU1.md: binary-task audit VALIDATED in 4 of 4 folds; class audits run 17 of 76, PASS 15, FAIL 2; flights VALIDATED 8726, CONTEXT-DRIVEN 3, INCONCLUSIVE 427 | 0 | the four F* fold runs |

## Fallbacks applied
- FB8.2 (G8.4 with IG_STEPS_FALLBACK, midpoint rule) was used and failed; the user approved the Gauss-Legendre rule (DEC-60), which passed.
- Plan changes approved by the user: DEC-60 (integration rule), DEC-63 (z and loudness grids widened after the statistics were known).

## Blockers
- none

## Backlog lines added this session
- 0

## Earlier phases
- P3 is locked (tag lock-P3, record `locks/P3.md`). The P3 task table is in the git history before the lock commit.
- P4 is locked (tag lock-P4, record `locks/P4.md`). The P4 task table is in the git history before the lock commit.
- P5 is locked (tag lock-P5, record `locks/P5.md`). The P5 task table is in the git history before the lock commit.
- P6 is locked (tag lock-P6, record `locks/P6.md`). The P6 task table is in the git history before the lock commit.
- P7 is locked (tag lock-P7, record `locks/P7.md`). The P7 task table is in the git history before the lock commit.
