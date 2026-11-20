# Lock P8b
Tag: lock-P8b
Commit: e872ee3ec4a673c276144cac9914a5b4bc47ebf8 (tested commit. The tag is on the lock commit that follows it.)
Date: 2026-11-20

## Locked paths
- audit/p8e_au1.py
- audit/p8e_checks.py
- audit/p8e_core.py
- audit/run_clean.py
- docs/decisions_P8b_frozen.md
- docs/results/AU1.md
- docs/results/P8E_checks.json
- docs/results/P8_clean.json
- docs/results/P8_flight_status.csv
- docs/results/P8b_caches.sha256
- scripts/run_p8e.sh
- tests/p8e_rig.py
- tests/test_p8b_lock.py
- tests/test_p8e_au1.py
- tests/test_p8e_core.py
- tests/test_p8e_dec65.py
- tests/test_p8e_dec66.py
- tests/test_p8e_guard.py
- tests/test_p8e_run.py
- tests/test_p8e_runscript.py

## GATE checks
| Check | Result | Fix attempts |
|---|---|---|
| G8.7 | PASS (audit.run_clean stops with exit 2 in 7 of 7 unit cases when the thresholds file is not locked; docs/results/P8E_checks.json) | 0 |

## RECORD checks
| Check | Value | Run IDs |
|---|---|---|
| R8.3 | docs/results/AU1.md (Table AU1), P8_clean.json, P8_flight_status.csv: binary-task audit VALIDATED in 4 of 4 folds; class audits run 17 of 76, PASS 15, FAIL 2; flights VALIDATED 8726, CONTEXT-DRIVEN 3, INCONCLUSIVE 427 | A1x_d64_m1_lr1e-3_dev0_s0, A1x_d64_m1_lr1e-3_dev1_s0, A1x_d64_m1_lr1e-3_dev2_s0, A1x_d64_m1_lr1e-3_dev3_s0 |

## Fallbacks applied
- none (no fallback of P8b exists in the PLAN).

## Decision records added
- DEC-65, DEC-66, DEC-67

## Notes
- Days used of the 12 day time box of P8: 11 (2026-11-10 to 2026-11-20). P8 is complete; P9 follows on the user's go.
- Thresholds frozen in lock-P8a and used unchanged: Z_STAR 2560, REFF_STAR 5, LOUD_STAR 0.001953125, DELTA_STAR 0.02, TAU_STAR 0.7. Nothing is recalibrated from the clean numbers (DEC-65 m, DEC-67 f).
- Clean audit of the F* out-of-fold data (R8.3, docs/results/AU1.md): the binary-task audit is VALIDATED in 4 of 4 folds (z 70.15 to 192.63, median m 0.804 to 0.848). Class audits run: 17 of 76 class-fold cells, PASS 15, FAIL 2 (class 14 fold 1, class 15 fold 2); the others are INCONCLUSIVE at step 1. Status of the 9156 DEV flights: VALIDATED 8726, CONTEXT-DRIVEN 3, INCONCLUSIVE 427. A PASS means no large shortcut is visible, not that there is none (DEC-67 b).
- R8.2 as shown in AU1: AUROC mean over DEV folds 0 and 1: operational-only 0.5581, monitoring-only 0.8276, F* 0.8290. AU1 section 1 says the record has no balanced accuracy for the control runs; that sentence is wrong and is corrected in DEC-67 (c). AU1.md is not edited.
- The leakage gap of F* was not measured (R5.3 not produced, DEC-43). The identity probe is not available (group key = predefined fold). The matched pairs are not aircraft pairs.
- Hash lists: docs/results/P8b_caches.sha256 lists the 3 DTW tables of DEV folds 1 to 3 and the 4 integrated-gradient caches (not in git; check with `sha256sum -c`). The lists of the P8a lock still hold: docs/results/P8a_weights.sha256, docs/results/P8a_run_binaries.sha256, docs/results/P8a_inputs.sha256.
- docs/decisions_P8b_frozen.md (DEC-01 to DEC-67) is locked with tests/test_p8b_lock.py. docs/decisions.md is not a locked path; new records start at DEC-68. No earlier test or code file changed at this lock.
- Full test run at the lock: 2291 passed, 1 skipped, 44 warnings in 326.36s (0:05:26)
- Do not run, after the lock: bash scripts/run_p8e.sh, python -m audit.run_clean without --check-inputs, python -m audit.p8e_checks, and the list of DEC-64 (h) (DEC-67 g). Allowed: python -m audit.run_clean --check-lock, --check-inputs, --estimate and `sha256sum -c` on the hash lists. The lists of the P5, P6 and P7 locks still hold.
- P9 needs lock-P8b. P9.3 and P9.4 are user tasks (PLAN P9). README carry-forwards for P8b are in DEC-67 (h) and, for P8a, DEC-64 (i).
- Details: `docs/decisions.md` (DEC-65 to DEC-67), `docs/results/AU1.md`.
- The P8E commits: set-up 8be4bf4, fix 1 ad9943a, records 02b56ae.

