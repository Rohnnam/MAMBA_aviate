# AU1: clean audit of the F* out-of-fold data (R8.3, DEC-65)

Made by `python -m audit.run_clean`. Read DEC-65 before reading a number here. No threshold, statistic, class list or grouping was chosen after these numbers were seen.

## Thresholds and settings (locked in lock-P8a)

Z_STAR 2560, REFF_STAR 5, LOUD_STAR 0.001953125, DELTA_STAR 0.02, TAU_STAR 0.7; MIN_CLASS_FLIGHTS 50, ATTR_BAND 0.05. Thresholds file sha256 5efb2531c8b871aba8f6bc1438d588a2a1a0170cd80b295178e24fe6b09ffc79, listed in locks/P8a.sha256.

Integrated gradients: gauss_legendre, 64 nodes, baseline 0, fp32. The R and the probabilities are the fp32 pass of runs/P8_oof (P8.1).

## 1. Context rows

Leakage gap (from P3; F* was not measured):

- A0: RANDOM 0.8220 minus DEV 0.8120 = +0.0100 AUROC (R3.2, Table B1, mean over 4 folds).
- InceptionTime: RANDOM 0.8200 minus DEV 0.8067 = +0.0132 AUROC (R3.2, Table B1, mean over 4 folds).
- F*: not measured (R5.3 was not produced; the F* RANDOM leakage runs were removed by DEC-43).
- Check against docs/results/B1.md: all four AUROC spellings (0.8120, 0.8220, 0.8067, 0.8200) are in the file. The gaps are as in the phase 3 status record of the build (not in this tree) and are not recomputed here.

Confound ceiling and monitoring-only model:

- Operational-only AUROC (the confound ceiling, R8.2): mean 0.5581, sd 0.0036 over 2 folds (fold 0: 0.5556, fold 1: 0.5606).
- Monitoring-only AUROC (R8.2): mean 0.8276, sd 0.0199 over 2 folds (fold 0: 0.8136, fold 1: 0.8417).
- F* on the same folds: mean 0.8290, sd 0.0251 (fold 0: 0.8113, fold 1: 0.8467).
- These are AUROC on the VAL parts (development numbers, one seed; VAL also picks the best epoch). The record has no balanced accuracy for the control runs.

## 2. Binary-task class audit, per fold (primary)

Status order in the last counts: VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE. m is the median of the per-flight monitoring share over the before-flights, with the quartiles; the column before it counts flights with an undefined m.

| Fold | Flights | Before | AUROC | BA | z | R_eff | Loudness | Matched-pair drop | m undefined | m median (q25 to q75) | Class audit | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2289 | 1166 | 0.8111 | 0.7384 | 173.70 | 17.15 | 0.1909 | -0.0261 (583 pairs) | 0 | 0.848 (0.824 to 0.868) | PASS (step 5) | VALIDATED |
| 1 | 2289 | 1127 | 0.8466 | 0.7627 | 157.91 | 19.70 | 0.1629 | -0.0010 (563 pairs) | 0 | 0.831 (0.805 to 0.851) | PASS (step 5) | VALIDATED |
| 2 | 2289 | 1097 | 0.8366 | 0.7588 | 70.15 | 15.48 | 0.1336 | -0.0019 (549 pairs) | 0 | 0.804 (0.779 to 0.823) | PASS (step 5) | VALIDATED |
| 3 | 2289 | 1089 | 0.8611 | 0.7779 | 192.63 | 21.74 | 0.1817 | -0.0152 (545 pairs) | 0 | 0.804 (0.781 to 0.829) | PASS (step 5) | VALIDATED |

Folds by status (VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE): 4 / 0 / 0 of 4. No combined verdict over the folds is defined.

## 3. Issue-class audits, per fold (primary)

A class is audited against all after-flights of its fold when it has at least MIN_CLASS_FLIGHTS before-flights among the audit rows; otherwise it is INCONCLUSIVE at step 1 and "not run". The matched-pair drop column shows the number of pairs in brackets.

| Class | Fold | Before (all) | Before (audit rows) | z | R_eff | Loudness | Matched-pair drop | m median | m undefined | Class audit | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 28 | 28 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 1 | 1 | 32 | 32 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 1 | 2 | 30 | 30 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 1 | 3 | 30 | 30 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 2 | 0 | 25 | 25 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 2 | 1 | 30 | 30 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 2 | 2 | 27 | 27 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 2 | 3 | 33 | 33 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 3 | 0 | 22 | 22 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 3 | 1 | 25 | 25 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 3 | 2 | 23 | 23 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 3 | 3 | 18 | 18 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 4 | 0 | 28 | 28 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 4 | 1 | 41 | 41 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 4 | 2 | 29 | 29 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 4 | 3 | 28 | 28 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 5 | 0 | 20 | 20 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 5 | 1 | 16 | 16 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 5 | 2 | 19 | 19 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 5 | 3 | 20 | 20 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 6 | 0 | 21 | 21 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 6 | 1 | 14 | 14 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 6 | 2 | 13 | 13 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 6 | 3 | 14 | 14 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 7 | 0 | 29 | 29 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 7 | 1 | 33 | 33 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 7 | 2 | 29 | 29 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 7 | 3 | 25 | 25 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 8 | 0 | 16 | 16 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 8 | 1 | 19 | 19 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 8 | 2 | 12 | 12 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 8 | 3 | 15 | 15 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 9 | 0 | 20 | 20 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 9 | 1 | 18 | 18 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 9 | 2 | 20 | 20 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 9 | 3 | 17 | 17 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 10 | 0 | 445 | 445 | 112.12 | 16.37 | 0.1913 | -0.0284 (223) | 0.850 | 0 | PASS (step 5) | VALIDATED |
| 10 | 1 | 420 | 420 | 113.08 | 19.00 | 0.2282 | -0.0091 (210) | 0.830 | 0 | PASS (step 5) | VALIDATED |
| 10 | 2 | 415 | 415 | 29.94 | 14.70 | 0.2142 | -0.0069 (208) | 0.804 | 0 | PASS (step 5) | VALIDATED |
| 10 | 3 | 404 | 404 | 163.10 | 21.21 | 0.2150 | -0.0145 (202) | 0.806 | 0 | PASS (step 5) | VALIDATED |
| 11 | 0 | 54 | 54 | 8.05 | 16.85 | 0.4197 | -0.0097 (27) | 0.843 | 0 | PASS (step 5) | VALIDATED |
| 11 | 1 | 59 | 59 | 54.29 | 19.93 | 0.2528 | +0.0181 (30) | 0.821 | 0 | PASS (step 5) | VALIDATED |
| 11 | 2 | 48 | 48 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 11 | 3 | 51 | 51 | 57.37 | 21.75 | 0.4237 | -0.0267 (26) | 0.802 | 0 | PASS (step 5) | VALIDATED |
| 12 | 0 | 18 | 18 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 12 | 1 | 14 | 14 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 12 | 2 | 15 | 15 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 12 | 3 | 14 | 14 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 13 | 0 | 23 | 23 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 13 | 1 | 12 | 12 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 13 | 2 | 12 | 12 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 13 | 3 | 15 | 15 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 14 | 0 | 207 | 207 | 64.28 | 16.69 | 0.3033 | +0.0051 (104) | 0.845 | 0 | PASS (step 5) | VALIDATED |
| 14 | 1 | 196 | 195 | 104.04 | 19.82 | 0.2155 | +0.0483 (98) | 0.832 | 0 | FAIL (step 2) | CONTEXT-DRIVEN |
| 14 | 2 | 212 | 212 | 52.56 | 15.50 | 0.2028 | -0.0022 (106) | 0.803 | 0 | PASS (step 5) | VALIDATED |
| 14 | 3 | 203 | 203 | 81.41 | 21.41 | 0.4718 | -0.0212 (102) | 0.805 | 0 | PASS (step 5) | VALIDATED |
| 15 | 0 | 61 | 61 | 40.23 | 16.71 | 0.2490 | -0.0283 (31) | 0.855 | 0 | PASS (step 5) | VALIDATED |
| 15 | 1 | 59 | 59 | 53.35 | 19.90 | 0.2241 | -0.0325 (30) | 0.830 | 0 | PASS (step 5) | VALIDATED |
| 15 | 2 | 56 | 56 | 20.87 | 15.95 | 0.2613 | +0.0369 (28) | 0.802 | 0 | FAIL (step 2) | CONTEXT-DRIVEN |
| 15 | 3 | 61 | 61 | 37.91 | 21.68 | 0.3869 | -0.0325 (31) | 0.810 | 0 | PASS (step 5) | VALIDATED |
| 16 | 0 | 49 | 49 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 16 | 1 | 50 | 50 | 19.10 | 19.93 | 0.5609 | -0.0112 (25) | 0.838 | 0 | PASS (step 5) | VALIDATED |
| 16 | 2 | 44 | 44 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 16 | 3 | 53 | 53 | 29.24 | 21.82 | 0.4401 | -0.0056 (27) | 0.801 | 0 | PASS (step 5) | VALIDATED |
| 17 | 0 | 13 | 13 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 17 | 1 | 10 | 10 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 17 | 2 | 14 | 14 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 17 | 3 | 7 | 7 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 18 | 0 | 45 | 45 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 18 | 1 | 41 | 41 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 18 | 2 | 36 | 36 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 18 | 3 | 47 | 47 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 19 | 0 | 42 | 42 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 19 | 1 | 38 | 38 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 19 | 2 | 43 | 43 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |
| 19 | 3 | 34 | 34 | not run | | | | | | INCONCLUSIVE (step 1) | INCONCLUSIVE |

Folds by status per class (VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE):

| Class | Folds with the class | Folds audited | VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE |
|---|---|---|---|
| 1 | 4 | 0 | 0 / 0 / 4 |
| 2 | 4 | 0 | 0 / 0 / 4 |
| 3 | 4 | 0 | 0 / 0 / 4 |
| 4 | 4 | 0 | 0 / 0 / 4 |
| 5 | 4 | 0 | 0 / 0 / 4 |
| 6 | 4 | 0 | 0 / 0 / 4 |
| 7 | 4 | 0 | 0 / 0 / 4 |
| 8 | 4 | 0 | 0 / 0 / 4 |
| 9 | 4 | 0 | 0 / 0 / 4 |
| 10 | 4 | 4 | 4 / 0 / 0 |
| 11 | 4 | 3 | 3 / 0 / 1 |
| 12 | 4 | 0 | 0 / 0 / 4 |
| 13 | 4 | 0 | 0 / 0 / 4 |
| 14 | 4 | 4 | 3 / 1 / 0 |
| 15 | 4 | 4 | 3 / 1 / 0 |
| 16 | 4 | 2 | 2 / 0 / 2 |
| 17 | 4 | 0 | 0 / 0 / 4 |
| 18 | 4 | 0 | 0 / 0 / 4 |
| 19 | 4 | 0 | 0 / 0 / 4 |

## 4. Pooled over four fold models (secondary; a summary, no rule reads it)

| Audit | Audit rows | Before | z | R_eff | Loudness | Matched-pair drop | m median (q25 to q75) | Class audit | Status |
|---|---|---|---|---|---|---|---|---|---|
| pooled over four fold models | 9154 | 4478 | 310.19 | 22.02 | 0.0758 | -0.0106 (2240 pairs) | 0.822 (0.794 to 0.847) | PASS (step 5) | VALIDATED |

the four models have different R spaces; a summary, not a test of one representation; no rule reads it (DEC-64 e, DEC-65 g).

## 5. Status of each DEV flight

Table P8-A steps 4 to 6 with the flight's own m after the binary-task class audit of its fold. Every one of the DEV flights has a status (docs/results/P8_flight_status.csv).

| Group | Flights | VALIDATED | CONTEXT-DRIVEN | INCONCLUSIVE |
|---|---|---|---|---|
| all | 9156 | 8726 | 3 | 427 |
| fold 0 | 2289 | 2272 | 0 | 17 |
| fold 1 | 2289 | 2202 | 1 | 86 |
| fold 2 | 2289 | 2130 | 1 | 158 |
| fold 3 | 2289 | 2122 | 1 | 166 |
| before-flights | 4479 | 4238 | 0 | 241 |
| after-flights | 4677 | 4488 | 3 | 186 |
| flagged (probability >= 0.5) | 4406 | 4155 | 2 | 249 |
| not flagged | 4750 | 4571 | 1 | 178 |

## 6. Identity probe (P8.17)

Not available. the group key of NGAFID here is 'predefined' (the group is the predefined fold); there is no aircraft ID (DEC-59 b, P8.17).

## 7. How to read this (written before the numbers, DEC-65 l)

- A verdict in this table is the output of the locked procedure (Table P8-A with the thresholds of lock-P8a) on clean flights. There is no ground truth for these flights. It is not an accuracy of the audit.
- The thresholds were fitted in sample on 7 planted instances of 3 kinds. With them the z test and the loudness precondition do not act; the matched-pair drop (against 0.02) and m (against 0.7, band 0.05) do (DEC-64 d, DEC-65 l 2).
- The matched-pair drop is a difference of two balanced accuracies on about half the flights. In the calibration the unplanted-profile instances had drops with a sample sd of 0.0114 (DEC-65 l 3). A pass or a fail at 0.02 can come from sampling. Classes with few before-flights are noisier still; a class verdict that comes from the drop alone is weak evidence.
- A median m close to 0.65 or 0.75 is a fragile call: the cut-offs sat in small gaps between the calibration instances (DEC-65 l 4).
- A matched pair is two similar-looking flights of one VAL part, not two flights of one aircraft (DEC-59 b). The identity probe is not available.
- The four folds are four models with different R spaces, trained on overlapping TRAIN flights, seed 0. The number of folds with a status is a count, not an independent replication. The pooled row mixes R spaces, is a summary, and no rule reads it.
- The status of a flight combines its fold's binary-task class audit with its own m. A validity status is meaningful for a flagged flight; the groupings by label and by flag are shown for that reason.
- Nothing here is rerun to get another verdict (R7), and nothing is recalibrated from it (DEC-65 m).
