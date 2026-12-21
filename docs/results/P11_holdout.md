# P11.1: the HOLDOUT evaluation of the final models (DEC-88)

Made by `python scripts/p11_holdout.py` on 2026-12-21T11:15:16Z (device cuda). One seed (AMD-3) and no spread. The HOLDOUT is one group (the predefined fold), so there is no per-group coverage and the average over groups is the flight-level number. The Wilson interval treats the flights as independent; flights of one aircraft need not be, and the dataset has no aircraft ID. The conformal quantiles were calibrated on the out-of-fold probabilities of the four fold models, not on the final model; this table is the first measurement of how far they carry over. The DEV rows are other models (four fold models, out-of-fold) and are shown for orientation only. Nothing here was chosen after a number was seen (R7, R8).

## 1. Data

2290 flights (1123 before-flights, 1167 after-flights; 19 issue classes among the before-flights; 2288 flights with a profile for the matched pairs). Flight ids sha256 55400c80bf4120e913727a0168ff5928877e3301e91ea61f7352dc01d1693df4.

## 2. E1: F* and A0 on the flights (fp32 pass; bf16 pass below it)

| Model | Pass | AUROC | Balanced accuracy | F1 at 0.5 | Issue macro-F1 | Issue accuracy |
|---|---|---|---|---|---|---|
| F* | fp32 | 0.8413 | 0.7653 | 0.7591 | 0.3602 | 0.4773 |
| F* | bf16 | 0.8413 | 0.7662 | 0.7604 | 0.3573 | 0.4746 |
| A0 | fp32 | 0.8304 | 0.7633 | 0.7600 | 0.4155 | 0.5138 |
| A0 | bf16 | 0.8305 | 0.7642 | 0.7606 | 0.4130 | 0.5138 |

F* minus A0 (fp32): AUROC 0.0109, balanced accuracy 0.0019, F1 -0.0009, issue macro-F1 -0.0554, issue accuracy -0.0365. The flag of F* changes for 4 flights between fp32 and bf16.

Reference, DEV out-of-fold F* (docs/results/P8_clean.json), four folds: AUROC 0.8111 to 0.8611, balanced accuracy 0.7384 to 0.7779.

## 3. Conformal sets (frozen quantiles of grounding/calibration.json)

Target coverage 0.90.

| Set | n | Quantile | Coverage | Wilson 95% | Mean size | Empty | One class | DEV leave-one-fold-out coverage |
|---|---|---|---|---|---|---|---|---|
| Flag (LAC, all flights) | 2290 | 0.8680 | 0.9314 | 0.9204 to 0.9411 | 1.460 | 0.0000 | 0.5402 | 0.8993 |
| Issue class (APS, before-flights) | 1123 | 0.9907 | 0.9475 | 0.9328 to 0.9591 | 9.839 of 19 | 0.0000 | 0.0445 | 0.8960 |

Flag sets with both classes: 0.4598. Flag coverage on before-flights 0.9359 (n 1123), on after-flights 0.9272 (n 1167).

Issue-class coverage by class (class: n, coverage): 1: 24, 0.875; 2: 28, 0.929; 3: 20, 0.900; 4: 35, 0.943; 5: 18, 0.889; 6: 18, 0.889; 7: 25, 0.840; 8: 14, 0.929; 9: 19, 1.000; 10: 414, 0.971; 11: 57, 0.930; 12: 14, 1.000; 13: 13, 0.923; 14: 206, 0.971; 15: 67, 0.896; 16: 58, 0.983; 17: 11, 0.818; 18: 42, 0.929; 19: 40, 0.875.

## 4. Clean audit of F* (DEC-65, the locked thresholds)

| Audit rows | Before | z | R_eff | Loudness | Matched-pair drop | m median (q25 to q75) | Class audit | Status |
|---|---|---|---|---|---|---|---|---|
| 2288 | 1121 | 219.50 | 18.953 | 0.161262 | -0.0269 | 0.8277 (0.8021 to 0.8471) | PASS | VALIDATED |

Status counts of the flights (VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE):

| Group | HOLDOUT | DEV (four fold models) |
|---|---|---|
| all flights | 2235 / 3 / 52 of 2290 | 8726 / 3 / 427 of 9156 |
| before-flights | 1091 / 3 / 29 of 1123 | 4238 / 0 / 241 of 4479 |
| after-flights | 1144 / 0 / 23 of 1167 | 4488 / 3 / 186 of 4677 |
| flagged (p >= 0.5) | 1072 / 3 / 31 of 1106 | 4155 / 2 / 249 of 4406 |
| not flagged | 1163 / 0 / 21 of 1184 | 4571 / 1 / 178 of 4750 |

Monitoring share m over the before-flights: median 0.8277, quartiles 0.8023 to 0.8472; 0 of 1123 undefined; completeness within 0.05 for 1.000 of the flights where it is defined.

Issue-class audits (class, before-flights among the audit rows, class audit, status):

| Class | Before (audit rows) | z | R_eff | Matched-pair drop | m median | Class audit | Status |
|---|---|---|---|---|---|---|---|
| 1 | 24 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 2 | 28 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 3 | 20 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 4 | 35 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 5 | 18 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 6 | 18 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 7 | 25 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 8 | 14 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 9 | 19 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 10 | 414 | 107.95 | 18.291 | -0.0613 | 0.8249 | PASS | VALIDATED |
| 11 | 56 | 14.62 | 19.020 | -0.0016 | 0.8392 | PASS | VALIDATED |
| 12 | 14 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 13 | 13 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 14 | 205 | 93.68 | 18.822 | -0.0106 | 0.8277 | PASS | VALIDATED |
| 15 | 67 | 21.61 | 18.719 | 0.0232 | 0.8233 | FAIL | CONTEXT-DRIVEN |
| 16 | 58 | 46.71 | 18.827 | -0.1002 | 0.8380 | PASS | VALIDATED |
| 17 | 11 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 18 | 42 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |
| 19 | 40 | not run | | | | INCONCLUSIVE | INCONCLUSIVE |

Settings: seed 0, integrated gradients gauss_legendre with 64 nodes, baseline 0. Files: script_sha256 ff495ca4b393, weights_fstar_sha256 66d583e7745c, weights_a0_sha256 2ac930398aa9, manifest_sha256 dd1e035a3649, stats_sha256 6989375817b5, thresholds_sha256 5efb2531c8b8, calibration_sha256 f0e252336652, splits_sha256 eea15bf10ff3.
