# ER1: collateral erasure on N-CMAPSS DS02 (R7.1) and the plot R7.2

Written by `python -m audit.er1` (DEC-57; DEC-55 a, b, d, g). RECORD values. Nothing here was changed to get a result (R15). Ridge probe on the 6 dev units (LOUO penalty) fit again on the dev R of each row, scored on the EVAL cycles of the tap R. N_PERM 200. A cell is `R2 (p)`; **bold** = p < 0.05.

How to read this table:

- Fc was not erased because the dev units have one flight class. ER1 says something about erasing the flight profile as the 6 W summaries describe it, not about erasing flight class.
- N-CMAPSS is simulated data. The models were trained only on the downloaded files.
- Every row is one seed. The GRL, F4 and REGN rows differ from F*-N seed 0 by the loss or the inputs AND by training noise. The F*-N seeds 1 and 2 show how much two other seeds move the same numbers; the comparison is crude (two seeds).
- R2 is computed around the mean of the EVAL rows it is scored on and has no lower bound. A representation with no signal scores clearly below 0, and the null median next to each R2 shows where "no signal" sits (F*-N seed 0: R2_theta_tilde -0.283, null median -0.865). CR and CE can be above 1.
- p-values are per cell and not corrected for the number of cells. No confidence interval is given: 3 EVAL units, dependent cycles.
- EVAL unit 14 is outside the dev range of the W summaries on every cycle (PB_checks.md). Part of any EVAL R2 is extrapolation. The unit-11 row is the only one inside the dev range and has little power.
- A GRL adversary loss is not evidence of erasure. The R2 here comes from a fresh probe fit on the dev R of the row.
- The own head of a row is the model's RUL head. A head whose RMSE is near the RMSE of the constant predictor (below the table) learned little; F4 is read with that in mind. The regime row has other inputs, so its own-head RMSE is not comparable to F*-N in the way a GRL row is. The LEACE row has no own head.
- Columns marked "added" are not in the PLAN (DEC-57 f). They do not enter Table P11-A.

## Table ER1: 3 EVAL units (headline row)

Before = F*-N seed 0 (R2_W 0.703, R2_theta_tilde -0.283, p 0.005). CR = 1 - R2_W(after) / R2_W(before); CE = 1 - R2_theta_tilde(after) / R2_theta_tilde(before); delta R2 = after - before (DEC-55 b).

| Row | R2_W (p) | R2_theta_tilde (p) | delta R2_W | delta R2_theta_tilde | CR | CE | RUL probe RMSE | Own-head RMSE |
|---|---|---|---|---|---|---|---|---|
| F*-N seed 0 (before) | **0.703 (0.005)** | **-0.283 (0.005)** | 0 | 0 | reference | reference | 10.43 | 10.69 |
| GRL lambda 0.01 | **0.708 (0.005)** | -0.660 (0.244) | +0.005 | -0.377 | -0.007 | undefined | 9.02 | 9.53 |
| GRL lambda 0.1 | **0.453 (0.005)** | -0.558 (0.433) | -0.249 | -0.275 | 0.355 | undefined | 7.34 | 9.69 |
| GRL lambda 0.3 | -1.628 (1.000) | -2.522 (0.985) | -2.331 | -2.238 | 3.318 | undefined | 9.00 | 9.09 |
| GRL lambda 1 | **0.665 (0.005)** | -8.055 (1.000) | -0.038 | -7.772 | 0.054 | undefined | 7.18 | 7.29 |
| GRL lambda 3 | **0.842 (0.005)** | -3.579 (0.985) | +0.139 | -3.295 | -0.198 | undefined | 9.15 | 10.48 |
| F4 (GRL lambda 10) | -0.753 (0.194) | -2.499 (0.980) | -1.455 | -2.216 | 2.071 | undefined | 41.69 | 20.28 |
| Regime normalization | **0.730 (0.005)** | **-0.226 (0.005)** | +0.027 | +0.057 | -0.039 | undefined | 8.71 | 10.13 |
| LEACE on F*-N seed 0 | -0.928 (0.537) | **-0.439 (0.050)** | -1.630 | -0.156 | 2.320 | undefined | 10.94 | n/a |

Why a value is undefined: R2_theta_tilde(before) = -0.2832 <= 0.

Claim 2 (Table P11-A as written): CR and CE are both defined for 0 of 8 rows, which gives **NOT SUPPORTED**. ER1 does not set the status of Claim 2 (scripts/claims.py does, at P11). The count follows from the rule of AMD-10; it is not a finding about erasure.

## Added columns: skill above the permutation null, and the seed reference (not in the PLAN)

S = headline R2 minus the median of its own permutation null. CR_null = 1 - S_W(after) / S_W(before) and CE_null = 1 - S_theta_tilde(after) / S_theta_tilde(before), defined when S(before) > 0 and p(before) < P_SIG. They move the zero of the formulas from R2 = 0 to the level of "no signal". Last two columns: is the change larger than the seed spread.

| Row | null median R2_W | null median R2_theta_tilde | S_W | S_theta_tilde | CR_null | CE_null | abs delta R2_W > seed spread | abs delta R2_theta_tilde > seed spread |
|---|---|---|---|---|---|---|---|---|
| GRL lambda 0.01 | -0.919 | -0.874 | +1.627 | +0.214 | -0.015 | 0.632 | no | yes |
| GRL lambda 0.1 | -0.907 | -0.606 | +1.360 | +0.048 | 0.151 | 0.918 | yes | no |
| GRL lambda 0.3 | -0.895 | -0.382 | -0.733 | -2.140 | 1.458 | 4.677 | yes | yes |
| GRL lambda 1 | -0.918 | -0.409 | +1.583 | -7.646 | 0.012 | 14.140 | no | yes |
| GRL lambda 3 | -0.911 | -0.367 | +1.753 | -3.212 | -0.094 | 6.520 | yes | yes |
| F4 (GRL lambda 10) | -0.905 | -0.606 | +0.153 | -1.893 | 0.905 | 4.253 | yes | yes |
| Regime normalization | -0.911 | -0.712 | +1.641 | +0.486 | -0.024 | 0.165 | no | no |
| LEACE on F*-N seed 0 | -0.918 | -0.844 | -0.010 | +0.406 | 1.006 | 0.303 | yes | no |

Rows with CR_null and CE_null both defined: 8 of 8. This count is information only and is not used by Table P11-A.

### Reference rows: F*-N seeds 0, 1, 2 and the constant predictor

| Row | R2_W (p) | R2_theta_tilde (p) | delta R2_W | delta R2_theta_tilde | RUL probe RMSE | Own-head RMSE |
|---|---|---|---|---|---|---|
| F*-N seed 0 (before) | **0.703 (0.005)** | **-0.283 (0.005)** | +0.000 | +0.000 | 10.43 | 10.69 |
| F*-N seed 1 (reference) | **0.741 (0.005)** | **-0.365 (0.010)** | +0.039 | -0.082 | 9.69 | 11.59 |
| F*-N seed 2 (reference) | **0.763 (0.005)** | -0.588 (0.701) | +0.061 | -0.305 | 9.47 | 9.61 |

Seed spread (the larger of the two seed-to-seed changes): R2_W 0.061, R2_theta_tilde 0.305. RMSE of predicting the TRAIN mean of the RUL for every EVAL cycle: 20.46.

### Random-concept control for LEACE (added)

100 random concepts (Z_i = default_rng(2000 + i).standard_normal((446, 6))), each erased from R of F*-N seed 0 with the same eraser as the LEACE row. Point estimates on the 3 EVAL units, no permutation test. Minimum / 5th percentile / median / 95th percentile / maximum:

| Quantity | min | 5th pct | median | 95th pct | max | LEACE row |
|---|---|---|---|---|---|---|
| delta R2_W | -1.069 | -0.614 | -0.128 | +0.027 | +0.091 | -1.630 |
| delta R2_theta_tilde | -1.883 | -1.169 | -0.413 | -0.031 | +0.057 | -0.156 |
| CR | -0.130 | -0.039 | 0.183 | 0.873 | 1.522 | 2.320 |
| RUL probe RMSE | 9.08 | 10.66 | 16.68 | 24.34 | 33.64 | 10.94 |

Of the 100 draws, 0 lost at least as much R2_W as the LEACE row (delta R2_W as small or smaller), and 86 lost at least as much R2_theta_tilde (delta R2_theta_tilde as small or smaller).

## Secondary row: unit 11 only (secondary row, not judged)

Same columns. Unit 11 has 59 cycles and the p-values come from permutations inside the 6 dev units, scored on those 59 cycles.

| Row | R2_W (p) | R2_theta_tilde (p) | delta R2_W | delta R2_theta_tilde | CR | CE | RUL probe RMSE | Own-head RMSE |
|---|---|---|---|---|---|---|---|---|
| F*-N seed 0 (before) | **0.872 (0.005)** | -3.714 (1.000) | 0 | 0 | reference | reference | 8.62 | 7.79 |
| GRL lambda 0.01 | **0.882 (0.005)** | -3.871 (1.000) | +0.010 | -0.157 | -0.012 | undefined | 8.10 | 8.88 |
| GRL lambda 0.1 | **0.885 (0.005)** | -2.936 (1.000) | +0.014 | +0.778 | -0.016 | undefined | 8.14 | 9.17 |
| GRL lambda 0.3 | **0.852 (0.005)** | -3.827 (1.000) | -0.019 | -0.113 | 0.022 | undefined | 8.02 | 8.71 |
| GRL lambda 1 | **0.869 (0.005)** | -3.251 (1.000) | -0.003 | +0.464 | 0.003 | undefined | 7.81 | 7.42 |
| GRL lambda 3 | **0.881 (0.005)** | -3.717 (1.000) | +0.009 | -0.003 | -0.011 | undefined | 8.53 | 9.44 |
| F4 (GRL lambda 10) | **0.913 (0.005)** | -2.562 (1.000) | +0.042 | +1.152 | -0.048 | undefined | 10.95 | 19.42 |
| Regime normalization | **0.889 (0.005)** | -3.553 (1.000) | +0.017 | +0.161 | -0.020 | undefined | 8.24 | 9.35 |
| LEACE on F*-N seed 0 | -0.050 (0.338) | -3.599 (1.000) | -0.922 | +0.115 | 1.057 | undefined | 8.90 | n/a |

Added columns, unit 11:

| Row | null median R2_W | null median R2_theta_tilde | S_W | S_theta_tilde | CR_null | CE_null | abs delta R2_W > seed spread | abs delta R2_theta_tilde > seed spread |
|---|---|---|---|---|---|---|---|---|
| GRL lambda 0.01 | -0.041 | -1.392 | +0.923 | -2.479 | -0.012 | undefined | no | no |
| GRL lambda 0.1 | -0.042 | -1.204 | +0.927 | -1.732 | -0.017 | undefined | no | yes |
| GRL lambda 0.3 | -0.043 | -0.637 | +0.895 | -3.190 | 0.019 | undefined | yes | no |
| GRL lambda 1 | -0.046 | -0.683 | +0.915 | -2.568 | -0.002 | undefined | no | yes |
| GRL lambda 3 | -0.043 | -0.613 | +0.924 | -3.104 | -0.013 | undefined | no | no |
| F4 (GRL lambda 10) | -0.041 | -1.194 | +0.954 | -1.368 | -0.046 | undefined | yes | yes |
| Regime normalization | -0.043 | -1.716 | +0.932 | -1.837 | -0.022 | undefined | yes | no |
| LEACE on F*-N seed 0 | -0.055 | -1.299 | +0.005 | -2.300 | 0.994 | undefined | yes | no |

Reference rows, unit 11:

| Row | R2_W (p) | R2_theta_tilde (p) | delta R2_W | delta R2_theta_tilde | RUL probe RMSE | Own-head RMSE |
|---|---|---|---|---|---|---|
| F*-N seed 0 (before) | **0.872 (0.005)** | -3.714 (1.000) | +0.000 | +0.000 | 8.62 | 7.79 |
| F*-N seed 1 (reference) | **0.888 (0.005)** | -3.370 (1.000) | +0.016 | +0.344 | 8.75 | 10.31 |
| F*-N seed 2 (reference) | **0.876 (0.005)** | -3.569 (1.000) | +0.005 | +0.145 | 8.17 | 7.92 |

Seed spread (the larger of the two seed-to-seed changes): R2_W 0.016, R2_theta_tilde 0.344. RMSE of predicting the TRAIN mean of the RUL for every EVAL cycle: 19.08.

## All targets: 3 EVAL units (headline row)

#### theta_tilde_j

| Row | theta_tilde:HPT_eff_mod | theta_tilde:LPT_eff_mod | theta_tilde:LPT_flow_mod |
|---|---|---|---|
| F*-N seed 0 (before) | -0.009 (0.343) | **-0.726 (0.030)** | **-0.114 (0.005)** |
| GRL lambda 0.01 | -0.046 (0.637) | -2.001 (0.498) | **0.067 (0.005)** |
| GRL lambda 0.1 | 0.028 (0.070) | -1.333 (0.512) | -0.368 (0.119) |
| GRL lambda 0.3 | -0.019 (0.090) | -7.480 (0.985) | **-0.066 (0.005)** |
| GRL lambda 1 | 0.015 (0.194) | -23.982 (1.000) | **-0.198 (0.005)** |
| GRL lambda 3 | **0.041 (0.015)** | -10.572 (0.985) | **-0.205 (0.005)** |
| F4 (GRL lambda 10) | 0.001 (0.299) | -7.278 (0.995) | **-0.220 (0.005)** |
| Regime normalization | 0.046 (0.104) | -0.769 (0.070) | **0.045 (0.005)** |
| LEACE on F*-N seed 0 | -0.458 (0.995) | **-0.787 (0.040)** | **-0.072 (0.005)** |
| F*-N seed 1 (reference) | -0.007 (0.279) | -1.027 (0.134) | **-0.060 (0.005)** |
| F*-N seed 2 (reference) | **0.061 (0.010)** | -1.636 (0.846) | **-0.189 (0.005)** |

#### c (cycle number) and the 6 W summaries

| Row | c | W:alt_mean | W:alt_max | W:mach_mean | W:tra_mean | W:t2_mean | W:t2_max |
|---|---|---|---|---|---|---|---|
| F*-N seed 0 (before) | **0.698 (0.005)** | **0.999 (0.005)** | **0.363 (0.005)** | **0.996 (0.005)** | **0.988 (0.005)** | **0.999 (0.005)** | -0.130 (0.846) |
| GRL lambda 0.01 | **0.695 (0.005)** | **0.998 (0.005)** | **0.338 (0.005)** | **0.992 (0.005)** | **0.987 (0.005)** | **0.999 (0.005)** | -0.069 (0.697) |
| GRL lambda 0.1 | **0.753 (0.005)** | **0.990 (0.005)** | **0.958 (0.005)** | **0.996 (0.005)** | **0.986 (0.005)** | **0.984 (0.005)** | -2.195 (1.000) |
| GRL lambda 0.3 | **0.696 (0.005)** | **0.971 (0.005)** | **0.089 (0.005)** | **0.732 (0.005)** | **-0.471 (0.030)** | **0.978 (0.005)** | -12.070 (1.000) |
| GRL lambda 1 | **0.786 (0.005)** | **0.982 (0.005)** | **0.354 (0.005)** | **0.946 (0.005)** | **0.972 (0.005)** | **0.970 (0.005)** | -0.234 (0.990) |
| GRL lambda 3 | **0.626 (0.005)** | **0.969 (0.005)** | **0.936 (0.005)** | **0.895 (0.005)** | **0.931 (0.005)** | **0.986 (0.005)** | **0.333 (0.005)** |
| F4 (GRL lambda 10) | -2.213 (0.990) | **0.999 (0.005)** | **0.894 (0.005)** | **0.966 (0.005)** | **0.999 (0.005)** | **0.998 (0.005)** | -9.372 (1.000) |
| Regime normalization | **0.702 (0.005)** | **0.962 (0.005)** | **0.637 (0.005)** | **0.962 (0.005)** | **0.931 (0.005)** | **0.954 (0.005)** | -0.067 (0.692) |
| LEACE on F*-N seed 0 | **0.660 (0.005)** | -1.277 (0.537) | -1.106 (0.557) | -1.039 (0.572) | -0.928 (0.542) | -1.204 (0.507) | -0.013 (0.517) |
| F*-N seed 1 (reference) | **0.699 (0.005)** | **0.998 (0.005)** | **0.252 (0.005)** | **0.996 (0.005)** | **0.992 (0.005)** | **0.997 (0.005)** | **0.212 (0.005)** |
| F*-N seed 2 (reference) | **0.679 (0.005)** | **0.995 (0.005)** | **0.299 (0.005)** | **0.981 (0.005)** | **0.967 (0.005)** | **0.994 (0.005)** | **0.343 (0.005)** |

## All targets: unit 11 only (secondary row, not judged)

#### theta_tilde_j

| Row | theta_tilde:HPT_eff_mod | theta_tilde:LPT_eff_mod | theta_tilde:LPT_flow_mod |
|---|---|---|---|
| F*-N seed 0 (before) | **-0.419 (0.005)** | -10.253 (1.000) | **-0.471 (0.005)** |
| GRL lambda 0.01 | **-0.416 (0.005)** | -10.737 (1.000) | **-0.459 (0.005)** |
| GRL lambda 0.1 | **-0.401 (0.010)** | -7.981 (1.000) | **-0.426 (0.005)** |
| GRL lambda 0.3 | **-0.408 (0.010)** | -10.650 (1.000) | **-0.424 (0.005)** |
| GRL lambda 1 | **-0.400 (0.005)** | -8.833 (1.000) | **-0.520 (0.005)** |
| GRL lambda 3 | **-0.405 (0.005)** | -10.318 (1.000) | **-0.428 (0.005)** |
| F4 (GRL lambda 10) | -0.474 (0.095) | -6.637 (1.000) | **-0.576 (0.005)** |
| Regime normalization | **-0.402 (0.025)** | -9.756 (1.000) | **-0.500 (0.005)** |
| LEACE on F*-N seed 0 | **-0.188 (0.005)** | -10.164 (1.000) | **-0.446 (0.005)** |
| F*-N seed 1 (reference) | **-0.418 (0.010)** | -9.170 (1.000) | **-0.523 (0.005)** |
| F*-N seed 2 (reference) | **-0.391 (0.005)** | -9.867 (1.000) | **-0.450 (0.005)** |

#### c (cycle number) and the 6 W summaries

| Row | c | W:alt_mean | W:alt_max | W:mach_mean | W:tra_mean | W:t2_mean | W:t2_max |
|---|---|---|---|---|---|---|---|
| F*-N seed 0 (before) | **0.531 (0.005)** | **0.999 (0.005)** | **0.956 (0.005)** | **0.998 (0.005)** | **0.997 (0.005)** | **0.999 (0.005)** | **0.280 (0.005)** |
| GRL lambda 0.01 | **0.523 (0.005)** | **0.999 (0.005)** | **0.945 (0.005)** | **0.997 (0.005)** | **0.997 (0.005)** | **0.999 (0.005)** | **0.355 (0.005)** |
| GRL lambda 0.1 | **0.521 (0.005)** | **0.999 (0.005)** | **0.969 (0.005)** | **0.999 (0.005)** | **0.999 (0.005)** | **0.999 (0.005)** | **0.347 (0.005)** |
| GRL lambda 0.3 | **0.540 (0.005)** | **0.997 (0.005)** | **0.948 (0.005)** | **0.992 (0.005)** | **0.992 (0.005)** | **0.996 (0.005)** | **0.189 (0.005)** |
| GRL lambda 1 | **0.588 (0.005)** | **0.997 (0.005)** | **0.955 (0.005)** | **0.995 (0.005)** | **0.993 (0.005)** | **0.995 (0.005)** | **0.277 (0.005)** |
| GRL lambda 3 | **0.499 (0.005)** | **0.997 (0.005)** | **0.958 (0.005)** | **0.977 (0.005)** | **0.987 (0.005)** | **0.998 (0.005)** | **0.370 (0.005)** |
| F4 (GRL lambda 10) | **0.302 (0.005)** | **1.000 (0.005)** | **0.988 (0.005)** | **0.999 (0.005)** | **1.000 (0.005)** | **1.000 (0.005)** | **0.494 (0.005)** |
| Regime normalization | **0.496 (0.005)** | **0.994 (0.005)** | **0.934 (0.005)** | **0.995 (0.005)** | **0.989 (0.005)** | **0.992 (0.005)** | **0.429 (0.005)** |
| LEACE on F*-N seed 0 | **0.548 (0.005)** | -0.038 (0.383) | -0.022 (0.398) | -0.058 (0.443) | -0.033 (0.453) | -0.024 (0.403) | -0.125 (0.373) |
| F*-N seed 1 (reference) | **0.522 (0.005)** | **0.999 (0.005)** | **0.957 (0.005)** | **0.998 (0.005)** | **0.996 (0.005)** | **0.999 (0.005)** | **0.380 (0.005)** |
| F*-N seed 2 (reference) | **0.521 (0.005)** | **0.998 (0.005)** | **0.957 (0.005)** | **0.997 (0.005)** | **0.995 (0.005)** | **0.998 (0.005)** | **0.312 (0.005)** |

## Checks made before any variant was probed

- Cells of F*-N seeds 0, 1, 2 recomputed here equal PB1.json: largest difference 4.9e-07 (limit 1e-05).
- The eraser refit here reproduces the G7.2 record: difference 4.9e-09 (limit 1e-06); concept-erasure 0.2.4.
- G6.1, G6.2 (PB_checks.json), G7.1, G7.2 (P7_checks.json) and G7.3 (P7_runs.json) are on record as passed for the files in use. All 10 representation files equal their hash lists.

Plot R7.2: `ER1_plot.svg` (three panels: A the PLAN's CR against CE, B added CR_null against CE_null, C added CR against delta R2_theta_tilde). SHA-256 of the W-summary file: `e62f785118f658fc016191e99f3e4466709e329ba3606ee01b395d9fb3c058d1`.
