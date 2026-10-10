# Data card: N-CMAPSS (primary subset DS02)

Written by `scripts/make_data_card_ncmapss.py` (PLAN P1.19). Do not edit by hand.
Every number comes from the three files below. The files were checked against each other before this card was written.

| Input | SHA-256 (first 16) |
|---|---|
| `docs/inspect_ncmapss.json` | 9b73d67654194aca |
| `docs/table_p1b.json` | a6101bc43a632fc1 |
| `data/splits/ncmapss_splits.json` | bdb674b25aa1a12f |

## 0. Summary

| Item | Value |
|---|---|
| Primary subset | **DS02** |
| Selected by | Table P1-B step 3. Ratios ≥ 0.05: `HPT_eff_mod`, `LPT_eff_mod`, `LPT_flow_mod` |
| File | `data_set/N-CMAPSS_DS02-006.h5` (2450472504 bytes) |
| File SHA-256 | `47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765` |
| Varying θ components | 3 of 10: `HPT_eff_mod`, `LPT_eff_mod`, `LPT_flow_mod` |
| Constant θ components | `fan_eff_mod`, `fan_flow_mod`, `LPC_eff_mod`, `LPC_flow_mod`, `HPC_eff_mod`, `HPC_flow_mod`, `HPT_flow_mod` |
| TRAIN units | [2, 5, 18, 20] |
| VAL units | [10, 16] |
| EVAL units (the official test units) | [11, 14, 15] |
| Dev units | 6 [2, 5, 10, 16, 18, 20] |
| Cycles | TRAIN 301, VAL 145, EVAL 202 |
| Rows in the file | A_dev 5263447, A_test 1253743 |
| Fc values | dev units [3], EVAL units [1, 2, 3] |
| VAL selection | PLAN P1.16: 2 dev units, seed 0. 1 unit if the subset has fewer than 6 dev units. 2 of 6 dev units |

## 1. Selection of the primary subset (Table P1-B)

Constants: THETA_VAR_MIN 1e-08, THETA_VAR_RATIO_MIN 0.05, SUBSET_ORDER [DS02, DS03, DS01, DS04, DS05, DS06, DS07, DS08], W_SUMMARIES [alt_mean, alt_max, mach_mean, tra_mean, t2_mean, t2_max], SPLINE_KNOTS 5.

Method (from `docs/table_p1b.json`): One row per (unit, cycle) of the dev units. theta = mean of the rows of the cycle. c = cycle number. Fc = flight class. W = W_SUMMARIES of the cycle (mean or maximum of the rows). The residualizer (audit/residualize.py) is fitted on all dev cycles of the subset and theta_tilde is its residual on the same cycles. ratio = Var(theta_tilde) / Var(theta), population variance. Only the varying components (variance over dev cycles > THETA_VAR_MIN) get a ratio.

### The walk

| Subset | Varying components | Ratio = Var(θ̃) / Var(θ) of each | Any ratio ≥ 0.05 |
|---|---|---|---|
| DS02 | 3 | HPT_eff_mod 0.07591, LPT_eff_mod 0.7905, LPT_flow_mod 0.7989 | yes |

Not read (they come after the selected subset in SUBSET_ORDER): DS03, DS01, DS04, DS05, DS06, DS07, DS08.

Selected: **DS02**, step 3.

Residualizer: `audit/residualize.py`, SHA-256 `6c35574df1236b4f` (first 16).

## 2. θ components of DS02

Definition (from `docs/inspect_ncmapss.json`): population variance (ddof 0) over dev (unit, cycle) pairs of the per-cycle mean of each T column. A component varies when its variance is above THETA_VAR_MIN (1e-08). Dev cycles: 446. Residualizer fit rows: 446, design columns: 11.

| Component | Mean | Min | Max | Max \|θ − cycle mean\| | Var(θ) | Varies | Var(θ̃) | Ratio | Ratio ≥ 0.05 |
|---|---|---|---|---|---|---|---|---|---|
| `fan_eff_mod` | 0 | 0 | 0 | 0 | 0 | no | n/a | n/a | n/a |
| `fan_flow_mod` | 0 | 0 | 0 | 0 | 0 | no | n/a | n/a | n/a |
| `LPC_eff_mod` | 0 | 0 | 0 | 0 | 0 | no | n/a | n/a | n/a |
| `LPC_flow_mod` | 0 | 0 | 0 | 0 | 0 | no | n/a | n/a | n/a |
| `HPC_eff_mod` | 0 | 0 | 0 | 0 | 0 | no | n/a | n/a | n/a |
| `HPC_flow_mod` | 0 | 0 | 0 | 0 | 0 | no | n/a | n/a | n/a |
| `HPT_eff_mod` | -0.003516 | -0.0186683 | 2.14423e-05 | 5.33948e-15 | 1.42742e-05 | yes | 1.08357e-06 | 0.07591 | yes |
| `HPT_flow_mod` | 0 | 0 | 0 | 0 | 0 | no | n/a | n/a | n/a |
| `LPT_eff_mod` | -0.00160223 | -0.0231837 | 7.4559e-05 | 4.68722e-15 | 1.19091e-05 | yes | 9.41381e-06 | 0.7905 | yes |
| `LPT_flow_mod` | -0.00142974 | -0.0176718 | 0 | 4.656e-15 | 7.12627e-06 | yes | 5.69318e-06 | 0.7989 | yes |

The ratio is an in-sample value: the residualizer is fitted on the same dev cycles. "Max |θ − cycle mean|" is the largest difference between a row value of θ and the mean of θ over its cycle.

## 3. Variables and arrays of DS02

| Group | Count | Names (in file order) |
|---|---|---|
| W | 4 | `alt`, `Mach`, `TRA`, `T2` |
| X_s | 14 | `T24`, `T30`, `T48`, `T50`, `P15`, `P2`, `P21`, `P24`, `Ps30`, `P40`, `P50`, `Nf`, `Nc`, `Wf` |
| X_v | 14 | `T40`, `P30`, `P45`, `W21`, `W22`, `W25`, `W31`, `W32`, `W48`, `W50`, `SmFan`, `SmLPC`, `SmHPC`, `phi` |
| T | 10 | `fan_eff_mod`, `fan_flow_mod`, `LPC_eff_mod`, `LPC_flow_mod`, `HPC_eff_mod`, `HPC_flow_mod`, `HPT_eff_mod`, `HPT_flow_mod`, `LPT_eff_mod`, `LPT_flow_mod` |
| A | 4 | `unit`, `cycle`, `Fc`, `hs` |

### Arrays in the file

| Array | Shape | dtype |
|---|---|---|
| `A_dev` | [5263447, 4] | float64 |
| `A_test` | [1253743, 4] | float64 |
| `A_var` | [4] | \|S5 |
| `T_dev` | [5263447, 10] | float64 |
| `T_test` | [1253743, 10] | float64 |
| `T_var` | [10] | \|S12 |
| `W_dev` | [5263447, 4] | float64 |
| `W_test` | [1253743, 4] | float64 |
| `W_var` | [4] | \|S4 |
| `X_s_dev` | [5263447, 14] | float64 |
| `X_s_test` | [1253743, 14] | float64 |
| `X_s_var` | [14] | \|S4 |
| `X_v_dev` | [5263447, 14] | float64 |
| `X_v_test` | [1253743, 14] | float64 |
| `X_v_var` | [14] | \|S5 |
| `Y_dev` | [5263447, 1] | int64 |
| `Y_test` | [1253743, 1] | int64 |

## 4. Units, flight classes (Fc), and cycles of DS02

| Unit | Part | Fc values | Cycles | Rows | Cycles numbered 1..n |
|---|---|---|---|---|---|
| 2 | TRAIN | [3] | 75 | 853142 | true |
| 5 | TRAIN | [3] | 89 | 1033420 | true |
| 10 | VAL | [3] | 82 | 952711 | true |
| 16 | VAL | [3] | 63 | 765295 | true |
| 18 | TRAIN | [3] | 71 | 890719 | true |
| 20 | TRAIN | [3] | 66 | 768160 | true |
| 11 | EVAL | [3] | 59 | 663495 | true |
| 14 | EVAL | [1] | 76 | 156778 | true |
| 15 | EVAL | [2] | 67 | 433470 | true |

### By part

| Part | Units | Cycles | Rows | Fc values |
|---|---|---|---|---|
| TRAIN | 4 | 301 | 3545441 | [3] |
| VAL | 2 | 145 | 1718006 | [3] |
| EVAL | 3 | 202 | 1253743 | [1, 2, 3] |

### Fc of the EVAL units against the Fc of the dev units

Fc values of the dev units (TRAIN and VAL): [3]. Fc values of the EVAL units: [1, 2, 3].

| EVAL unit | Fc values | All Fc values are in the dev units | Cycles |
|---|---|---|---|
| 11 | [3] | yes | 59 |
| 14 | [1] | no | 76 |
| 15 | [2] | no | 67 |

143 of 202 EVAL cycles belong to a unit with an Fc that is not in the dev units (Fc 1, 2).

## 5. Selection of the VAL units (P1.16, P1.17)

| Item | Value |
|---|---|
| Rule | PLAN P1.16: 2 dev units, seed 0. 1 unit if the subset has fewer than 6 dev units |
| Seed | 0 |
| Method | sorted dev unit IDs; one number each from numpy.random.default_rng(seed).random(n_dev); VAL = the n_val smallest |
| numpy version | 2.4.6 |
| Dev units | 6 [2, 5, 10, 16, 18, 20] |
| VAL units | 2 [10, 16] |
| TRAIN units | [2, 5, 18, 20] |
| EVAL units | [11, 14, 15] |

The draw uses the dev unit IDs only. The EVAL units play no part in it (PLAN R15). The units are in `data/splits/ncmapss_splits.json` (SHA-256 `bdb674b25aa1a12f`, first 16).

## 6. All files that P1.6 read

Bytes are the sizes of the files as read by `scripts/inspect_ncmapss.py`. "Table P1-B" says whether the walk of P1.15 read the file.

| Subset | File | Bytes | Dev units | Test units | Dev Fc | Test Fc | Varying θ components | Table P1-B |
|---|---|---|---|---|---|---|---|---|
| DS02 | `data_set/N-CMAPSS_DS02-006.h5` | 2450472504 | [2, 5, 10, 16, 18, 20] | [11, 14, 15] | [3] | [1, 2, 3] | 3: HPT_eff_mod, LPT_eff_mod, LPT_flow_mod | read, agrees |
| DS03 | `data_set/N-CMAPSS_DS03-012.h5` | 3693395776 | [1, 2, 3, 4, 5, 6, 7, 8, 9] | [10, 11, 12, 13, 14, 15] | [1, 2, 3] | [1, 2, 3] | 3: HPT_eff_mod, LPT_eff_mod, LPT_flow_mod | not read |
| DS01 | `data_set/N-CMAPSS_DS01-005.h5` | 2873351432 | [1, 2, 3, 4, 5, 6] | [7, 8, 9, 10] | [1, 2, 3] | [1, 2, 3] | 1: HPT_eff_mod | not read |
| DS04 | `data_set/N-CMAPSS_DS04.h5` | 3752493952 | [1, 2, 3, 4, 5, 6] | [7, 8, 9, 10] | [2, 3] | [2, 3] | 2: fan_eff_mod, fan_flow_mod | not read |
| DS05 | `data_set/N-CMAPSS_DS05.h5` | 2599166216 | [1, 2, 3, 4, 5, 6] | [7, 8, 9, 10] | [1, 2, 3] | [1, 2, 3] | 2: HPC_eff_mod, HPC_flow_mod | not read |
| DS06 | `data_set/N-CMAPSS_DS06.h5` | 2549159720 | [1, 2, 3, 4, 5, 6] | [7, 8, 9, 10] | [1, 2, 3] | [1, 2, 3] | 4: LPC_eff_mod, LPC_flow_mod, HPC_eff_mod, HPC_flow_mod | not read |
| DS07 | `data_set/N-CMAPSS_DS07.h5` | 2714714776 | [1, 2, 3, 4, 5, 6] | [7, 8, 9, 10] | [1, 2, 3] | [1, 2, 3] | 2: LPT_eff_mod, LPT_flow_mod | not read |
| DS08a | `data_set/N-CMAPSS_DS08a-009.h5` | 3236762200 | [1, 2, 3, 4, 5, 6, 7, 8, 9] | [10, 11, 12, 13, 14, 15] | [1, 2, 3] | [1, 2, 3] | 10: fan_eff_mod, fan_flow_mod, LPC_eff_mod, LPC_flow_mod, HPC_eff_mod, HPC_flow_mod, HPT_eff_mod, HPT_flow_mod, LPT_eff_mod, LPT_flow_mod | not read |
| DS08c | `data_set/N-CMAPSS_DS08c-008.h5` | 2413078176 | [1, 2, 3, 4, 5, 6] | [7, 8, 9, 10] | [2, 3] | [2] | 10: fan_eff_mod, fan_flow_mod, LPC_eff_mod, LPC_flow_mod, HPC_eff_mod, HPC_flow_mod, HPT_eff_mod, HPT_flow_mod, LPT_eff_mod, LPT_flow_mod | not read |
| DS08d | `data_set/N-CMAPSS_DS08d-010.h5` | 2885034848 | n/a | n/a | n/a | n/a | error: hdf5_open_failed | not read |

### Files that could not be read

**DS08d** `data_set/N-CMAPSS_DS08d-010.h5`, SHA-256 `693b035be5e78d50d5da58bcac559e44ee371159efdebe2fac433e567a8af884`.

- kind: hdf5_open_failed
- hdf5_message: Unable to synchronously open file (truncated file: eof = 2885034848, sblock->base_addr = 0, stored_eof = 2885034880)
- file_bytes: 2885034848
- superblock_stored_eof: 2885034880
- missing_bytes: 32
- last_32_bytes_hex: 0000000000000000000000000000000000000000000000000000000000000000
- padded_open: failed: RuntimeError: Object visitation failed (free block size is zero?)

## 7. What the JSON files do not contain

- The JSON files have the names of the variables, not their units. The units of W, X_s, X_v, θ, and Y are not in the card.
- The JSON files do not describe Y, the health state `hs`, or the sampling rate. The card gives their array shapes only.
- The ratios of section 2 are in-sample values. There is no out-of-sample ratio.
- Table P1-B did not read DS03, DS01, DS04, DS05, DS06, DS07, DS08. The JSON files have no ratios for them.
- No variable, unit, or θ value is available for DS08d (section 6).
