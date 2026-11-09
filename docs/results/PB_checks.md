# PB checks: targets, G6.2 and G6.1 (P6.7, P6.9)

Written by `python -m audit.synthetic` (DEC-50, DEC-52). RECORD values. No model output was used. Nothing here was changed to get a result (R6).

**G6.2: PASS.  G6.1: PASS.**

## Inputs

- Cycles: 648 (446 dev, 202 EVAL). Dev units [2, 5, 10, 16, 18, 20], EVAL units [11, 14, 15].
- W-summary file `ds02_p6_wsummaries.npz`, SHA-256 `e62f785118f658fc016191e99f3e4466709e329ba3606ee01b395d9fb3c058d1` (raw file SHA-256 `47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765`).
- theta_tilde: residualizer fitted on the dev cycles, 446 rows, 11 design columns. EVAL cycles by option A (AMD-8): Fc label set to the one dev level.
- Check against the data card (STOP if it fails; it passed): Var(theta_tilde) / Var(theta) = HPT_eff_mod 0.07591, LPT_eff_mod 0.7905, LPT_flow_mod 0.7989.

## W-summary ranges (RECORD, AMD-8)

Dev range of each W summary against each EVAL unit, and the share of EVAL cycles outside the dev range.

| W summary | dev min | dev max | unit 11 min to max (% outside dev range) | unit 14 min to max (% outside dev range) | unit 15 min to max (% outside dev range) | all EVAL (% outside) |
|---|---|---|---|---|---|---|
| alt_mean | 1.487e+04 | 2.644e+04 | 1.518e+04 to 2.644e+04 (0 %) | 1.003e+04 to 1.427e+04 (100 %) | 1.159e+04 to 2.197e+04 (15 %) | 43 % |
| alt_max | 1.618e+04 | 3.503e+04 | 1.618e+04 to 3.103e+04 (0 %) | 1.008e+04 to 1.776e+04 (92 %) | 1.187e+04 to 2.907e+04 (13 %) | 39 % |
| mach_mean | 0.5032 | 0.6797 | 0.5065 to 0.6788 (0 %) | 0.4322 to 0.5609 (43 %) | 0.4587 to 0.6401 (7 %) | 19 % |
| tra_mean | 57.39 | 76.51 | 58.58 to 73.91 (0 %) | 50.88 to 61.35 (51 %) | 52.49 to 71.2 (9 %) | 22 % |
| t2_mean | 458.9 | 493.7 | 462.4 to 492.7 (0 %) | 495.2 to 509.1 (100 %) | 473.2 to 501 (16 %) | 43 % |
| t2_max | 502.6 | 510.8 | 502.6 to 509.9 (0 %) | 502.7 to 511.1 (1 %) | 502.9 to 510.5 (0 %) | 0 % |

Cycles with at least one W summary outside the dev range: unit 11 0 % of 59, unit 14 100 % of 76, unit 15 16 % of 67; all EVAL cycles 43 % of 202.

## G6.2: probe unit check

Made-up data with the unit structure of the model file: 446 dev rows, 202 EVAL rows, d = 64, default_rng(0).

| Target | EVAL R2 | Rule | Result |
|---|---|---|---|
| linear, y = X beta + e (population R2 0.99) | 0.9877 | >= 0.9 | PASS |
| noise | -0.0286 | <= 0.05 | PASS |

## G6.1: synthetic checks (AMD-7)

Judged on the 3 EVAL units. p < 0.05 is an alarm. The unit-11-only columns are recorded, not judged. 20 draws per noise check, at most 4 alarms (my numbers, AMD-7). N_PERM 200.

### S1: signal in theta_tilde_j (a = 0.6547), one draw each: PASS

| Component | R2 (3 EVAL units) | p | R2 (unit 11) | p (unit 11) |
|---|---|---|---|---|
| HPT_eff_mod | 0.3287 | 0.0050 | 0.0364 | 0.0050 |
| LPT_eff_mod | -0.3470 | 0.0149 | -3.3205 | 1.0000 |
| LPT_flow_mod | 0.0654 | 0.0050 | -0.2040 | 0.0050 |

### S2: z(c) * v + noise, target headline theta_tilde: PASS

Alarms: 2 of 20 draws (unit 11 only: 1). Smallest p 0.0050, median p 0.2214. Largest headline R2 -0.2735.

### S3: z(alt_mean) * v + noise, target headline theta_tilde: PASS

Alarms: 2 of 20 draws (unit 11 only: 3). Smallest p 0.0100, median p 0.2637. Largest headline R2 -0.2588.

### S4: noise only, 14 targets: PASS

| Target | alarms of 20 (3 EVAL units) | alarms (unit 11) |
|---|---|---|
| theta:HPT_eff_mod | 1 | 3 |
| theta:LPT_eff_mod | 1 | 2 |
| theta:LPT_flow_mod | 1 | 3 |
| theta_tilde:HPT_eff_mod | 0 | 1 |
| theta_tilde:LPT_eff_mod | 0 | 1 |
| theta_tilde:LPT_flow_mod | 1 | 0 |
| c | 0 | 1 |
| W:alt_mean | 1 | 1 |
| W:alt_max | 0 | 0 |
| W:mach_mean | 0 | 0 |
| W:tra_mean | 1 | 1 |
| W:t2_mean | 0 | 1 |
| W:t2_max | 0 | 0 |
| headline theta_tilde | 1 | 0 |

## How to read this

- A valid bench gives about 1 alarm in 20 draws per target. 5 or more in 20 has probability 0.0025 for a valid bench (AMD-7). A bench with 30 % false alarms passes with probability 0.24.
- The check catches a broken bench. It does not catch a slightly liberal one.
- Nothing was redrawn. If a check fails, P6 stops and the options go to the user (DEC-50).
