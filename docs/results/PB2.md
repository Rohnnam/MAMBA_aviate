# PB2: causal check (R6.2)

Written by `python -m audit.causal` (DEC-50 g, DEC-53). RECORD values, F*-N seed 0 only. Nothing here was changed to get a result (R6).

For each varying component the theta_tilde probe direction of the health block with the highest EVAL R2 (blocks h1 to h3) is added to that block's output at every step, alpha * sigma along the direction, alpha in -2, -1, -0.5, 0, 0.5, 1, 2. The RUL of every EVAL cycle is predicted again. Expected sign = sign(corr(theta_j, Y)) on the dev cycles. Slope = RUL cycles per sigma (mean over EVAL cycles). Monotonic = strictly monotonic over the 7 alphas.

Self-check: alpha = 0 reproduces the RUL of the extraction, largest difference 0.00e+00 RUL cycles (limit 0.01). Model: FstarN_ds02_s0, best.pt SHA-256 a264ee980c74124f..., backend fused, 202 EVAL cycles.

| Component | Block | R2 theta_tilde (h1 / h2 / h3, EVAL) | Expected sign | sigma | Slope (RUL per sigma) | Share of cycles with the expected sign of slope | Monotonic, expected sign | Monotonic, opposite sign |
|---|---|---|---|---|---|---|---|---|
| HPT_eff_mod | h1 | 0.047 / -0.099 / 0.023 | +1 | 2.316 | 6.318 | 1.000 | 1.000 | 0.000 |
| LPT_eff_mod | h2 | -0.860 / -0.534 / -0.847 (highest is negative) | +1 | 0.1033 | 0.08095 | 1.000 | 1.000 | 0.000 |
| LPT_flow_mod | h2 | -0.153 / -0.052 / -0.281 (highest is negative) | +1 | 0.5228 | 0.5059 | 1.000 | 1.000 | 0.000 |

By EVAL unit (unit 14 is outside the dev range of the W summaries on every cycle, AMD-8):

| Component | Unit | Cycles | Slope (RUL per sigma) | Monotonic, expected sign | Monotonic, opposite sign |
|---|---|---|---|---|---|
| HPT_eff_mod | 11 | 59 | 7.554 | 1.000 | 0.000 |
| HPT_eff_mod | 14 | 76 | 4.978 | 1.000 | 0.000 |
| HPT_eff_mod | 15 | 67 | 6.75 | 1.000 | 0.000 |
| LPT_eff_mod | 11 | 59 | 0.09611 | 1.000 | 0.000 |
| LPT_eff_mod | 14 | 76 | 0.06193 | 1.000 | 0.000 |
| LPT_eff_mod | 15 | 67 | 0.08918 | 1.000 | 0.000 |
| LPT_flow_mod | 11 | 59 | 0.5913 | 1.000 | 0.000 |
| LPT_flow_mod | 14 | 76 | 0.4073 | 1.000 | 0.000 |
| LPT_flow_mod | 15 | 67 | 0.5425 | 1.000 | 0.000 |

Mean predicted RUL over the EVAL cycles at each alpha:

| Component | -2 | -1 | -0.5 | 0 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|---|
| HPT_eff_mod | 20.33 | 25.45 | 28.55 | 31.91 | 35.32 | 38.71 | 45.18 |
| LPT_eff_mod | 31.75 | 31.83 | 31.87 | 31.91 | 31.95 | 31.99 | 32.07 |
| LPT_flow_mod | 30.91 | 31.40 | 31.66 | 31.91 | 32.16 | 32.42 | 32.93 |

A direction that the probe can read is not necessarily one the model uses. This check asks whether moving along it moves the RUL, and in which direction.
