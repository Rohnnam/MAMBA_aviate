# PB0: representations extracted for the probe bench (P6.3, P6.4)

Written by `audit/extract.py` (DEC-50 d). RECORD values, not gates. Nothing here was used to change a model, a probe or a target (R6).

Pooled representations of 648 cycles per model (TRAIN, VAL and EVAL cycles), float32, eval mode, the backend of the run. `ctx` = ctx_norm output; `h1..h4` = health block outputs before health_norm; `R` = pooled output after the final norm.

| Model | Kind | Params | Backend | Taps | max abs diff of RUL vs saved VAL / EVAL predictions (bf16 in P5) | RMSE TRAIN | RMSE VAL | RMSE EVAL |
|---|---|---|---|---|---|---|---|---|
| FstarN_ds02_s0 | fstar | 207105 | fused | ctx, h1, h2, h3, h4, R | 0.2524 / 0.1948 | 8.136 | 8.177 | 10.69 |
| FstarN_ds02_s1 | fstar | 207105 | fused | ctx, h1, h2, h3, h4, R | 0.3396 / 0.3055 | 7.583 | 7.278 | 11.59 |
| FstarN_ds02_s2 | fstar | 207105 | fused | ctx, h1, h2, h3, h4, R | 0.2112 / 0.2127 | 6.181 | 6.137 | 9.611 |
| A0N_ds02_s0 | a0 | 133313 | fused | h1, h2, h3, h4, R | 0.1819 / 0.2502 | 6.272 | 6.501 | 11.6 |
| A0N_ds02_s1 | a0 | 133313 | fused | h1, h2, h3, h4, R | 0.3 / 0.2901 | 7.418 | 7.807 | 12.13 |
| A0N_ds02_s2 | a0 | 133313 | fused | h1, h2, h3, h4, R | 0.1835 / 0.196 | 6.811 | 6.11 | 11.48 |
| C1_ds02_s0 | c1 | 207105 | fused | ctx, h1, h2, h3, h4, R | n/a / n/a | 23.66 | 22.96 | 20.81 |
| F1_ds02_s0 | f1 | 205441 | fused | ctx, h1, h2, h3, h4, R | n/a / n/a | 8.178 | 9.437 | 10.03 |
| F2_ds02_s0 | f2 | 207105 | fused | ctx, h1, h2, h3, h4, R | n/a / n/a | 22.58 | 22.08 | 20.77 |

C1 is the F*-N architecture with random weights (seed 0): its RMSE is that of an untrained model. F1 and F2 were not evaluated on EVAL by their runs (R15); the EVAL RMSE above is the first time they see EVAL cycles.
