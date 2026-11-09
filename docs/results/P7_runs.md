# P7 runs: G7.3 and extraction (P7.2, P7.3, P7.5)

Written by `audit/p7_extract.py` (DEC-56). RECORD values and one gate. Nothing here is a result of P7: no probe, no CR, no CE.

G7.3 (all seven runs complete): **PASS** (7 of 7).

| Run | Variant | lambda | Complete | Epochs | Best epoch | Stop | Best VAL RMSE (training pass) | VAL adversary loss at best | GPU hours | Problems |
|---|---|---|---|---|---|---|---|---|---|---|
| GRL_l0.01_ds02_s0 | grl | 0.01 | yes | 30 | 26 | max_epochs | 6.142 | 0.1609 | 0.008308 | - |
| GRL_l0.1_ds02_s0 | grl | 0.1 | yes | 15 | 10 | early_stop | 8.657 | 1.146 | 0.004511 | - |
| GRL_l0.3_ds02_s0 | grl | 0.3 | yes | 29 | 24 | early_stop | 5.965 | 1.168 | 0.008074 | - |
| GRL_l1_ds02_s0 | grl | 1 | yes | 30 | 30 | max_epochs | 6.555 | 1.253 | 0.008873 | - |
| GRL_l3_ds02_s0 | grl | 3 | yes | 18 | 13 | early_stop | 10.38 | 1.19 | 0.005384 | - |
| F4_ds02_s0 | f4 | 10 | yes | 7 | 2 | early_stop | 21.66 | 1.457 | 0.002173 | - |
| REGN_ds02_s0 | regime | n/a | yes | 22 | 17 | early_stop | 6.5 | n/a | 0.006339 | - |

Extraction (float32, eval mode, the backend of the run; EVAL cycles read once per run, R15). RMSE of the own head of each run, in RUL cycles. The baseline F*-N seed 0 (not extracted again, P6B) had RMSE 8.136 / 8.177 / 10.69 on TRAIN / VAL / EVAL.

| Run | Params | Backend | Own-head RMSE TRAIN | VAL | EVAL | max abs diff vs saved VAL predictions (bf16) | head check | best.pt SHA-256 |
|---|---|---|---|---|---|---|---|---|
| GRL_l0.01_ds02_s0 | 207105 | fused | 6.444 | 6.134 | 9.53 | 0.1703 | 0.00e+00 | `6f7c39cbbf549082...` |
| GRL_l0.1_ds02_s0 | 207105 | fused | 8.576 | 8.672 | 9.686 | 0.258 | 0.00e+00 | `6cda2bfed46520b2...` |
| GRL_l0.3_ds02_s0 | 207105 | fused | 7.01 | 5.96 | 9.093 | 0.3098 | 0.00e+00 | `b2586f5b56f979e1...` |
| GRL_l1_ds02_s0 | 207105 | fused | 6.45 | 6.555 | 7.293 | 0.1538 | 0.00e+00 | `e72059a47d04a64d...` |
| GRL_l3_ds02_s0 | 207105 | fused | 10.23 | 10.38 | 10.48 | 0.2363 | 3.81e-06 | `b6142090d47f3db6...` |
| F4_ds02_s0 | 207105 | fused | 22.14 | 21.66 | 20.28 | 0.01681 | 0.00e+00 | `7f171eacf7717c52...` |
| REGN_ds02_s0 | 207105 | fused | 6.411 | 6.491 | 10.13 | 0.1261 | 0.00e+00 | `0e1b52e5ad119238...` |

Regime normalization (REGN_ds02_s0): dev steps per regime [170979, 78381, 126801, 37936, 64689, 47772].

Gates on record when this was run: G7.1 PASS, G7.2 PASS (docs/results/P7_checks.json).
