# P7 checks: G7.1 and G7.2

Written by `audit/p7_checks.py` (DEC-55 f). Gates, not results. No EVAL row was used; no CR, CE or R2 on EVAL is computed here.

G7.1 (GRL unit check): **PASS**. For each lambda the gradient through the layer is -lambda times the gradient without it (relative error limit 1e-09).

| lambda | relative error of the input gradient | forward difference | parameter-gradient difference |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0.01 | 0 | 0 | 0 |
| 0.1 | 0 | 0 | 0 |
| 0.3 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 |
| 10 | 0 | 0 | 0 |

G7.2 (LEACE check): **PASS**. LEACE (package concept-erasure 0.2.4, defaults, float64) fit on the 446 dev rows of R of FstarN_ds02_s0 and Z = the 6 W summaries (z-scored with the dev rows). Ridge probe for Z on the erased dev R, in-sample R2, maximum over the 6 summaries: **2.64e-05** (limit 0.01).

| W summary | in-sample R2 before | in-sample R2 after | leave-one-unit-out R2 before | leave-one-unit-out R2 after |
|---|---|---|---|---|
| alt_mean | 0.9995 | 2.64e-05 | 0.9992 | -0.0329 |
| alt_max | 0.9637 | 1.7e-10 | 0.9471 | -0.0333 |
| mach_mean | 0.9986 | 3.78e-06 | 0.9979 | -0.0440 |
| tra_mean | 0.9980 | 3.05e-10 | 0.9967 | -0.0394 |
| t2_mean | 0.9993 | 1.29e-05 | 0.9990 | -0.0296 |
| t2_max | 0.4631 | 7.58e-10 | 0.3383 | -0.0405 |

Mean absolute change of R by the eraser: 0.1933.

SHA-256 of the representation file: `807ec60f125d988fe2f0f534a6c6817df6d7d8ab57319e1ae7ef0c8dadb6d78d`. SHA-256 of the W-summary file (ds02_p6_wsummaries.npz): `e62f785118f658fc016191e99f3e4466709e329ba3606ee01b395d9fb3c058d1`.
