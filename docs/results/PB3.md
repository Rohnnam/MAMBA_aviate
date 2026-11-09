# PB3: within-flight and between-flight variance (R6.3)

Written by `python -m audit.variance` (DEC-50 h, DEC-53). RECORD values, F*-N seed 0, output of health block 4 at each step, EVAL flights. One flight = one cycle. Total variance = mean within-flight variance + variance of the flight means, per dimension, summed over the 64 dimensions. Both parts are step-weighted.

Self-check: the mean of the valid steps equals the pooled h4 of the representation file, largest difference 1.08e-07 (relative to the scale 1.02).

| EVAL rows | Flights | Steps | Within-flight fraction | Between-flight fraction | Total variance (sum over dimensions) |
|---|---|---|---|---|---|
| all EVAL flights | 202 | 125479 | 0.6609 | 0.3391 | 4.306 |
| unit 11 | 59 | 66381 | 0.7145 | 0.2855 | 4.214 |
| unit 14 | 76 | 15714 | 0.6814 | 0.3186 | 1.812 |
| unit 15 | 67 | 43384 | 0.7640 | 0.2360 | 4.157 |

The per-unit rows use the variance around each unit's own mean of the flight means. The first row is the record the PLAN asks for.
