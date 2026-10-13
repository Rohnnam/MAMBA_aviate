# Phase review, round 1

P2.14. This file is yours. Write PASS or FAIL in the last column for each plot. Nothing else is needed.
G2.5 passes with 18 PASS or more of 20.

How to look at a plot: the three traces are AltMSL, IAS, and VSpd. The coloured bands are the phases the code gives.
Mark PASS if the bands fit what the traces show:
- TAXI while the aircraft is slow and on the ground (IAS under the dashed line, height near 0).
- TAKEOFF from the start of the roll until about 300 ft above the field.
- CLIMB while it climbs above that. CRUISE while it is level and higher than 1000 ft above the field.
- DESCENT while it descends above 1000 ft above the field. APPROACH_LANDING while it descends below that.
- The order is plausible, and no band flickers on and off.
This list is how Claude reads Table P2-A. Your own judgement decides PASS or FAIL.

Thresholds of this round: `configs/phases.yaml` (round 1, sha256 121c2d04610f). The values are in `meta.json`.

| # | File | Master Index | PASS or FAIL | Note |
|---|---|---|---|---|
| 01 | plot_01_30174.png | 30174 | PASS |  |
| 02 | plot_02_12125.png | 12125 | FAIL | E: ends in APPROACH_LANDING 278 ft above the field of departure, standing still. M: about 266 s of level flight inside APPROACH_LANDING. |
| 03 | plot_03_11197.png | 11197 | FAIL | M: about 287 s of level flight inside APPROACH_LANDING. |
| 04 | plot_04_30616.png | 30616 | PASS |  |
| 05 | plot_05_17385.png | 17385 | PASS |  |
| 06 | plot_06_20595.png | 20595 | FAIL | M: about 121 s of level flight inside CLIMB. Close call (the limit is 120 s). |
| 07 | plot_07_19223.png | 19223 | FAIL | F: flicker, 24 bands under 60 s. |
| 08 | plot_08_32224.png | 32224 | PASS | Close call: about 113 s of level flight inside APPROACH_LANDING (the limit is 120 s). |
| 09 | plot_09_21360.png | 21360 | FAIL | E: ends in APPROACH_LANDING 654 ft above the field of departure, standing still. M: about 179 s of level flight inside APPROACH_LANDING. |
| 10 | plot_10_21721.png | 21721 | FAIL | E: ends in CLIMB, standing still. M: about 192 s of level flight inside CLIMB. F: flicker, 51 bands under 60 s. |
| 11 | plot_11_7554.png | 7554 | PASS |  |
| 12 | plot_12_26125.png | 26125 | FAIL | M: about 160 s of level flight inside CLIMB. |
| 13 | plot_13_21247.png | 21247 | FAIL | F: flicker, 42 bands under 60 s, many at the 1000 ft line. |
| 14 | plot_14_3147.png | 3147 | PASS | Close call: about 109 s of level flight inside APPROACH_LANDING (the limit is 120 s). |
| 15 | plot_15_18793.png | 18793 | FAIL | F: flicker, 23 bands under 60 s. Close call. |
| 16 | plot_16_4719.png | 4719 | FAIL | M: about 290 s of level flight inside CLIMB. |
| 17 | plot_17_27901.png | 27901 | PASS | 14 bands under 60 s, but never 8 within 5 minutes. |
| 18 | plot_18_17036.png | 17036 | FAIL | F: flicker, 19 bands under 60 s. |
| 19 | plot_19_23868.png | 23868 | PASS | Close call. The record ends in TAXI but 2323 ft below the field of departure (see docs/BACKLOG.md). |
| 20 | plot_20_3751.png | 3751 | FAIL | M: about 211 s of level flight inside APPROACH_LANDING. |

## Reviewer (round 1)

- Reviewer: Claude, 2026-10-13, as the user asked (DEC-17). Claude also wrote the phase code, so this is not an independent review. The user checks the AltMSL traces with the phase bands at the end of P2.
- A plot is PASS if it has none of the three defects below. The limits were chosen while looking at the 20 plots, so they are an after-the-fact choice (DEC-18).
  - E (end): the aircraft stands still at the end of the record and the last band is not TAXI.
  - M (level): a CLIMB, DESCENT or APPROACH_LANDING band holds 120 s or more of level flight in one piece (the AltMSL range within 60 s on each side is 200 ft or less).
  - F (flicker): 8 or more bands under 60 s (not TAXI, not TAKEOFF) that start within 5 minutes.
- Result: 8 PASS, 12 FAIL. FAIL: 02, 03, 06, 07, 09, 10, 12, 13, 15, 16, 18, 20. E: 02, 09, 10. M: 02, 03, 06, 09, 10, 12, 16, 20. F: 07, 10, 13, 15, 18.
- Close calls: 06 (FAIL, about 121 s), 08 (PASS, about 113 s), 14 (PASS, about 109 s), 15 (FAIL), 19 (PASS). G2.5 does not depend on them: 02, 09 and 10 fail on E, which was read from the data, so at most 17 PASS.
- How it was measured: the band times and the lengths of level flight were measured on the plot images, so they are good to a few seconds. E was read from the data (`scripts/phase_diag.py`). The heights and speeds in the notes are rounded.
- Settings of this round: PLAN 4.4 values (configs/phases.yaml round 1, sha256 121c2d04610f).
