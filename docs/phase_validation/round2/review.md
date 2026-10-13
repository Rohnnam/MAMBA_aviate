# Phase review, round 2

P2.14. This file is yours. Write PASS or FAIL in the last column for each plot. Nothing else is needed.
G2.5 passes with 18 PASS or more of 20.

How to look at a plot: the three traces are AltMSL, IAS, and VSpd. The coloured bands are the phases the code gives.
Mark PASS if the bands fit what the traces show:
- TAXI while the aircraft is slow and on the ground (IAS under the dashed line, height near 0).
- TAKEOFF from the start of the roll until about 300 ft above the field.
- CLIMB while it climbs above that. CRUISE while it is level and higher than 700 ft above the field.
- DESCENT while it descends above 700 ft above the field. APPROACH_LANDING while it descends below that.
- The order is plausible, and no band flickers on and off.
This list is how Claude reads Table P2-A. Your own judgement decides PASS or FAIL.

Thresholds of this round: `configs/phases.yaml` (round 2, sha256 f3e9f0f90ffb). The values are in `meta.json`.

| # | File | Master Index | PASS or FAIL | Note |
|---|---|---|---|---|
| 01 | plot_01_30174.png | 30174 | | |
| 02 | plot_02_12125.png | 12125 | | |
| 03 | plot_03_11197.png | 11197 | | |
| 04 | plot_04_30616.png | 30616 | | |
| 05 | plot_05_17385.png | 17385 | | |
| 06 | plot_06_20595.png | 20595 | | |
| 07 | plot_07_19223.png | 19223 | | |
| 08 | plot_08_32224.png | 32224 | | |
| 09 | plot_09_21360.png | 21360 | | |
| 10 | plot_10_21721.png | 21721 | | |
| 11 | plot_11_7554.png | 7554 | | |
| 12 | plot_12_26125.png | 26125 | | |
| 13 | plot_13_21247.png | 21247 | | |
| 14 | plot_14_3147.png | 3147 | | |
| 15 | plot_15_18793.png | 18793 | | |
| 16 | plot_16_4719.png | 4719 | | |
| 17 | plot_17_27901.png | 27901 | | |
| 18 | plot_18_17036.png | 17036 | | |
| 19 | plot_19_23868.png | 23868 | | |
| 20 | plot_20_3751.png | 3751 | | |
