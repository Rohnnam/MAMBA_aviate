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
| 01 | plot_01_30174.png | 30174 | PASS |  |
| 02 | plot_02_12125.png | 12125 | FAIL | E: ends in APPROACH_LANDING 278 ft above the field of departure, standing still. M: about 266 s of level flight inside APPROACH_LANDING. |
| 03 | plot_03_11197.png | 11197 | FAIL | E: ends in CRUISE, standing still. The last descent is gentle, so APPROACH_LANDING never starts, and TAXI cannot follow CRUISE. |
| 04 | plot_04_30616.png | 30616 | PASS |  |
| 05 | plot_05_17385.png | 17385 | PASS |  |
| 06 | plot_06_20595.png | 20595 | PASS | Pattern flight (the peaks are about 750 ft above the field). CRUISE also holds some slow descents below H_CRUISE_MIN_FT, as Table P2-A gives it. None of E, M, F. |
| 07 | plot_07_19223.png | 19223 | PASS | The busiest stretch (minutes 47 to 61) has at most 5 bands under 60 s within 5 minutes (the limit is 8). |
| 08 | plot_08_32224.png | 32224 | PASS | Close call: about 113 s of level flight inside DESCENT (the limit is 120 s). |
| 09 | plot_09_21360.png | 21360 | FAIL | E: ends in DESCENT 654 ft above the field of departure, standing still. M: about 184 s of level flight inside DESCENT. |
| 10 | plot_10_21721.png | 21721 | FAIL | E: ends in CRUISE, standing still (the last descent is gentle). |
| 11 | plot_11_7554.png | 7554 | PASS |  |
| 12 | plot_12_26125.png | 26125 | PASS | Pattern flight, like 06: CRUISE holds the legs at about 800 ft above the field. None of E, M, F. |
| 13 | plot_13_21247.png | 21247 | FAIL | M: about 221 s of level flight inside CLIMB (around minute 143). At most 6 bands under 60 s within 5 minutes. |
| 14 | plot_14_3147.png | 3147 | FAIL | E: ends in CRUISE, standing still for about 12 minutes (the last descent is gentle). PASS in round 1. |
| 15 | plot_15_18793.png | 18793 | PASS | Close call: a CLIMB band of 114 s that is all level (the limit is 120 s), and at most 6 bands under 60 s within 5 minutes (the limit is 8). |
| 16 | plot_16_4719.png | 4719 | PASS |  |
| 17 | plot_17_27901.png | 27901 | PASS |  |
| 18 | plot_18_17036.png | 17036 | PASS |  |
| 19 | plot_19_23868.png | 23868 | PASS | The record ends in TAXI but 2323 ft below the field of departure (see docs/BACKLOG.md). |
| 20 | plot_20_3751.png | 3751 | FAIL | M: about 211 s of level flight inside DESCENT, about 650 ft above the field (below H_CRUISE_MIN_FT, so no label fits). |

## Reviewer (round 2)

- Reviewer: Claude, 2026-10-13, as the user asked (DEC-17). Claude also wrote the phase code, so this is not an independent review. The user checks the AltMSL traces with the phase bands at the end of P2.
- The same three defects and the same limits as round 1 (DEC-18). The limits were not changed after seeing round 2.
  - E (end): the aircraft stands still at the end of the record and the last band is not TAXI.
  - M (level): a CLIMB, DESCENT or APPROACH_LANDING band holds 120 s or more of level flight in one piece (the AltMSL range within 60 s on each side is 200 ft or less).
  - F (flicker): 8 or more bands under 60 s (not TAXI, not TAKEOFF) that start within 5 minutes.
- Result: 13 PASS, 7 FAIL. FAIL: 02, 03, 09, 10, 13, 14, 20. E: 02, 03, 09, 10, 14. M: 02, 09, 13, 20. F: none. Round 1 had 8 PASS.
- Changes from round 1: FAIL to PASS: 06, 07, 12, 15, 16, 18. PASS to FAIL: 14 (it now ends in CRUISE).
- Close calls: 08 (PASS, about 113 s of level flight) and 15 (PASS, a CLIMB band of 114 s that is all level). G2.5 does not depend on them: 02, 03, 09, 10, 14 fail on E, so at most 15 PASS.
- How it was measured: the band times and the lengths of level flight were measured on the plot images (good to a few seconds). The Rule P2 report printed data-based defect letters for these 20 flights; they name the same 7 flights with the same letters.
- Settings of this round: configs/phases.yaml round 2, source DEC-19, sha256 f3e9f0f90ffb (CONFIRM_S 15, H_CRUISE_MIN_FT 700, the other values as PLAN 4.4).
