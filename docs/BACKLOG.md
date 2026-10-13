# BACKLOG
One line for each idea that is not in PLAN.md (PLAN 5.4). Format:

- YYYY-MM-DD | P<n> | idea in one sentence

The user reads this file after lock-P11 only.

- 2026-10-09 | P1 | Residualizer: with 5 knots at quantiles of c, a synthetic f(c) that bends sharply at small c left about 5 % extra residual variance; try more knots or knots in log c.
- 2026-10-11 | P2 | A length-bucketed batch sampler would cut the padding cost (a batch now pads to the longest flight in a random batch).
- 2026-10-11 | P2 | The phase ids could be stored in the flight cache (now the phase machine runs again every time a flight is loaded).
- 2026-10-13 | P2 | Table P2-A has no label for level flight below H_CRUISE_MIN_FT: the CLIMB or APPROACH_LANDING band goes on over a level leg (8 of the 20 round-1 plots). A new phase or a rule change needs the user's decision and a PLAN unlock.
- 2026-10-13 | P2 | Ground detection uses the height above the field of DEPARTURE, and TAXI can follow only the start, TAKEOFF and APPROACH_LANDING: a landing at a higher airport ends in APPROACH_LANDING (round-1 plots 02 and 09). A ground test from IAS and VSpd instead of h would fix it. Needs a PLAN unlock.
- 2026-10-13 | P2 | Round-1 plot 19 (Master Index 23868) ends 2323 ft below the field of departure. Check if it is a real landing at a much lower airport or an AltMSL fault.
- 2026-10-13 | P2 | The five defect counts of scripts/phase_rule2.py (E, M, F, L, T) could be a standing check for any later change of the phase code.
- 2026-10-13 | P2 | Round-2 plots 03, 10 and 14 end in CRUISE with the aircraft standing still: a gentle last descent never confirms APPROACH_LANDING, and TAXI cannot follow CRUISE (this is why the end errors rose with DEC-19). Allowing TAXI from any phase when IAS and h say 'on the ground' would likely fix them. Needs a PLAN unlock.
- 2026-10-13 | P2 | Level flight inside a CLIMB or DESCENT band (round 2 plots 08, 13, 15, 20: 113 to 221 s of level flight in one band, the M defect). DEC-21 does not treat it. Where the level stand is below H_CRUISE_MIN_FT (20 is at about 650 ft above the field) no condition of Table P2-A fits, so the band just goes on; I did not check that cause for 08, 13 and 15. Needs a PLAN change.
- 2026-10-13 | P2 | Height is measured from the field of the first 60 s. After a landing at a field H_CRUISE_MIN_FT or more above it, h is never below H_CRUISE_MIN_FT, so APPROACH_LANDING never starts; a second take-off from a higher field has no TAKEOFF and shows a short false CRUISE (tests/test_p2_phases_rev2.py). Revision 2 reaches TAXI from IAS and vertical speed, so the end of such a flight is right. Idea: set the field elevation again at each ground stop; the state stays a few numbers. Needs a PLAN change.
- 2026-10-14 | P2 | Broken records. In the 600 flights of Rule P3, 24 have IAS 0 in more than half of their rows, 7 never reach 40 kt and 2 have no altitude at the start (scripts/phase_diag3.py, DEC-22). The phase machine reads TAXI from IAS, so it cannot be right on them, in any revision. Idea: a data-quality flag in the loader, and a decision at P3 on whether to train on them. Needs a decision.
- 2026-10-14 | P2 | Revision 3 (DEC-23) caps TAXI at H_CRUISE_MIN_FT above the reference, so a stop at or above that height above the reference is not TAXI (flag E). In the 600 flights of Rule P3, 4 ended standing still 700 ft or more above the first field (0.7 %). Rule P4 reports how many E flights stop above the cap. Idea if it is more than a few: a cap measured from the last field in the climb, not from the reference. Needs a PLAN change.
