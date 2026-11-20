# STATUS
Current phase: P9
Phase start date: 2026-11-20
Time box (days): 7    Days used: 1

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P9.1 | DONE | 30cd057 | grounding/issue_map.yaml: 19 entries, one per class (DEC-68). |
| P9.2 | DONE | 30cd057, a50752c | Drafts of ata_chapter, expected_channels and ntsb_codes; the codes are those of DEC-71. |
| P9.3 | DONE | 89f11a6 | USER TASK: POH section and page entered by a Claude Code run at the user's request; verified: true set by the user for 19 of 19 (DEC-72). |
| P9.4 | DONE | 89f11a6 | USER TASK: four limits from POH Section 2 p. 2-5, entered by a Claude Code run at the user's request and approved by the user (DEC-72). |
| P9.5 | DONE | 30cd057 | Schema of grounding/envelopes_c172s.yaml and the checker grounding/envelopes.py (no limit values from the schema package). |
| P9.6 | DONE | de96811, a50752c, 800d2a6 | NTSB export, exploration and counts per class: grounding/ntsb.py, ntsb_explore.py, ntsb_counts.py (DEC-70, DEC-71). |
| P9.7 | DONE | 5b88166 | grounding/conformal.py: APS, LAC, split conformal for RUL (DEC-69). |
| P9.8 | DONE | 5b6d348 | N-CMAPSS EVAL coverage (R9.1). |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G9.1 | GATE | PASS (docs/results/P9_g91.json: 8 cells, mean coverage 0.8994 to 0.9014, window [0.88, 0.92], 1000 trials per cell) | 0 | docs/results/P9_g91.json |
| G9.2 | GATE | PASS (grounding/issue_map.yaml: 19 of 19 entries have verified: true; 18 entries have a POH section and page; shape problems: 0) | 0 | grounding/issue_map.yaml |
| G9.3 | GATE | PASS (grounding/envelopes_c172s.yaml: enabled true, 4 limits) | 0 | grounding/envelopes_c172s.yaml |
| G9.4 | GATE | PASS (tests/test_p9a_report_fields.py: 26 passed) | 0 | tests/test_p9a_report_fields.py |
| R9.1 | RECORD | docs/results/P9_conformal.json: EVAL coverage 0.8416 against target 0.900 over 202 cycles of units 11, 14, 15; mean interval width 28.274 | 0 | |
| R9.2 | RECORD | docs/results/P9_ntsb.json: 2123 aircraft records in 2110 events (rule cessna172_fixed_gear_family/1), database avall.zip with the .mdb dated 2026-11-01, downloaded 2026-11-20 | 0 | |

## Fallbacks applied
- none

## Blockers
- none

## Backlog lines added this session
- 0

## Earlier phases
- P3 is locked (tag lock-P3, record `locks/P3.md`). The P3 task table is in the git history before the lock commit.
- P4 is locked (tag lock-P4, record `locks/P4.md`). The P4 task table is in the git history before the lock commit.
- P5 is locked (tag lock-P5, record `locks/P5.md`). The P5 task table is in the git history before the lock commit.
- P6 is locked (tag lock-P6, record `locks/P6.md`). The P6 task table is in the git history before the lock commit.
- P7 is locked (tag lock-P7, record `locks/P7.md`). The P7 task table is in the git history before the lock commit.
- P8 is locked (tags lock-P8a and lock-P8b, records `locks/P8a.md` and `locks/P8b.md`). The P8 task table is in the git history before the lock commits.
