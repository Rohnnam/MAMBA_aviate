# STATUS
Current phase: P5
Phase start date: 2026-10-21
Time box (days): 10    Days used: 17 (calendar days since 2026-10-21; DEC-41)

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P5.1 | DONE | 3693d14 | stage 1: A3x_d64_w128_m1_lr1e-3_dev0_s0 selected by Rule S (DEC-39) |
| P5.2 | DONE | c2be3fe | stage 2: A3x_d64_w512_m1_lr1e-3_dev0_s0 selected by Rule S (DEC-40) |
| P5.3 | IN_PROGRESS | c2be3fe | stage 3 runner ready; batch size of the mamba2 model to be measured; run not started |
| P5.4 | TODO | | |
| P5.5 | TODO | | |
| P5.6 | TODO | | |
| P5.7 | TODO | | |
| P5.8 | TODO | | |
| P5.9 | TODO | | |
| P5.10 | TODO | | |
| P5.11 | TODO | | |
| P5.12 | TODO | | |
| P5.13 | TODO | | |
| P5.14 | TODO | | |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G5.1 | GATE | not run | 0 | |
| G5.2 | GATE | not run | 0 | |
| G5.3 | GATE | not run | 0 | |
| G5.4 | GATE | not run | 0 | |
| R5.1 | RECORD | not run | 0 | |
| R5.2 | RECORD | not run | 0 | |
| R5.3 | RECORD | not run | 0 | |
| R5.4 | RECORD | not run | 0 | |
| R5.5 | RECORD | not run | 0 | |

## Fallbacks applied
- none

## Blockers
- none. Time box of P5 is over: the user said to continue on 2026-11-06 (DEC-41). Budget: the projection is above 150 hours (DEC-38). Reductions of PLAN 5.7 wait for the real hours after stage 3. The third reduction conflicts with Rule I (raise with the user then).

## Backlog lines added this session
- 0

## Earlier phases
- P3 is locked (tag lock-P3, record `locks/P3.md`). The P3 task table is in the git history before the lock commit.
- P4 is locked (tag lock-P4, record `locks/P4.md`). The P4 task table is in the git history before the lock commit.
