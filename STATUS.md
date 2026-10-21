# STATUS
Current phase: P4
Phase start date: 2026-10-18
Time box (days): 10    Days used: 4

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P4A.1 | DONE | 7c03fb6 | models/fleetstate.py, models/ssm_block.py; DEC-31 |
| P4A.2 | DONE | 7c03fb6 | health stack input in models/fleetstate.py |
| P4A.3 | DONE | 7c03fb6 | heads read R of the health stack only |
| P4A.4 | DONE | 7c03fb6 | registered as A1 by autoload (DEC-29); train_ngafid.py not changed |
| P4B.1 | DONE | 2d7bc20 | models/swa.py; DEC-32; memory fix b7fc9b4 (DEC-33); A2 trains at batch size 16 |
| P4B.2 | DONE | 2d7bc20 | ring buffer step mode in models/swa.py |
| P4B.3 | DONE | 2d7bc20 | A2 in models/fleetstate.py: SWA after health blocks 2 and 4 |
| P4C.1 | DONE | c1e3233 | dt_phase table in every block of both stacks; DEC-34 |
| P4C.2 | DONE | c1e3233 | subclass of mamba_ssm.Mamba (selective_scan_fn path) in models/ssm_block.py; step path adds the same bias |
| P4C.3 | DONE | c1e3233 | not needed: P4C.2 is complete with the mamba_ssm path |
| P4D.1 | DONE | af21f60 | config key ssm: mamba1 | mamba2 (FleetState, SSMBlock); models A2_mamba2, A3_mamba2; DEC-35 |
| P4D.2 | DONE | af21f60 | e_p of shape (6, nheads) in every block; headdim 16, state size 64; DEC-35 |
| P4E.1 | DONE | 521b548 | models/streaming.py: StateBundle (SSM and conv state, SWA ring buffers, running sum and count, phase machine state, model hash, step count); DEC-36 |
| P4E.2 | DONE | 521b548 | StreamingModel.step(row, bundle) -> (output, bundle); phase made by PhaseMachine.step from raw AltMSL, IAS, VSpd |
| P4E.3 | DONE | 521b548 | StreamingModel.finalize(bundle) -> R (running mean of the health-stack output) |
| P4E.4 | DONE | 521b548 | serialize (torch.save to a byte buffer) and deserialize (weights_only, model hash, phase hash, shapes checked) |
| P4E.5 | DONE | 521b548 | new_bundle() = the zero state; reset at the start of each flight (D1, D20) |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G4A.1 | GATE | PASS (hooks: heads get the pooled health-stack output only) | 0 |  |
| G4A.2 | GATE | PASS (operational channel indices not in the raw health input) | 0 |  |
| G4A.3 | GATE | PASS (max rel err h 6.78e-07, R 1.88e-06 on 5 real flights) | 0 |  |
| G4A.4 | GATE | PASS (loss 3.1112 to 1.4716 in 100 steps) | 0 | P4A_g4a4_A1 |
| G4B.1 | GATE | PASS (layer output rel err 9.26e-07, attention branch 1.31e-06, length 3W = 384; rerun with the memory fix) | 0 | |
| G4B.2 | GATE | PASS (max diff at t >= p+W: parallel 0.0e+00, step 0.0e+00; rerun with the memory fix) | 0 | |
| G4B.3 | GATE | PASS (max rel err h 4.96e-07, R 2.49e-06 on 5 real flights; rerun with the memory fix) | 0 | |
| G4C.1 | GATE | PASS (max rel err h 4.52e-07, R 1.78e-06 on 5 real flights, random e_p, effect/error 1422) | 0 | |
| G4C.2 | GATE | PASS (all 6 e_p tables have a non-zero gradient) | 0 | |
| G4C.3 | GATE | PASS (A3 with e_p = 0 vs A2: max rel err h 0.00e+00, R 0.00e+00) | 0 | |
| R4C.1 | RECORD | 1.544 (epoch time A3 / A2, batch size 16, peak GPU MB A2 2689, A3 3598) | 0 | |
| G4D.1 | GATE | PASS in real fp32 kernels, attempt 2 (A3_mamba2: max rel err h 1.80e-05, R 2.11e-06 on 5 real flights, random e_p, effect/error 43842). Attempt 1 failed: h 2.9e-3, TF32 in the kernels, DEC-35 | 1 | P4D_checks_run1.json |
| G4D.2 | GATE (own addition, DEC-35) | PASS (e_p shape (6, 8) in all 6 blocks, all have a non-zero gradient) | 0 | |
| G4D.3 | GATE (own addition, DEC-35) | PASS (A3_mamba2 with e_p = 0 vs A2_mamba2: max rel err h 0.00e+00, R 0.00e+00) | 0 | |
| I4D.1 | RECORD | A3_mamba2 trains 20 steps at batch size 16, peak GPU MB 4170 (first run, training settings) | 0 | |
| R4D.1 | RECORD | 0.955 (epoch time A3_mamba2 / A3, batch size 16, peak GPU MB A3 3598, A3_mamba2 4170; first run) | 0 | |
| G4E.1 | GATE | PASS (A3, random e_p: max rel err R 1.78e-06, binary logit 1.05e-05, issue logits 1.73e-06 on 5 real DEV flights; phase ids equal to the training path: True) | 0 | P4E_checks.json |
| G4E.2 | GATE | PASS (break at the middle of 5 real flights, serialize, deserialize, continue: final bundle and R bit for bit equal) | 0 | P4E_checks.json |
| G4E.3 | GATE | PASS (serialized size 198162 bytes after 1,000, 5,000 and 20,000 steps; also the same at 0 steps: True) | 0 | P4E_checks.json |
| R4E.1 | RECORD | serialized StateBundle bytes: A3_d64 198162, A3_d128 387858, A3_mamba2_d64 354898, A3_mamba2_d128 692050 | 0 | P4E_checks.json |

## Fallbacks applied
- none

## Blockers
- none

## Backlog lines added this session
- 0

## Earlier phases
- P3 is locked (tag lock-P3, record `locks/P3.md`). The P3 task table is in the git history before the lock commit.
