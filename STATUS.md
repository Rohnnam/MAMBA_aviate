# STATUS
Current phase: P10
Phase start date: 2026-11-20 (the user said go at 22:18 IST)
Time box (days): 8    Days used: 0

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P10.1 | DONE | P10.A, P10.A2 | Final F* and A0 on all DEV, seed 0 only (2 runs; AMD-3, DEC-74), 22 epochs each, no validation set. F* 0.89 GPU h (sha256 66d583e7745cb016), A0 0.60 GPU h (sha256 2ac930398aa9dda1). Weights in weights/, manifest weights/MANIFEST.json (DEC-75). |
| P10.2 | DONE | P10.A | Epoch count 22 = median 21.5 of the best epochs [22, 21, 28, 18] of the four F* DEV-fold runs (seed 0), rounded half up (docs/results/P10_epochs.json, DEC-74). No early stop. |
| P10.3 | DONE | P10.B | serve/state_store.py (SQLite): tables aircraft, flights, live_state, embeddings, maintenance; reports written once; FIFO of EMBED_FIFO; finish_flight and record_maintenance are one transaction each (DEC-76 (i)). Not wired to an API yet (P10C). |
| P10.4 | TODO | | serve/api.py (FastAPI) with the endpoints of CONTEXT 11.3. |
| P10.5 | TODO | | The upload endpoint validates channels against channels_ngafid.yaml; HTTP 422 with the list of missing channels. |
| P10.6 | TODO | | WebSocket: one row per message; a score each WS_SCORE_INTERVAL_S seconds; end_of_flight makes the FlightReport. |
| P10.7 | TODO | | The maintenance endpoint stores the event and clears live_state of the aircraft (D1, D2). |
| P10.8 | DONE | P10.B | grounding/report.py: FlightReport (pydantic) with all fields of CONTEXT 11.4 and a fixed-template summary; the status is computed with Table P8-A (DEC-76). G10.1 is run on the reports of the service (P10C, P10E). |
| P10.9 | TODO | | serve/dashboard.py (Streamlit) with the pages of CONTEXT 11.5. |
| P10.10 | TODO | | docker/Dockerfile.gpu, docker/Dockerfile.cpu, docker/compose.yaml (services api, dashboard). |
| P10.11 | TODO | | scripts/e2e.py: start compose, upload 3 DEV flights, stream 1 DEV flight, check all reports. |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G10.1 | GATE | not run | 0 | |
| G10.2 | GATE | not run | 0 | |
| G10.3 | GATE | not run | 0 | |
| G10.4 | GATE | not run | 0 | |
| G10.5 | GATE | not run | 0 | |
| R10.1 | RECORD | not run | 0 | |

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
- P9 is locked (tag lock-P9, record `locks/P9.md`). The P9 task table is in the git history before the lock commits.
