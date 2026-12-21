# STATUS
Current phase: P11
Phase start date: 2026-12-20
Time box (days): 5    Days used: 2

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P11.1 | DONE | P11.A | CAUTION: do this task one time only. Evaluate the final F* and A0 on HOLDOUT: E1 metrics, conformal coverage and mean set size, status counts with the locked thresholds, attribution fractions. (AMD-3: one seed, no spread.) Tools installed (P11A, DEC-88); the HOLDOUT has not been opened. One run on the HOLDOUT (DEC-88); one seed, no spread. Numbers in docs/results/P11_holdout.json and P11_holdout.md. |
| P11.2 | DONE | P11.B | docs/results.md with all tables; the run ID for each number. docs/results.md made by scripts/make_results.py from docs/results/*.md (DEC-89); every block has its run IDs and data files. |
| P11.3 | DONE | P11.B | scripts/trace.py: each number in docs/results.md has a run ID with a metrics file. scripts/trace_results.py (G11.1 PASS; renamed from scripts/trace.py in P11.E, DEC-92); tests/test_p11b_trace.py (DEC-89). |
| P11.4 | DONE | P11.B | scripts/claims.py: each claim status from Table P11-A. scripts/claims.py; tests/test_p11b_claims.py. Statuses are in docs/results/P11_claims.json. G11.2 needs the README (P11.6). |
| P11.5 | DONE | P11.C | One literature check, at most 1 day. README text only; no change to experiments. docs/lit_check_P11_5.md (DEC-90): no paper found that does Claim 1 or Claim 3; five references of CONTEXT 14 need a wording fix. |
| P11.6 | DONE | P11.C | README.md: summary, cited and claimed work (CONTEXT 14), claim statuses, Rule C1 finding, results summary, run instructions. README.md and LICENSE (MIT); claims block checked by scripts/claims.py --check README.md; tests/test_p11c_readme.py (DEC-90). |
| P11.7 | DONE | be4d411 | Tag v1.0, push to GitHub, publish the images to GHCR. CPU images ghcr.io/rohnnam/fleetstate-api:cpu and fleetstate-dashboard:cpu published and public (DEC-91); .gitignore lines added. Done 2026-12-21: tag v1.0 (and lock-P11) on be4d411; main and 14 tags pushed to https://github.com/Rohnnam/MAMBA_aviate (public); images pushed by the user (package P11D, DEC-91). |
| P11.8 | DONE | P11.F | Give docs/BACKLOG.md to the user. A v2 is a new plan. docs/BACKLOG.md (19 lines, 12 ideas, from P1, P2) given to the user on 2026-12-21 after lock-P11. A v2 is a new plan; v1 is not changed. |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G11.1 | GATE | PASS | 0 | docs/results/P11_trace.json (sha256 57b74f0e0a7b7c83); 21 blocks |
| G11.2 | GATE | PASS | 0 | python scripts/claims.py --check README.md; README.md sha256 65fd4abe02894058 |
| R11.1 | RECORD | HOLDOUT, 2290 flights, one seed, no spread (fp32). F*: AUROC 0.8413, BA 0.7653, F1 0.7591, issue macro-F1 0.3602. A0: AUROC 0.8304, BA 0.7633, F1 0.7600, issue macro-F1 0.4155. Flag sets coverage 0.9314, mean size 1.460; issue sets coverage 0.9475, mean size 9.839 of 19. Binary-task class audit PASS; flight statuses VALIDATED/CONTEXT-DRIVEN/INCONCLUSIVE 2235/3/52 of 2290. | 0 | docs/results/P11_holdout.json (sha256 c5e7371e42ff67fc) |

## Fallbacks applied
- none

## Blockers
- none

## Backlog lines added this session
- 0

## P10 task and check rows (as at the lock of P10; the record of the checks is `locks/P10.md`)
### Tasks of P10
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P10.1 | DONE | P10.A, P10.A2 | Final F* and A0 on all DEV, seed 0 only (2 runs; AMD-3, DEC-74), 22 epochs each, no validation set. F* 0.89 GPU h (sha256 66d583e7745cb016), A0 0.60 GPU h (sha256 2ac930398aa9dda1). Weights in weights/, manifest weights/MANIFEST.json (DEC-75). |
| P10.2 | DONE | P10.A | Epoch count 22 = median 21.5 of the best epochs [22, 21, 28, 18] of the four F* DEV-fold runs (seed 0), rounded half up (docs/results/P10_epochs.json, DEC-74). No early stop. |
| P10.3 | DONE | P10.B | serve/state_store.py (SQLite): tables aircraft, flights, live_state, embeddings, maintenance; reports written once; FIFO of EMBED_FIFO; finish_flight and record_maintenance are one transaction each (DEC-76 (i)). Not wired to an API yet (P10C). |
| P10.4 | DONE | P10.C | serve/api.py (FastAPI): POST /v1/aircraft/{id}/flights, WS /v1/aircraft/{id}/stream, POST .../maintenance, GET .../state, GET .../reports, GET /v1/fleet, GET /v1/health (CONTEXT 11.3); serve/engine.py, serve/ingest.py, serve/flightlog.py (DEC-77). Run: uvicorn serve.api:app. |
| P10.5 | DONE | P10.C | serve/ingest.py: channels are checked against channels_ngafid.yaml; HTTP 422 with {message, missing_channels} (DEC-77 (d)). |
| P10.6 | DONE | P10.C | WebSocket: one row per message (array or object); a score every WS_SCORE_INTERVAL_S rows; end_of_flight makes the FlightReport; a cut stream keeps a checkpoint, no resume (DEC-77 (e)). |
| P10.7 | DONE | P10.C | Maintenance endpoint: stores the event and clears live_state in one transaction; 409 while a stream of that aircraft is active (DEC-77 (k)). |
| P10.8 | DONE | P10.B | grounding/report.py: FlightReport (pydantic) with all fields of CONTEXT 11.4 and a fixed-template summary; the status is computed with Table P8-A (DEC-76). G10.1 is run on the reports of the service (P10C, P10E). |
| P10.9 | DONE | P10.D | serve/dashboard.py (Streamlit; pages Fleet, Aircraft, Audit) and serve/dashdata.py (its data layer), DEC-78. Run: FLEETSTATE_API=http://127.0.0.1:8000 streamlit run serve/dashboard.py. P10.I (DEC-85, DEC-86): the dashboard service of the Docker images runs the web UI (serve/webui, DEC-83, DEC-84) and not this Streamlit app; this app stays in the repository as the engineering view and compose does not start it. |
| P10.10 | DONE | P10.E, P10.F | docker/Dockerfile.cpu, docker/Dockerfile.gpu, docker/compose.yaml and docker/compose.gpu.yaml (services api, dashboard), .dockerignore; DEC-79, DEC-80. The CPU images were built and ran from a clean clone (G10.4). The GPU image was built (14828451713 bytes) and its mamba_ssm and causal_conv1d import without a GPU; it has never been run (G10.5 skipped). P10.I (DEC-85): the dashboard service runs the web UI (port 8502, health check /healthz); the CPU images were built again and ran from a clean clone, 31 of 31 checks (docs/results/P10I_e2e_cpu.json, G10.4, DEC-86). The GPU image was not rebuilt with these lines. |
| P10.11 | DONE | P10.E, P10.F | scripts/e2e.py (run, build, compare, check), tests/test_p10e_e2e.py, tests/test_p10f_record.py. G10.4: python scripts/e2e.py run --variant cpu from a fresh clone, 27 of 27 checks passed (docs/results/P10E_e2e_cpu.json). P10.F: the build of the gpu image no longer asks for the NVIDIA runtime; progress lines before uploads and the stream (DEC-80 (e)). P10.I (DEC-85): web_ui_checks (6 checks, GET only) and the argument --dashboard-kind; G10.4 again with the images that run the web UI: python scripts/e2e.py run --variant cpu from a fresh clone, 31 of 31 checks passed (docs/results/P10I_e2e_cpu.json, DEC-86). |

### Checks of P10
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G10.1 | GATE | PASS | 0 | docs/results/P10E_e2e_cpu.json: the 4 reports of the end-to-end run (3 uploads, 1 stream) agree with the FlightReport schema, real service, real F*; tests/test_p10b_report.py checks 784 made-up reports (DEC-80 (b)). Second time: the 4 reports of the run with the images that run the web UI agree with the schema too (docs/results/P10I_e2e_cpu.json, DEC-86). |
| G10.2 | GATE | PASS | 0 | tests/test_p10c_api.py (TestClient and a real uvicorn server with a WebSocket client), tests/test_p10c_engine.py, tests/test_p10c_ingest.py; toy model (DEC-77 (o)) |
| G10.3 | GATE | PASS | 0 | docs/results/P10C_wiring.json: relative error 0.000e+00 on one real DEV flight with the real F* (limit TOL_REL_EQUIV 1.0e-03); tests give 0.0 with the toy model |
| G10.4 | GATE | PASS | 0 | docs/results/P10E_e2e_cpu.json (sha256 ff93b7a7cf0b236d): scripts/e2e.py run --variant cpu in a fresh git clone at commit bda101a, tracked files clean, 27 of 27 checks; CPU variant only (DEC-79 (h), DEC-80 (a)). For the images as they are after DEC-85 (the web UI is the dashboard): docs/results/P10I_e2e_cpu.json (sha256 a121586bdad42f7a): scripts/e2e.py run --variant cpu in a fresh git clone at commit f0f39b3, tracked files clean, 31 of 31 checks; CPU variant only (DEC-86). The record above is the run with the Streamlit dashboard. |
| G10.5 | GATE | skipped | 0 | docs/results/P10E_g105.json: no NVIDIA container toolkit in Docker, so the GPU image was not run (built, 14828451713 bytes); the CPU side is on file (DEC-79 (i), DEC-80 (f)). |
| R10.1 | RECORD | CPU: upload 180, 186, 159 s per flight (1477, 1492, 1400 rows), stream 181 s, compose up 19 s; images 1.97 GB (CPU), 14.83 GB (GPU, built, never run); GPU processing time not measured | 0 | docs/results/P10E_e2e_cpu.json: one run, one computer, no spread (DEC-80 (c), (d)). Second record, images that run the web UI (DEC-85): upload 173, 186, 156 s per flight (1477, 1492, 1400 rows), stream 179 s, compose up 14 s, images 1.98 GB each (docs/results/P10I_e2e_cpu.json, DEC-86). |

## Earlier phases
- P3 is locked (tag lock-P3, record `locks/P3.md`). The P3 task table is in the git history before the lock commit.
- P4 is locked (tag lock-P4, record `locks/P4.md`). The P4 task table is in the git history before the lock commit.
- P5 is locked (tag lock-P5, record `locks/P5.md`). The P5 task table is in the git history before the lock commit.
- P6 is locked (tag lock-P6, record `locks/P6.md`). The P6 task table is in the git history before the lock commit.
- P7 is locked (tag lock-P7, record `locks/P7.md`). The P7 task table is in the git history before the lock commit.
- P8 is locked (tags lock-P8a and lock-P8b, records `locks/P8a.md` and `locks/P8b.md`). The P8 task table is in the git history before the lock commits.
- P9 is locked (tag lock-P9, record `locks/P9.md`). The P9 task table is in the git history before the lock commits.
- P10 is locked (tag lock-P10, record `locks/P10.md`). Its task and check rows are kept in the section above.

## Lock of P11
- P11 is locked (tag lock-P11, tag v1.0, record `locks/P11.md`). P11.7 (push to GitHub, GHCR) and P11.8 (docs/BACKLOG.md) are still TODO in the table above until they are done. STATUS.md is not part of the lock, so they are recorded here without an unlock.

## After the lock of P11 (2026-12-21)
- The tags lock-P0 to lock-P11 and v1.0 are on GitHub (v1.0 and lock-P11 on be4d411); the branch p10h-frontend stays local.
- Images (CPU only): ghcr.io/rohnnam/fleetstate-api:cpu sha256:22b4ef9ba3b20d35905f27605e19fb4e09f31c1067032071129ac55d9e0c3986; ghcr.io/rohnnam/fleetstate-dashboard:cpu sha256:5273c3e8b5a2956026497025a0d0ac48d4a82e8414f75132cf043b74c79d5355 (built at P10, not rebuilt at v1.0).
- Only STATUS.md and docs/decisions.md may change after the lock (DEC-93 (a)). Anything else is the unlock procedure (PLAN 5.3), or a new plan (v2).

## Unlock 01 of P11 (2026-12-21)
- README.md written again as plain documentation (locks/UNLOCK-01.md, DEC-94). Tags lock-P11.u01 and v1.0.1 on the unlock commit; lock-P11 and v1.0 stay on be4d411.
- README.md sha256 e94219f3963fa86d -> 65fd4abe02894058. No result value, code, test or image changed. The paths in docs/results/P10E_e2e_cpu.json and P10I_e2e_cpu.json were not changed (DEC-94 (d)).
