# FleetState

Streaming health monitoring for aircraft sensor data. A small Mamba model scores each flight, and an audit layer reports whether that score can be trusted for the flight. The system runs as a FastAPI service with a read-only web UI, packaged in Docker for CPU.

It is a deployed system with a benchmark attached, not a research paper. One of the four research claims is NOT SUPPORTED and one is PARTIAL; see [Claim status](#claim-status).

## Contents

- [Status](#status)
- [Quick start](#quick-start)
- [Overview](#overview)
- [API](#api)
- [Claim status](#claim-status)
- [Results](#results)
- [How the numbers are checked](#how-the-numbers-are-checked-and-what-that-does-not-show)
- [Limits](#limits)
- [Checking the numbers without retraining](#checking-the-numbers-without-retraining)
- [Repository layout](#repository-layout)
- [Related work](#related-work)
- [Provenance and licence](#provenance-and-licence)

## Status

Release v1.0. The service works and is tested end to end (Claim 4). The probe bench works (Claim 1). The audit layer caught 2 of 4 planted shortcuts and abstained on the other 2; it never called a planted shortcut valid (Claim 3, PARTIAL). The study of collateral erasure did not come out (Claim 2, NOT SUPPORTED). On the N-CMAPSS test engines, the model's state did not carry health information that the probe could read beyond elapsed cycles and flight profile (Rule C1 is FALSE). The flight classifier is decent (HOLDOUT AUROC 0.8413) and not clearly better than a plain one-stack Mamba baseline (0.8304).

The statuses below are computed by `scripts/claims.py` from the result files. `python scripts/claims.py --check README.md` compares this table with that output (gate G11.2).

<!-- claims:begin -->
| Claim | Name | Status |
|---|---|---|
| 1 | Probe bench | SUPPORTED |
| 2 | Collateral erasure | NOT SUPPORTED |
| 3 | Real-data audit | PARTIAL |
| 4 | Service | SUPPORTED |
<!-- claims:end -->

## Quick start

Requirements: Docker with Compose. The weights are in the repository (`weights/`). The first build downloads packages and needs about 10 GB of free disk.

```
git clone https://github.com/Rohnnam/MAMBA_aviate.git
cd MAMBA_aviate
docker compose -f docker/compose.yaml up --build
```

| Service | Address |
|---|---|
| API | `http://127.0.0.1:8000` |
| Web UI | `http://127.0.0.1:8502` |

Ports are bound to 127.0.0.1. Change them with `FLEETSTATE_API_PORT` and `FLEETSTATE_DASHBOARD_PORT`.

### Prebuilt CPU images

Prebuilt CPU images are published: `ghcr.io/rohnnam/fleetstate-api:cpu` and `ghcr.io/rohnnam/fleetstate-dashboard:cpu`. They are the images of the end-to-end run (same Dockerfile and code as the compose build), built once on the author's machine and never run on a GPU. To use them instead of building, pull them, give them the local names, and start compose without `--build`:

```
docker pull ghcr.io/rohnnam/fleetstate-api:cpu
docker pull ghcr.io/rohnnam/fleetstate-dashboard:cpu
docker tag ghcr.io/rohnnam/fleetstate-api:cpu fleetstate-api:cpu
docker tag ghcr.io/rohnnam/fleetstate-dashboard:cpu fleetstate-dashboard:cpu
docker compose -f docker/compose.yaml up
```

The weights still come from the `weights/` folder of the clone. No GPU image is published. The GPU variant (`docker/compose.gpu.yaml`) needs the NVIDIA container toolkit and was never run.

A clean clone holds no flights, so the UI starts empty. Flights go in through the API (CSV or parquet with the channel columns, 50,000 rows and 64 MiB at most). The NGAFID data must be downloaded separately (Zenodo DOI below). `scripts/e2e.py` runs the whole end-to-end check and needs `--cache-dir` with the local NGAFID cache.

Tested on 2026-12-21 from an anonymous clone at the v1.0 tag: the lock hashes (918 paths), G11.1, G11.2 and the weights check passed; both images were pulled without a login and their digests matched the published ones; compose started from the pulled images without `--build`; the health and fleet endpoints and the web UI answered. Uploading a flight through that clone was not part of this test.

## Overview

| Part | Description |
|---|---|
| Data | NGAFID (Zenodo DOI 10.5281/zenodo.6624956): 23 sensor channels per flight, a label "before maintenance or after", and 19 issue classes. The benchmark subset has 11,446 flights: 9,156 development flights (DEV, four folds) and 2,290 flights that were sealed until the end (HOLDOUT). For the health study, NASA N-CMAPSS (DS02), a simulated turbofan data set with known component health. |
| Model F\* | Mamba-1, two stacks (one for context, one for health), 208,980 parameters. It runs on a whole flight at once (training) or one row at a time (service), with a state of 65,066 bytes that does not grow. |
| Baseline A0 | A one-stack Mamba with 135,188 parameters. |
| Audit layer | For each flag the service also says whether the flag looks driven by the monitoring channels (VALIDATED), by the operating context (CONTEXT-DRIVEN), or that it cannot tell (INCONCLUSIVE). Thresholds were calibrated on seven planted failures and then locked. |
| Service | FastAPI service plus a read-only web UI, in Docker. Each flight returns a report: score, flag with a conformal set, issue classes, audit status, phases, envelope checks, and grounding references (section numbers only; no manual text is copied). |

## API

The routes are defined in `serve/api.py`.

| Route | Purpose |
|---|---|
| `GET /v1/health` | Service health and model hashes |
| `GET /v1/fleet` | Latest status per aircraft |
| `GET /v1/aircraft/{aircraft_id}/state` | State metadata |
| `GET /v1/aircraft/{aircraft_id}/reports` | Past flight reports |
| `POST /v1/aircraft/{aircraft_id}/flights` | Upload one flight; returns the report |
| `POST /v1/aircraft/{aircraft_id}/maintenance` | Log a maintenance event |
| `WebSocket /v1/aircraft/{aircraft_id}/stream` | Stream rows in, scores out |

The web UI (`serve/webui/app.py`) is read-only and has a health route, `GET /healthz`. There is no authentication and no TLS.

## Claim status

### 1. Probe bench: SUPPORTED

A linear probe on the model state, with a permutation test, a target that removes elapsed time and flight profile (theta_tilde), controls and planted shortcuts. It passed its two checks: a unit check on made-up data (G6.2) and a synthetic check (G6.1). The synthetic check found a planted signal in the health target, gave 2 of 20 alarms for each of two planted shortcuts (limit 4), and gave about 1 false alarm in 20 on noise. Limit: that check catches a broken bench, not a slightly liberal one. A bench with 30 % false alarms would pass it with probability 0.24 (`docs/results/PB_checks.md`). Claim 1 says the bench works. It does not say the model encodes health.

#### Finding: Rule C1 is FALSE

On the three N-CMAPSS test engines, the health target theta_tilde for F\*-N seed 0 has R2 -0.283 (p 0.005); seeds 1 and 2 give -0.365 (p 0.010) and -0.588 (p 0.701). The best control (C1) has -0.197. Both conditions of the rule fail: the p-values are not below 0.05 for all three seeds, and F\*-N is 0.215 below the best control. Every headline R2 in the table of `docs/results/PB1.md` (all models and controls) is below 0, so no variant shows health beyond elapsed cycles and flight profile. One test engine (unit 14) lies outside the range of the development engines on every cycle. Rule C1 is a finding; it does not change Claim 1.

### 2. Collateral erasure: NOT SUPPORTED

The plan was to measure how much health signal is lost when the flight-profile signal is removed (gradient reversal, regime normalization, LEACE). The two ratios (CR and CE) need the health score of the unmodified model to be above 0. It is -0.283, so the ratios are defined for 0 of 8 variants, and the table rule gives NOT SUPPORTED. That is the result of a counting rule, not a finding about erasure. The idea that removing a confound can remove task signal is not new (see related work). Claim 2 is not a delivered contribution.

### 3. Real-data audit: PARTIAL

On the seven planted failures, the locked thresholds called 2 of 4 shortcut instances correctly and abstained on the other 2 (recall 0.5; the plan asks for 0.75). They raised no false alarm on 3 genuine instances (0 of 3; limit 0.25). Read this with three limits:
- It is in-sample. The thresholds were chosen on the same seven instances.
- With the grids written in the plan, recall was 0 of 4 and all seven instances came out INCONCLUSIVE. The grids were widened after the instance statistics were known (DEC-63). The widening was approved and recorded; it is still a choice made after seeing numbers.
- Seven instances is a small test.

On real flights: the binary-task audit is VALIDATED on all four DEV folds and on the HOLDOUT. Confound check on two DEV folds: a model that sees only the 5 operational channels reaches AUROC 0.5581 ± 0.0036, a model that sees only the monitoring channels reaches 0.8276 ± 0.0199, and F\* reaches 0.8290 on the same two folds. Per-class audits ran for only 5 of 19 classes on the HOLDOUT (the others have too few flights): classes 10, 11, 14 and 16 are VALIDATED and class 15 is CONTEXT-DRIVEN. The matched-pair threshold (0.02) has no margin for sampling noise; a trial run on 300 DEV flights failed on it. That run is not a result and its numbers are not reported. The data have no aircraft ID, so a matched pair is two flights from the same predefined group, not two flights of one aircraft.

### 4. Service: SUPPORTED

Gate G10.4 passed from a fresh `git clone` with the CPU compose file: three DEV flights uploaded, one streamed, and every report agreed with the schema, with what the service stored, and with the streamed result (relative error of the score 0; limit 0.001). A later run with the new web UI passed 31 checks. Not shown: the GPU image was built once (14.8 GB) and never run, and the check that GPU and CPU agree (G10.5) is skipped because the NVIDIA container toolkit is not installed on the author's machine. No browser took part in the automated checks. The service has no authentication and no TLS. It is a local service, not a hardened one.

## Results

### HOLDOUT

2,290 flights, evaluated once on 2026-12-21. The final models were trained on all DEV flights.

| Model | AUROC | Balanced accuracy | F1 | Issue macro-F1 |
|---|---|---|---|---|
| F\* | 0.8413 | 0.7653 | 0.7591 | 0.3602 |
| A0 | 0.8304 | 0.7633 | 0.7600 | 0.4155 |

F\* is ahead by 0.0109 AUROC and behind by 0.0554 on issue macro-F1. With one seed and no spread, this is not a clear win. The 19-class issue classifier is weak.

### Conformal sets

Target coverage 0.90; quantiles frozen from DEV out-of-fold scores of other models. Flag coverage on the HOLDOUT is 0.9314 (Wilson 95 % 0.9204 to 0.9411); issue-class sets cover 0.9475, with a mean set size of 9.839 of 19 classes. Coverage is above target, which is the safe side, and the issue sets are large: a set that holds half of all classes carries little information. The Wilson intervals treat flights as independent; the data cannot show whether they are.

### Audit status

HOLDOUT flights: 2,235 VALIDATED, 3 CONTEXT-DRIVEN, 52 INCONCLUSIVE.

### Development folds

Validation parts of the DEV folds, best epoch, so slightly optimistic. A0 AUROC 0.8120 ± 0.0075; F\* 0.8389 ± 0.0210. F\* is higher in 3 of 4 folds (fold 0: -0.0092). Three seeds of F\* on one fold give a standard deviation of 0.0145, so a gap that small is not a finding. In the ablation, sliding-window attention and a phase-delta input were removed (two folds only; the rule was changed to two folds after the fold-0 results were seen, DEC-44 and DEC-45). Mamba-2 lost against Mamba-1 at fixed, untuned sizes. The F\* leakage gap (random folds against group folds) was not measured; for A0 it is +0.0100 AUROC.

### N-CMAPSS remaining useful life

3 test engines, 3 seeds. EVAL RMSE: F\*-N 10.626 ± 1.006, A0-N 11.743 ± 0.367, always predicting the training mean 20.458. F\*-N is lower in 3 of 3 seeds. On engine 14, whose flight class is not in the development engines, RMSE is 14.291 and 16.107. A split-conformal interval for RUL covered 0.8416 of EVAL cycles against a target of 0.90; engine 14 covered 0.7237.

### Speed and state

Table E3: untrained models, one machine, one run. F\* is slower than a small causal transformer at batch 1: 0.682 against 0.386 ms per step on CPU, and 1.546 against 0.779 on GPU. Its state stays at 65,066 bytes, while the transformer's key-value cache grows from 2,048,008 bytes at 1,000 steps to 32,768,008 at 16,000 steps. Streaming and whole-flight results agree to a relative error of 2.47e-05 (tolerance 0.001).

## How the numbers are checked, and what that does not show

`docs/results.md` is made by `scripts/make_results.py` from the 21 files in `docs/results/`, each copied unchanged with its checksum, run IDs and data files. `scripts/trace_results.py` (gate G11.1) checks that each block equals its source, that the files are in git, and that the run IDs have records. For five tables (B1, E1, E2, P7 runs, PB0) it also re-reads the run files and compares the numbers. The other tables (PB1, ER1, AU1, G1, R8.1, the HOLDOUT table and E3) are traced to their files but not recomputed. These checks show that the numbers are the numbers in the files. They do not show that a model is good or that an earlier phase had no bug.

The headline numbers in this README are tested against `docs/results/` by `tests/test_p11c_readme.py`.

## Limits

- One seed for the final models; no spread.
- One HOLDOUT group, no aircraft ID; intervals assume independent flights.
- The conformal quantiles come from models other than the final ones.
- A0 is not clearly worse than F\*.
- The issue classifier is weak (macro-F1 0.36 and 0.42; sets of 9.8 of 19 classes).
- 14 of 19 classes were never audited on the HOLDOUT.
- The NGAFID flight phases come from a heuristic rule (FB2.1).
- On N-CMAPSS, the data are simulated, there are three test engines, and one has operating conditions outside the development range.
- The grounding layer (ATA chapters, expected channels, a Cessna 172 reading of the issue classes, envelope limits) is an unvalidated draft by the author. The pilot's operating handbook used for page references is the 1998 to 2004 basic analog edition and may not match the aircraft behind the data. NTSB counts are system-level counts that several classes share. No handbook text is copied.
- The service has no authentication and no TLS, one worker, and the CPU upload of one flight takes about three minutes.
- Thresholds, grids and rules were changed after results were seen in three places, all approved and recorded: DEC-44 and DEC-45 (ablation on two folds), DEC-60 (an integrated-gradients rule after midpoint failures), DEC-63 (widened grids). One run (F5a) reached the 30-epoch maximum.

## Checking the numbers without retraining

```
python scripts/make_results.py --check
python scripts/trace_results.py
python scripts/claims.py --check README.md
```

These read only files that are in git. Python 3.11; `requirements.lock` has the pins and the install order in its header. At the P10 lock (2026-12-06) the whole test suite had 3,354 passed and 27 skipped; at the P11 lock (2026-12-21) it had 3,585 passed and 4 skipped. `scripts/trace_results.py`, `scripts/claims.py --check README.md` and the weights check were run from an anonymous clone on 2026-12-21; `scripts/make_results.py --check` was not.

## Repository layout

| Path | Contents |
|---|---|
| `audit/` | Probe bench, erasure and class audit |
| `train/` | Training and checks |
| `models/` | Model code |
| `grounding/` | Conformal sets, issue map, NTSB counts, report builder |
| `serve/` | API and web UI |
| `docker/` | Images and compose files |
| `scripts/` | Result tables, trace, claims, end-to-end run |
| `configs/` | Thresholds and constants |
| `weights/` | Final F\* and A0 weights with a manifest |
| `docs/` | Decision log (`docs/decisions.md`), data cards, results (`docs/results.md`, `docs/results/`) |
| `locks/` | A record of each locked phase |
| `PLAN.md`, `CONTEXT.md`, `STATUS.md` | The plan and design the project followed, and its phase log |

## Related work

I searched for earlier work in December 2026 (web search and abstract pages, one day). That is a limited search. I did not find a paper that does Claim 1 or Claim 3, and that is not proof that none exists. The following is not claimed as new: Mamba for remaining useful life (Mamba-attention, Han, Kwon and Yoon, RESS 265, 2026; CM-Mamba, Zhang et al., 2026; Li et al., Sensors 2025; PC-MambaSDE, arXiv 2606.01894), Mamba with sliding-window attention (Samba, arXiv 2406.07522), domain-adversarial RUL (da Costa et al., arXiv 1907.07480; CADA; TACDA, arXiv 2512.02610), LEACE (arXiv 2306.03819), probing controls (Hewitt and Liang), conformal prediction (APS, RAPS, CQR), integrated gradients, NGAFID classification (Yang and Desell, arXiv 2210.07317; NGAFID-MC, arXiv 2110.03757), and interpretability methods on Mamba (Paulo, Marshall and Belrose, arXiv 2404.05971, which tests contrastive activation addition, the tuned lens and eliciting latent knowledge). Streaming causal state-space inference appears in an EEG paper (arXiv 2605.28792).

Closest papers that I found: concept-bottleneck prognostics on N-CMAPSS (Forest, Rombach and Fink, arXiv 2405.17575), which supervises health concepts instead of measuring what an RUL model encodes; an interpretable fuzzy tree for turbofan RUL (arXiv 2611.11633), which states that probing latent features of deep RUL models tends to find correlation with remaining life rather than component state; and "Beyond Cycle Count" (IJSCAR vol. 3, 2026), which asks the beyond-elapsed-time question at the input level. Collateral cost of erasing a confound is discussed in the LEACE paper.

## Provenance and licence

The code is under the MIT licence (`LICENSE`). The NGAFID, N-CMAPSS and NTSB data are not in the repository and have their own terms. No pilot's operating handbook text is included.

The plan, the decisions, the runs and the checking are the author's. The code, tests and documents were written with Claude (Anthropic) under the author's direction. The commit history carries the corresponding `Co-Authored-By` trailers, and `docs/decisions.md` records the decisions and who made them.
