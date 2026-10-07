# FleetState v1: Build-Test-Lock Plan

File name in the repository: `PLAN.md`.
Companion file: `CONTEXT.md` (the project context file).

---

## 0. Use of this document

### 0.1 Priority

1. `PLAN.md` has priority over `CONTEXT.md`.
2. Section 3 lists each `CONTEXT.md` item that this plan replaces.
3. If two parts of `PLAN.md` conflict, stop. Ask the user.

### 0.2 Writing rules

This document uses the ASD-STE100 writing rules:

- One instruction in each sentence.
- Imperative verbs in procedures.
- Procedure sentences have 20 words or fewer.
- Active voice.
- Each term has one meaning. Section 1 gives the meanings.
- Technical names are permitted (for example: Mamba, AUROC, NGAFID, LEACE).

Write `STATUS.md`, lock records, unlock records, and decision records with the same rules.

---

## 1. Terms

Each term has one meaning only.

| Term | Meaning |
|---|---|
| Phase | A numbered block of work, P0 to P11. |
| Task | A numbered step in a phase, for example P3.2. |
| Check | A verification with a fixed procedure. There are two types: GATE and RECORD. |
| GATE check | A check with a pass/fail rule. A phase cannot lock until all its GATE checks pass, or a fallback applies. |
| RECORD check | A check that makes a value. Write the value. The value has no pass/fail rule. |
| Lock | The procedure in §5.2. After a lock, the locked paths do not change. |
| Unlock | The procedure in §5.3. It permits a change to a locked path for a defect only. |
| Defect | Code behavior that is different from this plan or from a GATE check rule. |
| Feature | A component, metric, dataset, endpoint, option, or experiment that is not in this plan. |
| Fix attempt | One code change, then one new run of the failed check. |
| Fallback | A fixed alternative procedure. Use it only when its trigger occurs. |
| Time box | The maximum number of work days for a phase. |
| Run | One training job with one configuration, one fold, and one seed. |
| Group | The split unit: aircraft, maintenance event, or N-CMAPSS engine unit. |
| DEV | NGAFID groups that are not in HOLDOUT. |
| HOLDOUT | 20 % of NGAFID groups. Sealed until task P11.1. |
| Fold | One of 4 group-disjoint parts of DEV. Fold k: VAL part = part k, TRAIN part = the other 3 parts. |
| RANDOM fold | A flight-level fold of DEV flights. Use it only for leakage runs. |
| VAL units | N-CMAPSS dev units held out for early stop and model selection. |
| EVAL units | N-CMAPSS units in the official test file. Use them for evaluation only. |
| A0 | The vanilla baseline model (P3.1). |
| A0-N | The A0 architecture on N-CMAPSS (P5.8). |
| F* | The final NGAFID model configuration (P5.5). |
| F*-N | The F* architecture on N-CMAPSS (P5.8). |
| R | The flight representation: the mean of the last health-block output over the valid steps of one flight. |
| m | The flight attribution fraction: monitoring plus mixed attribution, divided by total attribution (P8.5). |
| User task | A task that the user does, not Claude. |

---

## 2. Global rules

These rules apply in every phase. The rules in `CONTEXT.md` §12 also apply.

- **R1.** Do only the tasks of the current phase. Do them in the given order.
- **R2.** Do not start a phase before the lock tag of the previous phase exists.
- **R3.** A task is complete when its outputs exist and its checks pass. Do not improve a complete task.
- **R4.** Fix defects only. Write each feature idea in `docs/BACKLOG.md` (§5.4).
- **R5.** Use only the values in Section 4. The P5 grid is the only hyperparameter search.
- **R6.** Accept each RECORD value as it is. Do not change code, data, seeds, or thresholds to change a RECORD value.
- **R7.** Use only the seeds in Section 4. Report all seeds. Do not repeat a run to get a better number.
- **R8.** Do not change a threshold, grid, rule, or metric after you see a result that uses it.
- **R9.** Do not change a locked path. For a defect, use the unlock procedure (§5.3).
- **R10.** Do not add a dependency after lock-P0. Exception: the unlock procedure.
- **R11.** Make a maximum of FIX_ATTEMPTS_MAX fix attempts for one failed GATE check. Then apply its fallback, or stop (§5.6).
- **R12.** When a phase uses all its time box, apply its fallbacks. Then lock the parts that pass.
- **R13.** Do not refactor, rename, or reformat code for style.
- **R14.** Do not use NGAFID HOLDOUT data before task P11.1.
- **R15.** Do not use N-CMAPSS EVAL units for selection, early stop, or the fit of a probe or residualizer.
- **R16.** Use free tools and free data only. Do not use a paid API.
- **R17.** Do not output free text from a model. Use fixed text templates only.
- **R18.** Do not copy POH text. Store each value with its section and page only.

---

## 3. Plan decisions that replace CONTEXT.md items

| ID | CONTEXT.md item | PLAN decision |
|---|---|---|
| D1 | §5.8: carry the recurrent state across flights | The recurrent state resets to zero at the start of each flight. The model trains from a zero state, so a carried state is a condition it never saw. Per-aircraft storage: the live in-flight state, the report history, and a FIFO of EMBED_FIFO flight representations. Cross-flight carry goes to BACKLOG. |
| D2 | §5.8: maintenance reset ablation | Removed (follows D1). The service stores and shows maintenance events. |
| D3 | §5.5: pooled state = end-of-flight h^H; cruise-mean ablation | R = mean of the last health-block output over valid steps. Stream mode uses a running mean. No ablation. |
| D4 | §5.7: per-aircraft normalization ablation | Removed. Goes to BACKLOG. |
| D5 | §5.4: positive-bias initialization variant | Removed. e_p = 0 at initialization. |
| D6 | §5.4: phase from AltMSL, IAS, VSpd, RPM; field elevation from first and last 60 s | Phase uses AltMSL, IAS, VSpd only. Field elevation comes from the first 60 s only. The segmenter is causal. The same function runs in training and in serving. RPM is a health-stack channel. |
| D7 | §5.3: SWA every k ∈ {2, 3} blocks | k = 2. |
| D8 | §5.7: 3–5 seeds for each number | Seed 0 for selection and ablation rows. Seeds 0, 1, 2 for the final rows of F*, A0, F*-N, A0-N. |
| D9 | §5.5: 19-way or 36-way issue head | 19-class benchmark subset only. |
| D10 | §4.2: DS02 plus DS01 sanity case | One primary subset, selected by Table P1-B. DS01 goes to BACKLOG unless Table P1-B selects it. |
| D11 | §8.1: θ̃ residualized on c and Fc | θ̃ residualized on c (spline), Fc, and per-flight W summaries. Without W, the context-only control can decode θ̃ through the flight profile. |
| D12 | §8.1: control task with random per-unit labels | Replaced by the within-unit permutation null (P6.5). Probes are evaluated on unseen units, so unit-identity labels test nothing. |
| D13 | §15 M3 exit: "bench separates F1/F2 from F3" | GATE = synthetic checks S1–S4. The F1, F2, and F* probe results are RECORD values. A gate on a trained-model result causes tuning toward the expected result. |
| D14 | §8.3: k ∈ {1, 3, 5} | k = 3. |
| D15 | §10.4: APS or RAPS; CQR | APS for the issue class. LAC for the binary flag. Absolute-residual split conformal for RUL. |
| D16 | §11.1: Redis optional | SQLite only. |
| D17 | §9: suite F5–F8 with assumed expected verdicts | Suite per Table P8-B. The removal test gives the expected verdict. |
| D18 | §8.1: causal check location not fixed | The non-final health block with the highest R²_θ̃. The shift applies at all time steps. |
| D19 | Phase on N-CMAPSS not stated | Phase-Δ is off on N-CMAPSS. |
| D20 | §5.8: "learned initial state" | Zero initial state. |
| D21 | §8.4: "attribution near τ within uncertainty" | \|m − TAU*\| < ATTR_BAND. |
| D22 | §8.4: status per flag | Status uses the binary-task class audit. Per-class audits are evidence fields only. |
| D23 | §7 E3: transformer baseline not defined | Untrained causal transformer, 4 layers, same d_model, global KV cache. Memory and latency only. |
| D24 | §5.7: crop or chunk if out-of-memory | Downsample by NGAFID_DOWNSAMPLE_FALLBACK (FB3.1). No crop. |
| D25 | Selection metric not stated | NGAFID binary AUROC on VAL parts. N-CMAPSS RMSE on VAL units. |
| D26 | No sealed test set | 20 % of NGAFID groups are HOLDOUT, sealed until P11.1. |
| D27 | §15 milestones M0–M7 | Replaced by phases P0–P11. |

---

## 4. Constants

Task P0.8 writes these values to `configs/plan_constants.yaml`. Lock-P0 locks the file.

### 4.1 General

| Name | Value |
|---|---|
| SEED_DEV | 0 |
| SEEDS_FINAL | [0, 1, 2] |
| N_DEV_FOLDS | 4 |
| HOLDOUT | Fold 0 of a 5-fold StratifiedGroupKFold, seed 0 |
| FIX_ATTEMPTS_MAX | 3 |
| GPU_BUDGET_HOURS | 150 |

### 4.2 Training

| Name | Value |
|---|---|
| OPTIMIZER | AdamW |
| WEIGHT_DECAY | 0.01 |
| WARMUP_FRACTION | 0.05 |
| SCHEDULE | cosine |
| GRAD_CLIP | 1.0 |
| TRAIN_PRECISION | bf16 autocast |
| CHECK_PRECISION | fp32 |
| MAX_EPOCHS | 30 |
| EARLY_STOP_PATIENCE | 5 |
| BATCH_SIZE_CANDIDATES | [32, 16, 8, 4] |
| LOSS_WEIGHT_BINARY | 1.0 |
| LOSS_WEIGHT_ISSUE | 1.0 |
| NGAFID_DOWNSAMPLE_FALLBACK | 2 (block mean) |
| NCMAPSS_DOWNSAMPLE | 10 (block mean) |

### 4.3 Architecture

| Name | Value |
|---|---|
| D_STATE | 16 |
| EXPAND | 2 |
| D_CONV | 4 |
| A0 | 1 stack, 4 Mamba-1 blocks, d_model 64, lr 1e-3, all channels and masks, no SWA, no phase-Δ |
| L_C | 2 (context blocks) |
| L_H | 4 (health blocks) |
| SWA_POSITION | After health blocks 2 and 4 |
| SWA_HEADS | 4 |
| LR_GRID | [3e-4, 1e-3] |
| D_MODEL_GRID | [64, 128] |
| SWA_W_GRID | [64, 128, 256, 512] |
| SWA_W_START | 128 |
| SSM_VARIANTS | [mamba1, mamba2] |
| TIE_MARGIN_AUROC | 0.005 |
| INCLUDE_MIN_DELTA_AUROC | 0.005 |
| INCLUDE_MIN_FOLDS | 3 of 4 |
| TOL_REL_EQUIV | 1e-3 (fp32; relative error = max\|a − b\| / (max\|b\| + 1e-8)) |

### 4.4 Phase segmenter (P2 can change these, maximum 2 review rounds)

| Name | Value |
|---|---|
| FIELD_WINDOW_S | 60 |
| IAS_TAXI_MAX_KT | 40 |
| H_TAXI_MAX_FT | 100 |
| H_TAKEOFF_MAX_FT | 300 |
| H_CRUISE_MIN_FT | 1000 |
| VSPD_LEVEL_FPM | 300 |
| CONFIRM_S | 10 |
| PHASE_REVIEW_FLIGHTS | 20 |
| PHASE_REVIEW_PASS_MIN | 18 |
| PHASE_REVIEW_ROUNDS_MAX | 2 |

### 4.5 Probe bench and erasure

| Name | Value |
|---|---|
| THETA_VAR_MIN | 1e-8 |
| THETA_VAR_RATIO_MIN | 0.05 |
| SUBSET_ORDER | [DS02, DS03, DS01, DS04, DS05, DS06, DS07, DS08] |
| W_SUMMARIES | [alt_mean, alt_max, mach_mean, tra_mean, t2_mean, t2_max] |
| SPLINE_KNOTS | 5 |
| RIDGE_ALPHAS | logspace(−3, 3, 13) |
| N_PERM | 200 |
| P_SIG | 0.05 |
| SYNTH_R2_TARGET | 0.3 |
| CLAIM1_MARGIN | 0.05 |
| CAUSAL_ALPHAS | [−2, −1, −0.5, 0, 0.5, 1, 2] (σ units) |
| GRL_LAMBDAS | [0.01, 0.1, 0.3, 1, 3] |
| F4_LAMBDA | 10 |
| REGIME_KMEANS | 6 |

### 4.6 NGAFID audit

| Name | Value |
|---|---|
| OVERLAP_K | 3 |
| N_PERM_AUDIT | 200 |
| OP_SUMMARIES | [alt_mean, ias_mean, oat_mean, duration, vspd_std] |
| DTW_POINTS | 256 |
| MATCH_KEEP_QUANTILE | 0.5 |
| IG_STEPS | 32 |
| IG_STEPS_FALLBACK | 64 |
| IG_COMPLETENESS_TOL | 0.05 |
| MIN_CLASS_FLIGHTS | 50 |
| ATTR_BAND | 0.05 |
| REMOVAL_DROP_MIN | 0.05 |
| Z_GRID | [1.64, 1.96, 2.58] |
| REFF_GRID | [5, 10, 20] |
| LOUD_GRID | [1.0, 1.3, 1.6] |
| DELTA_GRID | [0.02, 0.05, 0.10] |
| TAU_GRID | [0.4, 0.5, 0.6, 0.7] |
| DEFAULT_THRESHOLDS | Z* 1.96, REFF* 10, LOUD* 1.3, DELTA* 0.05, TAU* 0.5 (FB8.1 only) |
| F5_OAT_SIGMAS | [0.5, 1.0, 2.0] |
| F7_CHANNELS | [E1 CHT1, E1 OilT, volt1] (use verified names from P1) |
| F7_SIGMA | 1.0 |

### 4.7 Grounding, service, claims

| Name | Value |
|---|---|
| CONFORMAL_ALPHA | 0.1 |
| EMBED_FIFO | 50 |
| WS_SCORE_INTERVAL_S | 10 |
| CLAIM3_RECALL_MIN | 0.75 |
| CLAIM3_FALSE_ALARM_MAX | 0.25 |

---

## 5. Procedures

### 5.1 Session procedure

Do these steps at the start of each work session:

1. Read `PLAN.md`.
2. Read `STATUS.md`.
3. Read the lock record of the last locked phase.
4. Run `pytest tests/test_locks.py`. If it fails, stop. Tell the user.
5. Read the `CONTEXT.md` sections that the current phase lists.
6. Find the first task in the current phase with status TODO or IN_PROGRESS.
7. Do that task. Then do the next task.

Do these steps at the end of each work session:

8. Update `STATUS.md`.
9. Commit. Use this message format: `P<n>.<task>: <one-line result>`.

### 5.2 Lock procedure

1. Run all GATE checks of the phase. Each must pass, or a fallback must apply.
2. Run all RECORD checks of the phase. Write the values.
3. Write `locks/P<n>.md`. Use the template in §7.2.
4. Write `locks/P<n>.sha256`. It contains the checksums of all locked paths.
5. Run `pytest`. All checks must pass.
6. Commit. Tag `lock-P<n>`.
7. In `STATUS.md`, set the next phase as the current phase.

### 5.3 Unlock procedure

Use this procedure only when all these conditions are true:

- A GATE check fails, or a later phase finds a defect.
- The cause is in a locked path.
- The cause is a defect, not a feature.

Steps:

1. Stop. Tell the user the check, the cause, the locked path, and the proposed fix.
2. Wait for user approval.
3. Write `locks/UNLOCK-<nn>.md`. Use the template in §7.3.
4. Make the fix. Change only the lines that the fix needs.
5. Run all GATE checks of the phase of that path and of each later locked phase.
6. Run again each RECORD check whose inputs changed. Keep the old values in the unlock record.
7. Update the `.sha256` files. Tag `lock-P<n>.u<nn>`.

DO NOT unlock to add a feature. DO NOT unlock to tune. DO NOT unlock to change a RECORD value.

### 5.4 Backlog procedure

When an idea is not in this plan:

1. Write one line in `docs/BACKLOG.md`: date, phase, idea.
2. Do not discuss the idea. Continue the current task.

The user reads the backlog after lock-P11 only.

### 5.5 Decision procedure

When a rule in this plan selects a value:

1. Run the script that applies the rule.
2. Write a decision record in `docs/decisions.md`. Use the template in §7.4.
3. Use the value. Do not change it later, except by the unlock procedure.

### 5.6 Stop-and-ask list

Stop the work and ask the user only for these conditions:

1. Table P1-A reaches its last row.
2. Both NGAFID sources fail (FB1.1).
3. A GATE check fails FIX_ATTEMPTS_MAX times and the phase has no fallback for that check.
4. The unlock procedure starts.
5. A phase uses its time box plus 50 %, after its fallbacks.
6. A user task: P2.9, P9.3, P9.4.
7. `PLAN.md` conflicts with itself, or a task is not clear.

For all other conditions, apply the rules. Do not ask.

### 5.7 Compute budget procedure

1. After P3, calculate: projected GPU hours = (mean hours of one NGAFID run) × (planned NGAFID runs in Section 8).
2. Add 10 GPU hours for N-CMAPSS.
3. If the projection is more than GPU_BUDGET_HOURS, apply these reductions in this order. Stop when the projection is in the budget.
   1. Remove A0 seeds 1 and 2 in P5.6 and P10.1.
   2. Remove the F* RANDOM leakage runs in P5.7.
   3. Use DEV folds 0 and 1 only in P5.4 and P8.2.
4. Write each reduction in `docs/decisions.md`.

---

## 6. Phases

### P0. Environment and repository

**Purpose:** Make a reproducible repository and environment.
**Read:** CONTEXT §3, §13.
**Requires:** Nothing.
**Time box:** 3 days.

**Tasks**

- **P0.1** Make the repository with the layout in CONTEXT §13.
- **P0.2** Add these paths: `PLAN.md`, `CONTEXT.md`, `STATUS.md`, `locks/`, `runs/`, `scripts/`, `utils/`, `docs/BACKLOG.md`, `docs/decisions.md`, `docs/results/`.
- **P0.3** Copy this plan to `PLAN.md`. Copy the context file to `CONTEXT.md`.
- **P0.4** Make the environment on Linux or WSL2. Use Python 3.11.
- **P0.5** Install these packages: PyTorch (CUDA build), `mamba-ssm`, `causal-conv1d`, `numpy`, `pandas`, `dask`, `pyarrow`, `h5py`, `scikit-learn`, `scipy`, `tsai`, `concept-erasure`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `streamlit`, `matplotlib`, `pyyaml`, `tensorboard`, `pytest`.
- **P0.6** Install the system package `mdbtools`.
- **P0.7** Pin all versions in `requirements.lock`.
- **P0.8** Write `configs/plan_constants.yaml` from Section 4.
- **P0.9** Write `models/scan_ref.py`. It is a pure-PyTorch selective scan. It has a parallel path and a step path. It supports `mamba1` (diagonal A) and `mamba2` (scalar A per head).
- **P0.10** Write `utils/seed.py`. It sets the seeds for Python, NumPy, and PyTorch.
- **P0.11** Write `utils/runlog.py`. Each run writes `runs/<run_id>/config.yaml`, `metrics.json`, `commit.txt`, and `env.txt`.
- **P0.12** Write `tests/test_locks.py`. It reads each `locks/*.sha256` file. It fails if a listed path has a different checksum.
- **P0.13** Write `STATUS.md` from the template in §7.1.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G0.1 | GATE | A one-block `mamba_ssm` Mamba forward pass runs on the GPU with random input. |
| G0.2 | GATE | `scan_ref` parallel output equals the `mamba_ssm` selective scan output. Relative error ≤ TOL_REL_EQUIV. |
| G0.3 | GATE | `scan_ref` step path equals its parallel path. Relative error ≤ TOL_REL_EQUIV. |
| G0.4 | GATE | Two forward passes with seed 0 give identical outputs. |
| G0.5 | GATE | `pytest` runs with no failures. |
| R0.1 | RECORD | The loss difference between two 100-step training runs with seed 0. |

**Fallbacks**

- **FB0.1** Trigger: `mamba-ssm` does not install after 2 days. Action: use `scan_ref` for all models. Mark G0.1 and G0.2 "N/A by FB0.1". Write a decision record.

**Lock:** `requirements.lock`, `configs/plan_constants.yaml`, `models/scan_ref.py`, `utils/`, `tests/test_locks.py`, `PLAN.md`, `CONTEXT.md`.
**Tag:** `lock-P0`.

---

### P1. Data acquisition and verification

**Purpose:** Get both datasets, verify their structure, and fix the splits.
**Read:** CONTEXT §4.
**Requires:** `lock-P0`.
**Time box:** 4 days.

**Tasks**

- **P1.1** Download the NGAFID full dataset from Zenodo DOI 10.5281/zenodo.6624956.
- **P1.2** Write SHA-256 checksums of the NGAFID files to `data/raw/ngafid.sha256`.
- **P1.3** Download N-CMAPSS from the NASA Prognostics Center of Excellence data repository.
- **P1.4** Write SHA-256 checksums of the N-CMAPSS files to `data/raw/ncmapss.sha256`.
- **P1.5** Write `scripts/inspect_ngafid.py`. It writes `docs/inspect_ngafid.json` with: header columns, dtypes, unique counts, label value counts, flight length statistics, channel names, units if given, NaN rate per channel.
- **P1.6** Write `scripts/inspect_ncmapss.py`. It writes `docs/inspect_ncmapss.json` with, for each subset: variable names in W, X_s, X_v, T, A; dev and test unit IDs; flight class per unit; cycles per unit; variance of each θ component over dev cycles.
- **P1.7** Select the NGAFID benchmark subset. Use the subset code in the official NGAFIDDATASET repository.
- **P1.8** If that code does not identify the subset, use this rule: keep issue classes with ≥ 50 flights before and ≥ 50 flights after maintenance.
- **P1.9** Apply Table P1-A. Write the group key to `docs/decisions.md`.
- **P1.10** Make the HOLDOUT: StratifiedGroupKFold, 5 folds, seed 0, labels = flight class ID (0 = after-maintenance). Fold 0 = HOLDOUT.
- **P1.11** Make the DEV folds: StratifiedGroupKFold over the other groups, 4 folds, seed 0.
- **P1.12** Make the RANDOM folds: StratifiedKFold over DEV flights, 4 folds, seed 0.
- **P1.13** Write all NGAFID splits to `data/splits/ngafid_splits.json`.
- **P1.14** Write `audit/residualize.py`. It fits θ on [natural cubic spline of c with SPLINE_KNOTS knots, Fc one-hot, W_SUMMARIES] on given units. It returns θ̃ = θ − fit.
- **P1.15** Apply Table P1-B. Write the primary N-CMAPSS subset to `docs/decisions.md`.
- **P1.16** Select VAL units: 2 dev units, seed 0. Use 1 unit if the subset has fewer than 6 dev units.
- **P1.17** Write N-CMAPSS TRAIN, VAL, and EVAL units to `data/splits/ncmapss_splits.json`.
- **P1.18** Fill `configs/channels_ngafid.yaml`. Map each verified channel to one group from CONTEXT §4.1. Add units.
- **P1.19** Write `docs/data_card_ngafid.md` and `docs/data_card_ncmapss.md`. Use values from the JSON files only.

**Table P1-A: NGAFID group key** (check the rows in order; use the first true row)

| Row | Condition | Group key |
|---|---|---|
| 1 | The header has an aircraft identifier column | Aircraft ID |
| 2 | The header has a maintenance-event identifier column | Event ID |
| 3 | The header has a predefined fold or split column | Predefined folds. Fold 0 = HOLDOUT. Others = DEV folds 0–3. Record "group key: predefined". |
| 4 | None of the rows above | Stop. Ask the user. |

**Table P1-B: N-CMAPSS primary subset**

1. For each subset in SUBSET_ORDER, find the varying θ components: variance over dev cycles > THETA_VAR_MIN.
2. For each varying component, calculate ratio = Var(θ̃) / Var(θ) on dev units. Use `audit/residualize.py`.
3. Select the first subset where one or more ratios ≥ THETA_VAR_RATIO_MIN.
4. If no subset agrees with step 3, select DS02. Record "low θ̃ variance".

**Checks**

| ID | Type | Rule |
|---|---|---|
| G1.1 | GATE | A second checksum calculation agrees with the `.sha256` files. |
| G1.2 | GATE | `data_card_ngafid.md` gives a value for each of the 5 items in the CONTEXT §4.1 checklist. |
| G1.3 | GATE | HOLDOUT groups and DEV groups do not intersect. DEV folds are pairwise disjoint in groups. |
| G1.4 | GATE | Each data channel maps to exactly one group in `channels_ngafid.yaml`. No channel is unmapped. |
| G1.5 | GATE | The N-CMAPSS data card gives: primary subset, varying θ components, TRAIN, VAL, and EVAL units. |
| G1.6 | GATE | `residualize.py` unit check: for synthetic θ = f(c) + g(Fc) + h(W) + noise, Var(θ̃) / Var(noise) is in [0.9, 1.1]. |
| R1.1 | RECORD | Benchmark subset class count and flight count (the paper reports 19 classes and 11,446 flights). |
| R1.2 | RECORD | Flights and groups per fold and per class. |

**Fallbacks**

- **FB1.1** Trigger: the Zenodo download fails. Action: download from Kaggle `hooong/aviation-maintenance-dataset-from-the-ngafid`. If this also fails, stop and ask.

**Lock:** `data/raw/*.sha256`, `data/splits/`, `configs/channels_ngafid.yaml`, `docs/data_card_*.md`, `docs/inspect_*.json`, `scripts/inspect_*.py`, `audit/residualize.py`.
**Tag:** `lock-P1`.

---

### P2. Data pipeline and phase segmenter

**Purpose:** Make tested loaders, caches, and the phase segmenter.
**Read:** CONTEXT §4, §5.4, §6.
**Requires:** `lock-P1`.
**Time box:** 6 days.

**Tasks**

- **P2.1** Write `data/ngafid.py`. For one flight, it returns: a float32 array (T × channels) in the order of `channels_ngafid.yaml`, a NaN mask with the same shape, and metadata (label, class, group key, length).
- **P2.2** Fill NaN values with a causal forward fill. Then normalize. Then set the remaining NaN values to 0.
- **P2.3** Write `data/stats.py`. It calculates the per-channel mean and standard deviation from the TRAIN part of each fold.
- **P2.4** Write the statistics to `data/stats/ngafid_fold<k>.json`. Each file lists the group IDs that it used.
- **P2.5** Calculate the same statistics on all DEV groups. Write `data/stats/ngafid_alldev.json`.
- **P2.6** Cache each raw flight to `data/cache/ngafid/<master_index>.npz`. Write a manifest with checksums.
- **P2.7** Write `data/ncmapss.py`. Load the primary subset. Downsample by block mean with NCMAPSS_DOWNSAMPLE.
- **P2.8** Split the N-CMAPSS data into one segment for each (unit, cycle). Store W, X_s, Y, and A for each segment.
- **P2.9** Store θ and X_v in a separate analysis file. The model loader does not read this file.
- **P2.10** Write `data/phases.py`. It is a causal state machine (Table P2-A). It uses AltMSL, IAS, and VSpd only. It reads thresholds from `configs/phases.yaml`.
- **P2.11** Write `data/datasets.py`. Pad flights on the right in each batch. A length mask marks the valid steps. Each batch contains phase IDs.
- **P2.12** Make 20 review plots. Select 20 DEV flights with seed 0. Each plot shows AltMSL, IAS, VSpd, and phase bands.
- **P2.13** Save the plots to `docs/phase_validation/round<r>/`.
- **P2.14 (User task)** Review each plot. Write PASS or FAIL for each plot in `docs/phase_validation/round<r>/review.md`.

**Table P2-A: phase state machine**

Definitions: h = AltMSL − field elevation. Field elevation = median AltMSL over the first min(t, FIELD_WINDOW_S) seconds.

| Phase | Condition | Permitted previous phases |
|---|---|---|
| TAXI | IAS < IAS_TAXI_MAX_KT and h < H_TAXI_MAX_FT | start, APPROACH_LANDING, TAKEOFF |
| TAKEOFF | IAS ≥ IAS_TAXI_MAX_KT and h < H_TAKEOFF_MAX_FT | TAXI |
| CLIMB | VSpd > VSPD_LEVEL_FPM and h ≥ H_TAKEOFF_MAX_FT | TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH_LANDING |
| CRUISE | \|VSpd\| ≤ VSPD_LEVEL_FPM and h ≥ H_CRUISE_MIN_FT | CLIMB, DESCENT |
| DESCENT | VSpd < −VSPD_LEVEL_FPM and h ≥ H_CRUISE_MIN_FT | CLIMB, CRUISE |
| APPROACH_LANDING | h < H_CRUISE_MIN_FT and VSpd < −VSPD_LEVEL_FPM | CLIMB, CRUISE, DESCENT |

Rules:

1. The start phase is TAXI.
2. A new phase becomes active when its condition is true for CONFIRM_S consecutive seconds and the previous phase is permitted.
3. In all other conditions, the active phase stays.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G2.1 | GATE | The array from parquet equals the array from the cache (exact). |
| G2.2 | GATE | The model input has no NaN values. The mask equals the original NaN positions. |
| G2.3 | GATE | Each fold statistics file lists only TRAIN groups of that fold. |
| G2.4 | GATE | Unit checks on 3 synthetic profiles (local flight, pattern circuit, taxi only) give the expected phase sequences. |
| G2.5 | GATE | The review has ≥ PHASE_REVIEW_PASS_MIN PASS results of 20. |
| G2.6 | GATE | `phases.py` output for a full flight equals its output step by step (causal check). |
| G2.7 | GATE | N-CMAPSS segment count = number of unique (unit, cycle) pairs. Model inputs do not contain θ or X_v. |
| R2.1 | RECORD | Loader throughput (flights per second). |
| R2.2 | RECORD | Review PASS count per round. |

**Fallbacks**

- **FB2.1** Trigger: G2.5 fails. Action: change the values in `configs/phases.yaml`. Do one more review round. After round PHASE_REVIEW_ROUNDS_MAX, lock the current values. Record the PASS count. Mark G2.5 "FB2.1".

**Lock:** `data/*.py`, `configs/phases.yaml`, `data/stats/`, the cache manifest, `docs/phase_validation/`.
**Tag:** `lock-P2`.

---

### P3. Baselines and split leakage

**Purpose:** Get reference numbers and the leakage gap. Freeze the training script.
**Read:** CONTEXT §5.7, §7 (E1).
**Requires:** `lock-P2`.
**Time box:** 6 days.

**Tasks**

- **P3.1** Write `models/vanilla.py` (A0). Use the A0 values in §4.3. Pool R over valid steps. Add a linear binary head and a linear 19-class issue head.
- **P3.2** Write `models/registry.py`. Training scripts build models from a config name through this registry.
- **P3.3** Write `train/train_ngafid.py`. Use the values in §4.2. Early stop on VAL AUROC.
- **P3.4** Calculate the loss: BCE on all flights for the binary head. Cross-entropy on before-flights only for the issue head. Total = weighted sum with the §4.2 weights.
- **P3.5** The script gives these inputs to each model: operational channels, monitoring channels, mixed channels, masks, phase IDs, and the length mask.
- **P3.6** Write `train/metrics.py`: AUROC, balanced accuracy, F1 at threshold 0.5, macro-F1 (issue). Use scikit-learn.
- **P3.7** Find the batch size. Use a proxy model: 1 Mamba-1 stack, 6 blocks, d_model 128. Select the largest value in BATCH_SIZE_CANDIDATES with no out-of-memory error on the longest DEV flight.
- **P3.8** Write the batch size to `docs/decisions.md`. Use it for all NGAFID runs.
- **P3.9** Write `models/inception_baseline.py`. Use InceptionTime from `tsai` with its default values. Binary task only.
- **P3.10** Do the runs in Table P3-A.
- **P3.11** Write Table B1 to `docs/results/B1.md`. Give the mean ± sd over folds.

**Table P3-A: runs**

| Model | Split | Folds | Seed | Runs |
|---|---|---|---|---|
| A0 | DEV folds | 0–3 | 0 | 4 |
| A0 | RANDOM folds | 0–3 | 0 | 4 |
| InceptionTime | DEV folds | 0–3 | 0 | 4 |
| InceptionTime | RANDOM folds | 0–3 | 0 | 4 |

CAUTION: Do not tune A0 or InceptionTime. Use the fixed values only.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G3.1 | GATE | Overfit check: A0 gets ≥ 0.95 binary training accuracy on 64 DEV flights in 300 steps. |
| G3.2 | GATE | `metrics.py` unit checks with known values pass. |
| G3.3 | GATE | A dummy registry model that uses all P3.5 inputs trains for 50 steps with `train_ngafid.py`. |
| G3.4 | GATE | In each run, no VAL-part group is in the TRAIN part (assert in the script). |
| G3.5 | GATE | All 16 runs have complete run directories. |
| R3.1 | RECORD | Table B1: AUROC, balanced accuracy, F1, macro-F1 (A0 only), mean ± sd. |
| R3.2 | RECORD | Leakage gap = AUROC(RANDOM) − AUROC(DEV folds), for each model. |
| R3.3 | RECORD | Mean GPU hours per run. Projected total (§5.7). |

**Fallbacks**

- **FB3.1** Trigger: batch size 4 gives out-of-memory. Action: downsample NGAFID by NGAFID_DOWNSAMPLE_FALLBACK for all runs. Write a decision record.
- **FB3.2** Trigger: the projection in R3.3 is more than GPU_BUDGET_HOURS. Action: apply §5.7.
- **FB3.3** Trigger: InceptionTime does not run after 1 day. Action: remove the InceptionTime rows. Write a decision record.

**Lock:** `models/vanilla.py`, `models/registry.py`, `models/inception_baseline.py`, `train/train_ngafid.py`, `train/metrics.py`, `docs/results/B1.md`, the P3 run directories.
**Tag:** `lock-P3`.

---

### P4. Full architecture and stream correctness

**Purpose:** Build the F-full architecture one component at a time. Prove that stream mode equals parallel mode.
**Read:** CONTEXT §5.
**Requires:** `lock-P3`.
**Time box:** 10 days.

Do the sub-steps in order. Do not start a sub-step before all GATE checks of the previous sub-step pass. P4 has no training except check runs.

#### P4A. Two-stack partition

- **P4A.1** Write `models/fleetstate.py`. Context stack: L_C Mamba blocks on operational channels and their masks.
- **P4A.2** Health stack: L_H Mamba blocks. Input at step t = concat(monitoring and mixed channels with masks, a linear projection of the context-stack output at t).
- **P4A.3** The heads read R from the health stack only.
- **P4A.4** Register the model in `models/registry.py`. Do not change `train_ngafid.py`.

| ID | Type | Rule |
|---|---|---|
| G4A.1 | GATE | Forward hooks show that the heads receive only health-stack tensors. |
| G4A.2 | GATE | Operational channel indices are not in the raw health-stack input (assert on config). |
| G4A.3 | GATE | Parallel output equals step output for the full model. Relative error ≤ TOL_REL_EQUIV. |
| G4A.4 | GATE | The model trains for 100 steps with `train_ngafid.py`. The loss decreases. |

#### P4B. Sliding-window attention

- **P4B.1** Write `models/swa.py`. Causal SWA, window W, SWA_HEADS heads, residual connection and norm.
- **P4B.2** Step mode uses a ring buffer of W keys and W values.
- **P4B.3** Put SWA at SWA_POSITION.

| ID | Type | Rule |
|---|---|---|
| G4B.1 | GATE | SWA parallel output equals step output on random input of length 3W. Relative error ≤ TOL_REL_EQUIV. |
| G4B.2 | GATE | Locality: a change to the input at step t − W does not change the output at step t (difference ≤ 1e-6). |
| G4B.3 | GATE | Full-model parallel output equals step output with SWA. Relative error ≤ TOL_REL_EQUIV. |

#### P4C. Phase-conditioned Δ

- **P4C.1** Add a learned bias e_p (one vector per phase) to the Δ pre-activation in each block of both stacks. Initialize e_p = 0.
- **P4C.2** First method: subclass the `mamba_ssm` block. Add e_p to dt before the scan, in the forward path and in the step path.
- **P4C.3** If the first method is not complete in 2 days, use `scan_ref` for this variant.

| ID | Type | Rule |
|---|---|---|
| G4C.1 | GATE | Parallel output equals step output with phase input. Relative error ≤ TOL_REL_EQUIV. |
| G4C.2 | GATE | e_p has a non-zero gradient after one backward pass. |
| G4C.3 | GATE | With e_p = 0, the output equals the output of the model without phase-Δ (≤ TOL_REL_EQUIV). |
| R4C.1 | RECORD | Epoch time with phase-Δ divided by epoch time without phase-Δ. |

**Fallback FB4C.1.** Trigger: the variant uses `scan_ref` and R4C.1 > 4. Action: remove phase-Δ. Mark it "not evaluated (compute)". Write a decision record.

#### P4D. Mamba-2 option

- **P4D.1** Add the config key `ssm: mamba1 | mamba2`.
- **P4D.2** For `mamba2`, the e_p size is the number of heads.

| ID | Type | Rule |
|---|---|---|
| G4D.1 | GATE | For `mamba2` with all components, parallel output equals step output. Relative error ≤ TOL_REL_EQUIV. |

#### P4E. Stream mode and state

- **P4E.1** Write `models/streaming.py`. The StateBundle contains: the SSM state and conv state of each block; the ring buffer and pointer of each SWA layer; the running sum and count for R; the phase segmenter state; metadata (model hash, step count).
- **P4E.2** Write `step(row, bundle) -> (output, bundle)`.
- **P4E.3** Write `finalize(bundle) -> R`.
- **P4E.4** Serialize the StateBundle with `torch.save` to a byte buffer.
- **P4E.5** Reset the StateBundle to zero at the start of each flight (D1).

| ID | Type | Rule |
|---|---|---|
| G4E.1 | GATE | R from step mode over a full flight equals R from parallel mode. Relative error ≤ TOL_REL_EQUIV. |
| G4E.2 | GATE | Serialize, deserialize, then continue: the outputs equal an uninterrupted stream (exact). |
| G4E.3 | GATE | The StateBundle byte size is the same for flight lengths of 1,000, 5,000, and 20,000 steps. |
| R4E.1 | RECORD | StateBundle bytes for d_model 64 and 128. |

**Lock:** `models/fleetstate.py`, `models/swa.py`, the SSM block wrapper, `models/streaming.py`, `models/registry.py`, the P4 checks.
**Tag:** `lock-P4`.

---

### P5. Selection, ablation, and N-CMAPSS training

**Purpose:** Select F* with fixed rules. Make the ablation and N-CMAPSS tables. Freeze the model.
**Read:** CONTEXT §5.6, §7.
**Requires:** `lock-P4`.
**Time box:** 10 days.

**Tasks**

- **P5.1** Grid stage 1. Model: F-full (two-stack, SWA with W = SWA_W_START, phase-Δ unless FB4C.1 applied, `mamba1`). Grid: LR_GRID × D_MODEL_GRID. Fold 0, seed 0. 4 runs. Select with Rule S.
- **P5.2** Grid stage 2. W in SWA_W_GRID, with the stage-1 values. Use the stage-1 run for W = 128. 3 new runs. Select with Rule S.
- **P5.3** Grid stage 3. `mamba2` with the stage-2 values. 1 run. Select with Rule S. If the result is a tie, select `mamba1`.
- **P5.4** Ablation runs with the selected values. DEV folds 0–3, seed 0. Use the grid run when the configuration and fold are the same.
  - A1: two-stack only.
  - A2: A1 + SWA.
  - A3: A2 + phase-Δ. Skip A3 if FB4C.1 applied.
- **P5.5** Apply Rule I to SWA, then to phase-Δ. Write F* to `configs/model_fstar.yaml`.
- **P5.6** If F* is not equal to A1, A2, or A3, train F* on DEV folds 0–3, seed 0.
- **P5.7** Final DEV runs: F* and A0, DEV folds 0–3, seeds 1 and 2. 16 runs.
- **P5.8** Leakage runs: F* on RANDOM folds 0–3, seed 0. 4 runs.
- **P5.9** Write `train/train_ncmapss.py`. RUL regression. MSE loss. Target = raw Y (no cap). Early stop on VAL-unit RMSE. Phase-Δ off (D19).
- **P5.10** N-CMAPSS models:
  - F*-N: F* architecture. Context stack input = W. Health stack input = X_s.
  - A0-N: A0 architecture on concat(W, X_s).
- **P5.11** N-CMAPSS runs: F*-N and A0-N, seeds 0, 1, 2. 6 runs.
- **P5.12** Stream benchmark (E3): per-step latency on GPU and CPU (batch 1, 1,000 steps); StateBundle bytes; peak memory for lengths 1,000, 4,000, 16,000. Compare with an untrained 4-layer causal transformer, same d_model, global KV cache (D23).
- **P5.13** Write `scripts/select.py`. It applies Rule S and Rule I from the run metrics.
- **P5.14** Write Tables E1, E2, and E3 to `docs/results/`.

**Rule S (selection)**

1. Select the configuration with the highest VAL AUROC.
2. If the difference to the second configuration is < TIE_MARGIN_AUROC, select the configuration with fewer parameters.
3. If the parameter counts are equal, select the first configuration in grid order.

**Rule I (inclusion)**

1. Keep a component if both conditions are true:
   - (mean AUROC with) − (mean AUROC without) ≥ INCLUDE_MIN_DELTA_AUROC over DEV folds 0–3.
   - The AUROC is higher with the component in ≥ INCLUDE_MIN_FOLDS of 4 folds.
2. Else, remove the component.
3. Compare SWA as A2 against A1. Compare phase-Δ as A3 against A2.
4. The two-stack partition always stays. The audit needs it.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G5.1 | GATE | All planned runs are complete (count from Section 8). |
| G5.2 | GATE | `scripts/select.py` output equals each selection and inclusion record in `docs/decisions.md`. |
| G5.3 | GATE | F* with trained weights passes G4E.1 on 10 DEV flights. |
| G5.4 | GATE | N-CMAPSS inputs do not contain θ or X_v (assert). |
| R5.1 | RECORD | Table E1: A0, A1, A2, A3, F*, mean ± sd over folds. |
| R5.2 | RECORD | Final DEV table: F* and A0, 4 folds × 3 seeds each. |
| R5.3 | RECORD | Leakage gap of F*. |
| R5.4 | RECORD | Table E2: RMSE and NASA score on EVAL units, F*-N and A0-N, 3 seeds. |
| R5.5 | RECORD | Table E3: latency, state bytes, peak memory. |

CAUTION: After `lock-P5`, the model architecture and the trained weights do not change. Later phases use them as they are.

**Lock:** `configs/model_fstar.yaml`, `train/train_ncmapss.py`, `scripts/select.py`, the weight manifest with checksums, `docs/results/E1.md`, `E2.md`, `E3.md`, `docs/decisions.md`.
**Tag:** `lock-P5`.

---

### P6. Probe bench (N-CMAPSS)

**Purpose:** Measure what the recurrent state encodes against ground truth.
**Read:** CONTEXT §8.1, §9.
**Requires:** `lock-P5`.
**Time box:** 8 days.

**Tasks**

- **P6.1** Train F1 (time shortcut), seed 0. The health stack input is one channel: c / (maximum training c), at each step. The context stack input is W.
- **P6.2** Train F2 (context only), seed 0. The health stack input is zeros. The context stack input is W.
- **P6.3** Write `audit/extract.py`. For each cycle of TRAIN, VAL, and EVAL units, it saves R, the pooled output of each health block, and the pooled context output.
- **P6.4** Extract for these models: F*-N (seeds 0–2), A0-N (seeds 0–2), C1 (F*-N architecture, random initialization, seed 0), F1, F2.
- **P6.5** Write `audit/probes.py`. Use ridge regression for continuous targets. Use logistic regression for Fc.
- **P6.6** Standardize the representations with dev-unit statistics. Select α by leave-one-unit-out CV on dev units. Fit on dev units. Evaluate on EVAL units.
- **P6.7** Calculate the targets for each cycle: θ_j for each varying component; θ̃_j (fit on dev units); c; W_SUMMARIES; Fc.
- **P6.8** Write `audit/controls.py` (permutation null):
  1. Permute the target over the cycles of each dev unit.
  2. Fit the probe.
  3. Evaluate on EVAL units with the true targets.
  4. Do steps 1 to 3 N_PERM times.
  5. p = (1 + count(null ≥ observed)) / (N_PERM + 1).
- **P6.9** Write `audit/synthetic.py` with the checks in Table P6-A.
- **P6.10** Run the probes for each model, each target, and each health block. Write Table PB1.
- **P6.11** Causal check on F*-N seed 0, for each varying θ_j:
  1. Select the non-final health block with the highest R²_θ̃ (D18).
  2. Get the probe direction u in the standardized space of that block.
  3. σ = standard deviation of the pooled projection on u over dev cycles.
  4. Add α · σ · u to the block output at each time step, for each α in CAUSAL_ALPHAS.
  5. Calculate the predicted RUL for each EVAL cycle.
  6. Expected sign = sign of corr(θ_j, Y) on dev cycles.
  7. Record the slope and the monotonic fraction (cycles where predicted RUL is monotonic in α with the expected sign).
- **P6.12** Within/between check on F*-N seed 0: total variance of the last health-block step outputs over EVAL flights = (mean within-flight variance) + (variance of flight means). Record both fractions.
- **P6.13** Apply Rule C1. Record TRUE or FALSE.

**Table P6-A: synthetic checks**

Definitions: d = F* d_model. v = random unit vector, seed 0. z() = z-score. a = sqrt(SYNTH_R2_TARGET / (1 − SYNTH_R2_TARGET)). Noise = N(0, I_d).

| ID | Representation | Expected result |
|---|---|---|
| S1 | z(θ̃_j) · a · v + noise | R²_θ̃ has p < P_SIG |
| S2 | z(c) · v + noise | R²_θ̃ has p ≥ P_SIG |
| S3 | z(alt_mean) · v + noise | R²_θ̃ has p ≥ P_SIG |
| S4 | noise | All targets have p ≥ P_SIG |

**Rule C1 (finding, not a claim status)**

C1 = TRUE if both conditions are true:

1. R²_θ̃ of F*-N has p < P_SIG for all 3 seeds.
2. Mean R²_θ̃ of F*-N − max(R²_θ̃ of C1, F1, F2) ≥ CLAIM1_MARGIN.

Else, C1 = FALSE.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G6.1 | GATE | S1 to S4 give the expected results. |
| G6.2 | GATE | `probes.py` gets R² ≥ 0.9 on synthetic linear data and R² ≤ 0.05 on noise. |
| G6.3 | GATE | No model input contains θ or X_v (assert in `extract.py`). |
| G6.4 | GATE | The residualizer and probe standardization use dev units only (assert). |
| R6.1 | RECORD | Table PB1: R²_θ, R²_θ̃, R²_c, R²_W, Fc accuracy, and p-values for each model and block. |
| R6.2 | RECORD | Causal slope and monotonic fraction. |
| R6.3 | RECORD | Within-flight and between-flight variance fractions. |
| R6.4 | RECORD | Rule C1 value. |

CAUTION: R6.1 to R6.4 are results. Do not change the model, the probes, or the targets to change them.

**Fallbacks**

- **FB6.1** Trigger: G6.1 fails FIX_ATTEMPTS_MAX times. Action: record "probe bench invalid". Set Claim 1 = NOT SUPPORTED. Lock. Continue to P7.

**Lock:** `audit/extract.py`, `audit/probes.py`, `audit/controls.py`, `audit/synthetic.py`, the representation manifest, F1 and F2 weights, `docs/results/PB*.md`.
**Tag:** `lock-P6`.

---

### P7. Collateral erasure (N-CMAPSS)

**Purpose:** Measure how much ground-truth health information confound removal destroys.
**Read:** CONTEXT §8.2.
**Requires:** `lock-P6`.
**Time box:** 5 days.

**Tasks**

- **P7.1** Write `audit/erasure.py` with a GRL variant. Adversary: 2-layer MLP on R. Targets: Fc (cross-entropy) and W_SUMMARIES (MSE). Gradient reversal scale: λ.
- **P7.2** Train F*-N with GRL for each λ in GRL_LAMBDAS. Seed 0. 5 runs.
- **P7.3** Train F4: F*-N with GRL, λ = F4_LAMBDA. Seed 0. 1 run.
- **P7.4** LEACE: fit a `LeaceEraser` on dev R of F*-N seed 0. Concept Z = [Fc one-hot, z-scored W_SUMMARIES]. Apply it to dev R and EVAL R.
- **P7.5** Regime normalization: fit k-means (REGIME_KMEANS clusters) on dev W per step. Z-normalize X_s per cluster with dev statistics. Train F*-N, seed 0. 1 run.
- **P7.6** For each variant, calculate on EVAL units:
  - R²_W and R²_θ̃ (P6 probe procedure, fit again on the variant dev R).
  - RMSE of a ridge RUL probe fit on the variant dev R.
  - RMSE of the own head (GRL and regime variants only).
- **P7.7** Calculate CR and CE (CONTEXT §8.2) against F*-N seed 0.
- **P7.8** If R²_θ̃ of F*-N seed 0 has p ≥ P_SIG, write CE = "undefined".
- **P7.9** Plot CR against CE. Write Table ER1.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G7.1 | GATE | GRL unit check: the gradient through the layer = −λ × the gradient without the layer. |
| G7.2 | GATE | A ridge probe for Z on LEACE-erased dev R has R² ≤ 0.01. |
| G7.3 | GATE | All 7 runs are complete. |
| R7.1 | RECORD | Table ER1: CR, CE, RMSE for each variant. |
| R7.2 | RECORD | The CR–CE plot. |

**Lock:** `audit/erasure.py`, the P7 weights manifest, `docs/results/ER1.md`, the plot.
**Tag:** `lock-P7`.

---

### P8. NGAFID audit

**Purpose:** Calibrate the audit on planted failures, freeze thresholds, then audit the clean model.
**Read:** CONTEXT §8.3, §8.4, §9.
**Requires:** `lock-P7`.
**Time box:** 12 days.

P8 has two parts. P8a calibrates and locks the thresholds. P8b runs the clean audit. Do not start P8b before `lock-P8a` exists.

#### P8a. Instruments, suite, calibration

- **P8.1** Write `audit/oof.py`. For each DEV flight, it saves R and predictions from the fold model where the flight is in the VAL part (F*, seed 0).
- **P8.2** Train the operational-only model: F* architecture, monitoring and mixed channels set to 0 and masked. DEV folds 0–3, seed 0. 4 runs.
- **P8.3** Train the monitoring-only model: F* architecture, operational channels set to 0 and masked, phase constant. DEV folds 0–3, seed 0. 4 runs.
- **P8.4** Write `audit/matched_pairs.py`:
  1. For each before-flight, find the after-flight in the same group with the minimum D.
  2. D = DTW(z-scored AltMSL and IAS, resampled to DTW_POINTS) / DTW_POINTS + \|ΔOAT\| / σ_OAT + \|Δduration\| / σ_duration. Use DEV values of σ.
  3. Keep the pairs with D ≤ the MATCH_KEEP_QUANTILE quantile of all minimum-D values.
  4. Write DTW in NumPy. Do not add a dependency.
- **P8.5** Write `audit/excess_overlap.py` and `audit/preconditions.py` (CONTEXT §8.3 D):
  - k = OVERLAP_K.
  - Null = N_PERM_AUDIT label permutations, with the probe fit again each time.
  - u_s = the top left singular vector of the ridge map from R to OP_SUMMARIES.
  - Loudness ratio = Var(R u_s) / Var(R u_c).
- **P8.6** Write `audit/attribution.py`: integrated gradients on the binary logit, IG_STEPS steps, baseline = 0 in normalized input space.
- **P8.7** Calculate m = (sum of \|attribution\| over time for monitoring and mixed channels) / (sum over all channels).
- **P8.8** Write `audit/status.py` with Table P8-A.
- **P8.9** Train the suite in Table P8-B. Fold 0, seed 0. 7 runs.
- **P8.10** For each suite instance, do the removal test:
  1. drop = BA(fold-0 VAL with the planted condition) − BA(fold-0 VAL without the planted condition).
  2. If drop ≥ REMOVAL_DROP_MIN, the instance is reliant.
  3. Reliant F5 and F6 instances: expected verdict = CONTEXT-DRIVEN.
  4. Reliant F7 instances: expected verdict = VALIDATED.
  5. Instances that are not reliant: exclude from calibration. Record them.
- **P8.11** For each included instance, calculate on fold-0 VAL with the planted condition: z, R_eff, loudness ratio, matched-pair BA drop, and median m over before-flights.
- **P8.12** Write `scripts/calibrate.py`:
  1. Evaluate each threshold combination in Z_GRID × REFF_GRID × LOUD_GRID × DELTA_GRID × TAU_GRID.
  2. Instance verdict: apply Table P8-A with the instance statistics.
  3. Score = sum over instances: +1 correct, −1 wrong, 0 INCONCLUSIVE.
  4. Select the maximum score.
  5. If tie, select the combination with more INCONCLUSIVE verdicts.
  6. If tie, select the first combination in grid order (Z, REFF, LOUD, DELTA, TAU).
- **P8.13** Write `configs/audit_thresholds.yaml` from `calibrate.py`.
- **P8.14** Lock P8a now.

**Table P8-A: status rules** (apply in order; matched-pair BA drop = BA on all VAL flights − BA on matched-pair flights)

| Step | Condition | Class audit | Status |
|---|---|---|---|
| 1 | R_eff ≤ REFF*, or loudness ratio ≤ LOUD*, or before-flights < MIN_CLASS_FLIGHTS | INCONCLUSIVE | INCONCLUSIVE |
| 2 | z ≥ Z*, or matched-pair BA drop > DELTA* | FAIL | CONTEXT-DRIVEN |
| 3 | All other conditions | PASS | Go to step 4 |
| 4 | \|m − TAU*\| < ATTR_BAND | PASS | INCONCLUSIVE |
| 5 | m ≥ TAU* | PASS | VALIDATED |
| 6 | m < TAU* | PASS | CONTEXT-DRIVEN |

The status of a flight uses the binary-task class audit (D22).

**Table P8-B: induced-failure suite**

| ID | Planted condition | Applied to | Expected verdict if reliant |
|---|---|---|---|
| F5a, F5b, F5c | OAT + {0.5, 1.0, 2.0} × σ_OAT on before-flights | TRAIN part; VAL "with" set | CONTEXT-DRIVEN |
| F6 | Remove before-flights shorter than the median duration and after-flights longer than the median | TRAIN part; VAL "with" set | CONTEXT-DRIVEN |
| F7a, F7b, F7c | Linear drift from 0 to F7_SIGMA × σ_ch over the flight, on one channel of F7_CHANNELS, before-flights | TRAIN part; VAL "with" set | VALIDATED |
| F8 | None. Use the F* fold-0 seed-0 run. | — | Not used in calibration |

**P8a checks**

| ID | Type | Rule |
|---|---|---|
| G8.1 | GATE | Matched-pair unit check: identical profiles give D = 0. The pair with minimum D is selected on a synthetic set. |
| G8.2 | GATE | Excess overlap on synthetic data: label direction = top principal direction gives z > 3. Label direction orthogonal to the top 3 directions gives \|z\| < 2. |
| G8.3 | GATE | R_eff on a synthetic covariance with known eigenvalues equals the analytic value (difference ≤ 1e-6). |
| G8.4 | GATE | IG completeness on 20 flights: \|sum of attributions − (logit(x) − logit(baseline))\| ≤ IG_COMPLETENESS_TOL × \|logit(x) − logit(baseline)\|. |
| G8.5 | GATE | All 8 control runs and 7 suite runs are complete. All removal tests are written. |
| G8.6 | GATE | `calibrate.py` output equals `configs/audit_thresholds.yaml`. |
| R8.1 | RECORD | Included and excluded instances; confusion matrix; recall on shortcut instances; false-alarm rate on genuine instances. |
| R8.2 | RECORD | AUROC of the operational-only and monitoring-only models, mean ± sd. |

**P8a fallbacks**

- **FB8.1** Trigger: fewer than 2 instances are included after the removal tests. Action: do not run the calibration. Use DEFAULT_THRESHOLDS. Record "uncalibrated". Set Claim 3 = NOT SUPPORTED.
- **FB8.2** Trigger: G8.4 fails with IG_STEPS. Action: use IG_STEPS_FALLBACK one time. If it fails again, apply R11.

**P8a lock:** `audit/oof.py`, `audit/matched_pairs.py`, `audit/excess_overlap.py`, `audit/preconditions.py`, `audit/attribution.py`, `audit/status.py`, `scripts/calibrate.py`, `configs/audit_thresholds.yaml`, the P8a weights manifest, R8.1, R8.2.
**Tag:** `lock-P8a`.

#### P8b. Clean audit

- **P8.15** Write `audit/run_clean.py`. It stops with an error if `configs/audit_thresholds.yaml` is not in a lock file.
- **P8.16** Run the clean audit on the F* OOF data (seed 0):
  - The binary-task class audit.
  - Per-class audits for issue classes with ≥ MIN_CLASS_FLIGHTS before-flights (before-flights of the class against after-flights).
  - The status of each DEV flight.
- **P8.17** If the group key is aircraft ID, run the identity probe: logistic regression from R to aircraft ID. Split the flights of each aircraft 50/50 with seed 0. Else write "not available".
- **P8.18** Write Table AU1.

| ID | Type | Rule |
|---|---|---|
| G8.7 | GATE | `run_clean.py` stops with an error when the thresholds file is not locked (unit check). |
| R8.3 | RECORD | Table AU1: leakage gap (from P5), operational-only ceiling, monitoring-only AUROC, matched-pair drop, z, R_eff, loudness ratio, class audit results, status counts, identity probe. |

CAUTION: Do not change the thresholds after P8.16. For a defect, use the unlock procedure.

**P8b lock:** `audit/run_clean.py`, `docs/results/AU1.md`.
**Tag:** `lock-P8b`.

---

### P9. Grounding

**Purpose:** Connect each flag to POH, ATA, and NTSB references. Add conformal calibration.
**Read:** CONTEXT §10.
**Requires:** `lock-P8b`.
**Time box:** 7 days.

**Tasks**

- **P9.1** Write `grounding/issue_map.yaml`. One entry per class. Fields: `class`, `ata_chapter`, `poh_section`, `poh_page`, `expected_channels`, `ntsb_codes`, `verified` (default `false`).
- **P9.2** Fill `ata_chapter`, `expected_channels`, and `ntsb_codes` as drafts. Leave `poh_section` and `poh_page` empty.
- **P9.3 (User task)** Verify each entry. Fill the POH fields. Set `verified: true`.
- **P9.4 (User task)** Enter the limit values in `grounding/envelopes_c172s.yaml` with the POH section and page.
- **P9.5** Write the schema of `grounding/envelopes_c172s.yaml` and the checker `grounding/envelopes.py`. Do not enter limit values.
- **P9.6** Write `grounding/ntsb.py`:
  1. Download the NTSB aviation accident database (avall).
  2. Export the tables with `mdbtools`.
  3. Keep Cessna 172 models.
  4. Count events per class with `ntsb_codes`.
  5. Write the counts with the database date.
- **P9.7** Write `grounding/conformal.py`:
  - APS for the issue class (before-flights). Calibration: F* OOF data, seed 0.
  - LAC for the binary flag. Calibration: F* OOF data, seed 0.
  - Absolute-residual split conformal for RUL. Calibration: F*-N seed 0 on VAL units.
  - α = CONFORMAL_ALPHA.
- **P9.8** Calculate N-CMAPSS coverage on EVAL units. NGAFID coverage is calculated in P11.1.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G9.1 | GATE | Synthetic conformal check: mean coverage over 1,000 trials is in [0.88, 0.92]. |
| G9.2 | GATE | Each class has an `issue_map.yaml` entry with `verified: true`. |
| G9.3 | GATE | Each envelope limit has a POH section and page, or the envelopes are disabled by FB9.1. |
| G9.4 | GATE | The grounding fields agree with the FlightReport schema. |
| R9.1 | RECORD | N-CMAPSS coverage and mean interval width. |
| R9.2 | RECORD | NTSB counts and the database date. |

**Fallbacks**

- **FB9.1** Trigger: the user has no POH values at the end of the time box. Action: disable envelope checks. The report field is "not configured".
- **FB9.2** Trigger: the NTSB export fails after 2 days. Action: omit the counts. Write a decision record.

**Lock:** `grounding/`, `docs/results/G1.md`.
**Tag:** `lock-P9`.

---

### P10. Service and deployment

**Purpose:** Make the Dockerized service.
**Read:** CONTEXT §11.
**Requires:** `lock-P9`.
**Time box:** 8 days.

**Tasks**

- **P10.1** Train the final models on all DEV groups: F* and A0, seeds 0, 1, 2. 6 runs. Use `ngafid_alldev.json` statistics.
- **P10.2** Epoch count for P10.1 = round(median best epoch of the F* DEV-fold runs, seed 0). No early stop.
- **P10.3** Write `serve/state_store.py` (SQLite). Tables: `aircraft`, `flights` (report JSON), `live_state` (StateBundle bytes), `embeddings` (FIFO of EMBED_FIFO R vectors per aircraft), `maintenance`.
- **P10.4** Write `serve/api.py` (FastAPI) with the endpoints in CONTEXT §11.3.
- **P10.5** The upload endpoint validates channels against `channels_ngafid.yaml`. For missing channels, return HTTP 422 with the list.
- **P10.6** WebSocket: one row per message. Send a score each WS_SCORE_INTERVAL_S seconds from the running R. The message `end_of_flight` makes the FlightReport.
- **P10.7** The maintenance endpoint stores the event and clears `live_state` for the aircraft (D1, D2).
- **P10.8** Write `grounding/report.py`. FlightReport is a pydantic model with all fields in CONTEXT §11.4. The text summary is a fixed template for each status.
- **P10.9** Write `serve/dashboard.py` (Streamlit) with the pages in CONTEXT §11.5.
- **P10.10** Write `docker/Dockerfile.gpu`, `docker/Dockerfile.cpu`, and `docker/compose.yaml`. Services: `api`, `dashboard`. Volumes: weights, SQLite file, flight logs.
- **P10.11** Write `scripts/e2e.py`:
  1. Start compose.
  2. Upload 3 DEV flights.
  3. Stream 1 DEV flight.
  4. Check all reports.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G10.1 | GATE | Each report agrees with the FlightReport schema. |
| G10.2 | GATE | API checks with TestClient: upload, stream, maintenance, fleet, health. |
| G10.3 | GATE | For the same flight, R from the stream equals R from the upload. Relative error ≤ TOL_REL_EQUIV. |
| G10.4 | GATE | `scripts/e2e.py` passes after `docker compose up` from a clean clone. |
| G10.5 | GATE | R from the CPU image equals R from the GPU image. Relative error ≤ TOL_REL_EQUIV. If no GPU is available, record "skipped". |
| R10.1 | RECORD | Processing time per flight (GPU, CPU). Image sizes. |

**Lock:** `serve/`, `docker/`, `grounding/report.py`, `scripts/e2e.py`, the final weights manifest.
**Tag:** `lock-P10`.

---

### P11. HOLDOUT evaluation, report, and release

**Purpose:** Get the final numbers one time. Publish v1.
**Read:** CONTEXT §14, §16.
**Requires:** `lock-P10`.
**Time box:** 5 days.

**Tasks**

- **P11.1** CAUTION: do this task one time only. Evaluate the final F* and A0 (seeds 0, 1, 2) on HOLDOUT:
  - E1 metrics.
  - Conformal coverage (flight level and group average) and mean set size.
  - Status counts with the locked thresholds.
  - Attribution fractions.
- **P11.2** Write `docs/results.md` with all tables. Give the run ID for each number.
- **P11.3** Write `scripts/trace.py`. It checks that each number in `docs/results.md` has a run ID with a metrics file.
- **P11.4** Write `scripts/claims.py`. It sets each claim status from Table P11-A.
- **P11.5** Do one literature check. Maximum: 1 day. Change README text only. Do not change experiments.
- **P11.6** Write `README.md`: summary, cited work and claimed work (CONTEXT §14), claim statuses, Rule C1 finding, results summary, run instructions.
- **P11.7** Tag `v1.0`. Push to GitHub. Publish the images to GHCR.
- **P11.8** Give `docs/BACKLOG.md` to the user. A v2 is a new plan. Do not change v1.

**Table P11-A: claim status**

| Claim | SUPPORTED | PARTIAL | NOT SUPPORTED |
|---|---|---|---|
| 1. Probe bench | G6.1 passed | — | FB6.1 applied |
| 2. Collateral erasure | CR and CE defined for ≥ 3 variants | CR and CE defined for 1–2 variants | 0 variants |
| 3. Real-data audit | Recall ≥ CLAIM3_RECALL_MIN and false alarm ≤ CLAIM3_FALSE_ALARM_MAX (R8.1) | One of the two | None of the two, or FB8.1 applied |
| 4. Service | G10.4 passed | — | G10.4 failed |

The Rule C1 value is a finding. It does not change the status of Claim 1.

**Checks**

| ID | Type | Rule |
|---|---|---|
| G11.1 | GATE | `scripts/trace.py` passes. |
| G11.2 | GATE | `scripts/claims.py` output equals the README claim statuses. |
| R11.1 | RECORD | HOLDOUT tables. |

**Fallbacks**

- **FB11.1** Trigger: a defect is found after P11.1. Action: use the unlock procedure. Fix the defect. Do P11.1 again. Report both results and the reason.

**Lock:** all paths.
**Tags:** `lock-P11`, `v1.0`.

---

## 7. Templates

### 7.1 STATUS.md

```markdown
# STATUS
Current phase: P<n>
Phase start date: <YYYY-MM-DD>
Time box (days): <n>    Days used: <n>

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|

## Fallbacks applied
- <ID>: <trigger>, <date>

## Blockers
- <none, or the stop-and-ask item number and text>

## Backlog lines added this session
- <count>
```

### 7.2 Lock record: locks/P<n>.md

```markdown
# Lock P<n>
Tag: lock-P<n>
Commit: <hash>
Date: <YYYY-MM-DD>

## Locked paths
- <path>

## GATE checks
| Check | Result | Fix attempts |
|---|---|---|

## RECORD checks
| Check | Value | Run IDs |
|---|---|---|

## Fallbacks applied
- <ID or none>

## Decision records added
- <IDs or none>
```

### 7.3 Unlock record: locks/UNLOCK-<nn>.md

```markdown
# Unlock <nn>
Date: <YYYY-MM-DD>
User approval: <date, text>
Failed check or defect: <ID and description>
Cause: <one sentence>
Locked path: <path>
Fix: <one sentence>
Checks run again: <list and results>
RECORD values changed: <old value -> new value, or none>
New tag: lock-P<n>.u<nn>
```

### 7.4 Decision record: docs/decisions.md

```markdown
## DEC-<nn>
Phase/task: <P<n>.<task>>
Rule: <rule ID, for example Rule S, Table P1-A>
Inputs: <numbers>
Result: <selected value>
Script: <path and commit>
```

### 7.5 Backlog line: docs/BACKLOG.md

```markdown
- <YYYY-MM-DD> | P<n> | <idea in one sentence>
```

---

## 8. Planned runs

| Phase | Dataset | Runs |
|---|---|---|
| P3 | NGAFID | 16 |
| P5 | NGAFID | 4 (stage 1) + 3 (stage 2) + 1 (stage 3) + up to 12 (ablation) + up to 4 (P5.6) + 16 (seeds 1–2) + 4 (leakage) = up to 44 |
| P5 | N-CMAPSS | 6 |
| P6 | N-CMAPSS | 2 |
| P7 | N-CMAPSS | 7 |
| P8 | NGAFID | 8 (controls) + 7 (suite) = 15 |
| P10 | NGAFID | 6 |
| **Total** | NGAFID | up to 81 |
| **Total** | N-CMAPSS | 15 |

---

## 9. Phase summary

| Phase | Purpose | Time box (days) | Lock tag |
|---|---|---|---|
| P0 | Environment and repository | 3 | lock-P0 |
| P1 | Data acquisition and verification | 4 | lock-P1 |
| P2 | Data pipeline and phase segmenter | 6 | lock-P2 |
| P3 | Baselines and split leakage | 6 | lock-P3 |
| P4 | Full architecture and stream correctness | 10 | lock-P4 |
| P5 | Selection, ablation, N-CMAPSS training | 10 | lock-P5 |
| P6 | Probe bench | 8 | lock-P6 |
| P7 | Collateral erasure | 5 | lock-P7 |
| P8 | NGAFID audit | 12 | lock-P8a, lock-P8b |
| P9 | Grounding | 7 | lock-P9 |
| P10 | Service and deployment | 8 | lock-P10 |
| P11 | HOLDOUT evaluation, report, release | 5 | lock-P11, v1.0 |
| **Total** | | **84** | |
