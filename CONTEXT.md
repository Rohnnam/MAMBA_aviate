# Project Context: Streaming Fleet Health Monitor with an Audited Recurrent State

Working title: **FleetState** (placeholder).

Read this whole file before writing code, choosing libraries, or proposing changes. Sections 12 (non-goals) and 14 (positioning) define what this project is not; respect them.

---

## 1. One-paragraph summary

A small hybrid state-space model (Mamba blocks + sliding-window attention) ingests aircraft sensor streams at 1 Hz and maintains a **persistent, per-aircraft recurrent state** that is updated flight by flight in constant memory. The state is partitioned into an operational-context sub-state and a health sub-state. The model outputs a per-flight maintenance-need score and an issue-class set. The project's core is an **audit layer** that measures what the recurrent state actually encodes: on simulated turbofan data (N-CMAPSS), against ground-truth component health parameters; on real Cessna 172 fleet data (NGAFID), via a precondition-gated, abstaining confound test and matched-profile comparisons. Every flag the deployed service emits carries a calibrated prediction set, a validity status (VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE), channel-group attribution, POH envelope checks, and NTSB/ATA grounding. Served as a Dockerized FastAPI service with a state store and a dashboard.

---

## 2. What gets built (deliverables)

1. **Model package**: hybrid SSM with partitioned state, phase-conditioned Δ, streaming (recurrent) inference mode, and parallel (training) mode with a verified equivalence test.
2. **Training pipelines** for NGAFID (classification) and N-CMAPSS (RUL regression).
3. **Audit package**:
   - Ground-truth probe bench (N-CMAPSS) with controls.
   - Collateral-erasure measurement (GRL and LEACE variants).
   - Real-data confound audit (NGAFID): split-leakage test, operational-only ceiling, matched-profile pairs, null-calibrated excess overlap with precondition gating.
   - Induced-failure suite that the audit must catch (Section 9).
4. **Grounding layer**: issue-class → ATA chapter / POH section / NTSB query map; POH Section 2 envelope checks; conformal calibration.
5. **Serving**: FastAPI service, per-aircraft state store, streaming WebSocket ingest, Streamlit dashboard, GPU and CPU Docker images, docker-compose.
6. **Results report**: ablation tables, probe-bench tables, collateral-erasure table, induced-failure confusion matrix, streaming benchmarks.

---

## 3. Constraints

- Free tools, data, and services only. No paid APIs or keys.
- Hardware: single RTX 4060 (8 GB VRAM). Model size target: 1–5M parameters.
- `mamba-ssm` fused CUDA kernels require Linux + CUDA (use WSL2 on Windows). Keep a pure-PyTorch selective-scan fallback for CPU images and for the modified-Δ variant if the fused kernel can't be patched cleanly.
- No LLM free-text generation anywhere in the output path. Any human-readable text is template-filled from computed values only.
- Do not reproduce copyrighted text (POH content) in the repo or outputs. Store limit values with section/page references; reference sections, don't copy prose.

---

## 4. Datasets

### 4.1 NGAFID Aviation Maintenance Dataset (primary, real data)

- Source: Yang & Desell, "A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID" (arXiv 2210.07317). Download: Zenodo DOI 10.5281/zenodo.6624956 or Kaggle (`hooong/aviation-maintenance-dataset-from-the-ngafid`). Helper code: github.com/hyang0129/NGAFIDDATASET.
- Scale: 31,177 flight hours, 28,935 flights, 2,111 unplanned maintenance events clustered into 36 issue types. Benchmark subset: 19 classes, 11,446 flights (5,844 after-maintenance, 5,602 before-maintenance).
- Origin: single flight school, all Cessna 172S, 23 sensors at 1 Hz. ~4.3 GB.
- Format: `flight_header.csv` (indexed by `Master Index`) + flight data in parquet (load with dask). Header links to flight rows via the master index.
- Labels: flights annotated as before / after maintenance (some on the day of maintenance). Only the first 5 flights before and after each event (plus any during maintenance) were extracted.
- Privacy: aircraft serial number and flight date were removed from the public release.

**Expected channels (verify against the downloaded header before writing any channel config):**
`volt1, volt2, amp1, amp2, FQtyL, FQtyR, E1 FFlow, E1 OilT, E1 OilP, E1 RPM, E1 CHT1–4, E1 EGT1–4, OAT, IAS, VSpd, NormAc, AltMSL`.

**Channel groups used throughout the project:**

| Group | Channels | Rationale |
|---|---|---|
| Monitoring | volt1–2, amp1–2, E1 OilT, E1 OilP, E1 CHT1–4, E1 EGT1–4, FQtyL, FQtyR | Measure system state; primary carriers of fault signal |
| Mixed (pilot-commanded) | E1 RPM, E1 FFlow | Health-relevant but dominated by throttle/mixture settings |
| Operational | AltMSL, IAS, VSpd, NormAc, OAT | Flight profile, piloting style, weather |

Notes:
- FQtyL/R decrease with time-in-flight; treat as time-correlated when interpreting attribution.
- CHT/EGT depend strongly on power setting. This is why the health stack receives context-stack output (Section 5.3) rather than raw monitoring channels alone.
- Prior work on NGAFID reports that the operational-pattern channels dominate variance and that fault-relevant structure sits in minor PCA components (reported 12th–18th). The audit (Section 8) is designed for exactly this regime.

**Day-one verification checklist (must be completed before modeling):**
1. Full list of `flight_header.csv` columns. Specifically check for: an anonymized aircraft identifier, a maintenance-event identifier, `date_diff`, `flight_length`, `number_flights_before`, a predefined split/fold column.
2. Exact label encoding for before / after / same-day.
3. Exact channel names and units.
4. Flight-length distribution (expected ~1 h median at 1 Hz).
5. Missingness rate per channel (~1% NaN reported by downstream work).

Write findings to `docs/data_card_ngafid.md`. Everything in Section 8.3 depends on items 1–2.

**Split policy (non-negotiable):**
- Never use a stratified random split by flight. At least one recent paper (LiteInception, arXiv 2604.01725) used a stratified 8:2 random split, which very likely puts the same aircraft and the same maintenance event in both train and test.
- If an aircraft ID exists: group k-fold by aircraft.
- If not: group k-fold by maintenance event (all flights around one event share an aircraft).
- The original NGAFID-MC paper validated on unseen tail numbers; that is the comparison standard.

### 4.2 N-CMAPSS (calibration bench, simulated with ground truth)

- Source: Arias Chao, Kulkarni, Goebel, Fink (2021), "Aircraft Engine Run-to-Failure Dataset under Real Flight Conditions for Prognostics and Diagnostics", *Data* 6(1):5. Download from the NASA Prognostics Center of Excellence data repository (free).
- Generation: real recorded flight profiles fed into the CMAPSS turbofan model; degradation imposed through health parameters θ. Full run-to-failure histories from healthy state.
- Files: eight subsets (DS01–DS08), HDF5 with `_dev` / `_test` splits. Variables:
  - `W`: scenario descriptors (altitude, Mach, TRA, T2).
  - `X_s`: 14 measured sensors.
  - `X_v`: virtual (unobservable) sensors.
  - `T`: health parameters θ (efficiency and flow modifiers for fan, LPC, HPC, HPT, LPT; verify exact names).
  - `Y`: RUL.
  - `A`: auxiliary (unit, cycle, flight class `Fc`, health state `hs`).
- Flight classes: 1 = 1–3 h, 2 = 3–5 h, 3 = >5 h. Each flight covers climb, cruise, descent.
- RUL label: Y = TUL − C (total useful life minus elapsed cycles).
- θ is constant within a flight; degradation updates per cycle. **Consequence used by the audit:** within-flight state variation is operational by construction; health enters only between flights.
- Only some θ components vary in each subset (e.g. DS01: HPT efficiency only; DS02/DS03: LPT efficiency and flow plus HPT efficiency). Probe only the components that vary in the subset being used. Constant θ components are excluded from probe targets.
- Some subsets permit between-flight health improvements within allowable limits (maintenance-like). Check per subset.
- Size: ~63M timestamps across the dataset. At 1 Hz, class-3 flights exceed 18,000 steps. **Downsample to 0.1 Hz** (or chunk with state carry) for 8 GB VRAM.

**Input rules for N-CMAPSS:**
- Operational stack input: `W`.
- Health stack input: `X_s`.
- `X_v` and `θ` are **never** model inputs. They are analysis targets only.
- Use the official dev/test unit split in each file. All probes use group splits by unit.

Recommended starting subset: **DS02** (multiple θ components varying, widely used). Add DS01 as a single-component sanity case.

### 4.3 C-MAPSS (optional sanity baseline only)

One row per flight cycle, 128–543 cycles per engine. Short sequences; no flight phases, no within-flight dynamics. Do not use as a primary dataset. At most, report vanilla-model parity on FD001 to show the implementation is not broken.

---

## 5. Model architecture

### 5.1 Overview

```
operational channels ──► [Context stack: L_c × (Mamba block)] ──► h^C_t ─┐
                                                                         │ (concat)
monitoring + mixed  ─────────────────────────────────────────────────────┤
channels                                                                 ▼
                               [Health stack: L_h × (Mamba block), SWA every k-th block] ──► h^H_t
                                                                                             │
                       phase p_t ──► Δ bias (both stacks)                                    ▼
                                                                                   heads read h^H only
```

- Context stack: operational channels only.
- Health stack: monitoring + mixed channels, concatenated with context-stack outputs at each step. Monitoring readings are meaningful only relative to operating point.
- All prediction heads read **only** from the health stack. This is the routing constraint. Whether the health stack nonetheless encodes context or shortcuts is exactly what the audit measures.

### 5.2 Selective SSM block (math)

Continuous form:
```
h'(t) = A h(t) + B x(t)
y(t)  = C h(t)
```

Zero-order-hold discretization with input-dependent parameters:
```
Ā_t = exp(Δ_t A)
B̄_t = (Δ_t A)^{-1} (exp(Δ_t A) − I) Δ_t B_t   ≈ Δ_t B_t
h_t = Ā_t ⊙ h_{t−1} + B̄_t x_t
y_t = C_t h_t + D x_t
```

Selectivity:
```
B_t = W_B x_t
C_t = W_C x_t
Δ_t = softplus(W_Δ x_t + b_Δ + e_{p_t})      ← e_{p_t}: phase bias (Section 5.4)
```

- Mamba-1: diagonal real A, S4D-real initialization (A_n = −(n+1)).
- Mamba-2 (SSD): scalar A per head, larger state.
- Run both as an ablation axis. Do not assume Mamba-2 wins in a hybrid; the Jamba-1.5 report found Mamba-1 + attention outperformed Mamba-2 + attention at their scale.

### 5.3 Sliding-window attention (SWA)

```
SWA(Q,K,V)_t = softmax( q_t K_{t−W+1:t}^T / √d ) V_{t−W+1:t}
```

- Window W: sweep {64, 128, 256, 512} seconds.
- Insert one SWA layer every k-th health-stack block (k ∈ {2, 3}).
- Memory per SWA layer in streaming: ring buffer of W × d (keys and values). Bounded, independent of flight length.
- **Do not use global attention anywhere in the streaming path.** A global KV cache grows with sequence length and breaks the constant-memory design. Samba (Mamba + sliding-window attention; Ren et al.; verify citation) is the precedent pattern.

### 5.4 Phase-conditioned Δ

Flight phase p_t ∈ {taxi, takeoff, climb, cruise, descent, approach/landing} is computed by a deterministic rule-based segmenter over AltMSL, IAS, VSpd, RPM, with hysteresis:
- Field elevation estimated from the first and last 60 s of AltMSL (no AGL channel).
- Taxi: IAS below threshold and altitude near field elevation.
- Takeoff: IAS crossing rotation range with high RPM near field elevation.
- Climb / descent: sustained VSpd sign beyond threshold.
- Cruise: |VSpd| small, altitude above pattern altitude.
- Approach / landing: descent within final band above field elevation through touchdown.

The segmenter must be validated by manual inspection of ≥20 flights (store screenshots in `docs/phase_validation/`).

e_p is a learned per-phase, per-channel bias added to the Δ pre-activation, initialized at zero. Variant: initialize with positive bias in takeoff/climb (expect larger state updates during transients). This is a design choice, not a claimed contribution.

Implementation: Δ is computed inside the Mamba block before the scan. Either subclass the `mamba_ssm` block and add the phase bias to `dt` before the scan call (check the installed version's `forward` and `step` signatures), or use the pure-PyTorch scan for this variant. Both forward (parallel) and step (recurrent) paths must apply the same bias.

### 5.5 Heads

**NGAFID:**
- Per-flight pooled health state: end-of-flight h^H (streaming-compatible). Ablate against mean over cruise phase.
- Binary head: maintenance-need logit (before vs after).
- Issue-class head: 19-way (benchmark subset) or 36-way (full), trained only on before-maintenance flights.

**N-CMAPSS:**
- End-of-flight h^H → RUL regression.
- Optional auxiliary head for `hs`.

### 5.6 Default sizes (starting point)

| Item | Value |
|---|---|
| d_model | 64–128 |
| d_state | 16 |
| expand | 2 |
| Context stack | 2 blocks |
| Health stack | 4 blocks |
| SWA | every 2nd or 3rd block |
| Parameters | ~1–5M |

### 5.7 Training details

- AdamW, lr 1e-3 with warmup and cosine decay, weight decay 0.01, gradient clip 1.0, bf16 autocast.
- Full flights where memory permits (NGAFID ≤ ~2 h at 1 Hz). If OOM: crop, or chunk with state carry if the installed kernel supports initial states.
- Normalization: per-channel z-score from training-fold statistics. Ablation: per-aircraft baseline normalization (requires aircraft ID).
- Missing values: causal forward-fill plus a per-channel missingness mask as input.
- 3–5 seeds for every reported number; report mean ± sd.

### 5.8 Streaming mode

Per aircraft, persist:
- SSM state per block: d_inner × d_state.
- Convolution state per block: d_inner × (d_conv − 1).
- SWA ring buffer per attention layer: W × d (keys and values).
- Metadata: model version hash, flights ingested, last update timestamp, last maintenance event.

State size ≈ Σ_blocks (d_inner·d_state + d_inner·(d_conv−1)) + Σ_SWA (2·W·d) floats. Compute and report it; expected order of a few hundred KB per aircraft at default sizes.

**Required test:** streaming–parallel equivalence. Run the recurrent step over a full flight and compare to the parallel forward. Max abs error must be below tolerance (e.g. 1e-4 relative in fp32). CaMBRAIN (arXiv 2605.28792) reports this kind of check for Mamba streaming.

Other rules:
- Cross-flight persistence: carry state across consecutive flights of the same aircraft/unit. Validate on N-CMAPSS, which has full run-to-failure histories. NGAFID only has ~5 flights either side of each event, so cross-flight persistence can't be validated there; on NGAFID, streaming is validated within-flight.
- Maintenance event policy: on a logged maintenance event, reinitialize h^H to its learned initial state and keep h^C. Ablate (reset vs no reset) on N-CMAPSS subsets that include health improvements.
- Model update policy: states are tied to the model hash. On model change, replay stored flight logs or reset. Never mix states across model versions.

---

## 6. Data pipeline

- `data/ngafid.py`: header loading, dask parquet reading, per-flight tensors, group-split generation, channel-group masks.
- `data/ncmapss.py`: HDF5 loading, downsampling, per-cycle segmentation, unit-group splits, θ residualization utilities.
- `data/phases.py`: rule-based phase segmenter with hysteresis plus a unit test on synthetic profiles.
- `configs/channels_ngafid.yaml`: channel → group mapping (fill from the verified header).
- Caching: preprocessed per-flight `.pt` or `.npz` shards on disk. Never re-read raw parquet in training loops.

---

## 7. Experiments (training side)

### E1. NGAFID baselines and split leakage
- Models: vanilla Mamba; Mamba + SWA; + partition; + phase-Δ; full model. Mamba-1 and Mamba-2 variants.
- Splits: random-by-flight (leaky, reported only to quantify inflation) versus group split (aircraft or event).
- Metrics: AUROC, balanced accuracy, F1 (binary); macro-F1 (issue class).
- **Split-leakage gap** = metric(random) − metric(group). Report per model.
- Re-run at least one published architecture (InceptionTime or the convolutional-transformer baseline from the NGAFID-MC paper) under the group split for a fair reference point.

### E2. N-CMAPSS RUL parity
- Vanilla versus full model on DS02 (and DS01).
- Metrics: RMSE and NASA scoring function, where d = predicted − true:
  ```
  s = Σ exp(−d/13) − 1   for d < 0
  s = Σ exp(d/10) − 1    for d ≥ 0
  ```
- Goal: competitive parity, not state of the art.

### E3. Streaming benchmarks
- Per-step latency (ms) on GPU and CPU.
- State bytes per aircraft.
- Peak memory vs sequence length for the full model, compared against a transformer baseline with a global KV cache.
- Streaming–parallel equivalence error.

---

## 8. Audit layer (core of the project)

### 8.1 Ground-truth probe bench (N-CMAPSS)

Extract end-of-flight states h^H, h^C, and the full concatenated state for every cycle of every unit, for each trained model variant and each block.

**Targets:**
- θ_j for each varying component j.
- θ̃_j: θ_j residualized on elapsed cycle count c and flight class Fc. Fit the residualization on training units only (linear plus a spline in c).
- c (elapsed cycles): the time shortcut.
- W summaries per flight (mean and max altitude, mean Mach, mean TRA, T2 stats): operational context.
- Fc.

**Probes:**
- Ridge regression (classification for Fc), regularization chosen by inner CV.
- Group split by unit. Report held-out R² (or accuracy for Fc).

**Key quantities:**

| Quantity | Meaning |
|---|---|
| R²_θ | Raw health decodability. Inflated by time correlation. |
| **R²_θ̃** | Health decodability beyond elapsed time and flight class. **The headline number.** |
| R²_c | Time-shortcut decodability. |
| R²_W | Context leakage into the health sub-state. |

**Controls (all required):**
1. Random-init model, same architecture: probe its states (capacity baseline).
2. Control task: probe for a random but consistent per-unit label mapping (Hewitt & Liang selectivity analogue). Selectivity = R²(real) − R²(control).
3. Label permutation within the training fold: null distribution for each R².
4. Context-only model (input W only) and time-only model (input c only): see Section 9.

**Causal check:** move h^H along the unit-normalized probe direction for θ_j (in whitened state coordinates) by α ∈ [−2σ, 2σ] and measure predicted RUL. Pass if predicted RUL changes monotonically in the physically correct direction (efficiency loss → RUL decrease). Report the slope and the monotonicity fraction.

**Within/between decomposition:** because θ is constant within a flight, within-flight variance of h^H is context-driven by construction. Report:
- Fraction of h^H variance that is within-flight vs between-flight.
- R²_θ̃ computed on the between-flight component only.

### 8.2 Collateral-erasure measurement (N-CMAPSS)

Confound-removal variants:
- **GRL**: gradient-reversal adversary on h^H predicting Fc and W summaries (domain-adversarial training). Sweep λ.
- **LEACE**: closed-form linear concept erasure applied post hoc to frozen h^H with respect to Fc and W summaries (EleutherAI `concept-erasure` package; verify package name and API).
- **Condition normalization**: standard per-operating-regime normalization baseline.

Definitions:
```
Context removal  CR = 1 − R²_W(after) / R²_W(before)
Collateral erasure CE = 1 − R²_θ̃(after) / R²_θ̃(before)
```

Report CR and CE together with RUL RMSE after erasure. The deliverable is a CR–CE frontier over λ: how much true health information each confound-removal method destroys per unit of context removed. Plain-language interpretation: debiasing is not free, and this measures its price against ground truth.

### 8.3 Real-data audit (NGAFID, no ground truth)

**A. Split leakage.** E1's random-vs-group gap. If an aircraft ID exists, also probe h^H for aircraft identity (identity decodability).

**B. Operational-only ceiling.**
- Train the same architecture on operational channels only. Its balanced accuracy on before/after = **confound ceiling**: how much of the label is predictable from flight profile and weather alone.
- Train a monitoring-only model for comparison.
- If the operational-only model is well above chance, the label is confounded with profile, and the full model's accuracy must be interpreted against that ceiling.

**C. Matched-profile pairs.**
- For each before-maintenance flight, find an after-maintenance flight from the same maintenance event (hence same aircraft) minimizing:
  ```
  D = DTW(AltMSL, IAS profiles resampled to 256 pts) + a·|ΔOAT_mean| + b·|Δduration|
  ```
- Keep pairs with D below threshold (report the threshold and pair count).
- Report model accuracy on matched pairs vs all pairs. A large drop means the model relied on profile differences.

**D. Null-calibrated excess overlap with preconditions.** Population-level, per class or per binary task. Computed on pooled per-flight states S (n × d, centered).
- Top-k principal directions V_k of S (k ∈ {1, 3, 5}).
- Probe direction w (logistic regression on S for the label).
- Overlap:
  ```
  O(w) = ‖V_k V_kᵀ w‖² / ‖w‖²
  ```
- Null: retrain the probe on permuted labels M = 200 times → O_null distribution. Report excess = O − mean(O_null) and z-score.
- Preconditions:
  - Effective rank R_eff = exp(−Σ p_i log p_i), with p_i = λ_i / Σλ, must exceed threshold.
  - Loudness ratio LR = Var(S u_s) / Var(S u_c) must exceed threshold, where u_s is the unit direction of a ridge map from S to operational summaries (first component if multi-output) and u_c = w/‖w‖.
  - Starting thresholds R_eff > ~10 and LR > 1.3 were derived on language-model representations in earlier experiments. **They must be re-calibrated here** using the induced-failure suite (Section 9) before being trusted.
- If preconditions fail → INCONCLUSIVE. The test abstains rather than answering.

**E. Per-flight attribution.**
- Integrated gradients (32–64 steps, baseline = training-mean flight, or zeros after normalization), summed over time per channel group.
- Output fractions: monitoring / mixed / operational.

### 8.4 Validity status assignment (per flag)

Two levels:
1. **Class-level audit** (population): passes if (D) shows no significant excess overlap with preconditions met AND (C) matched-pair accuracy is within tolerance of overall accuracy. Fails if either test shows profile reliance. Unmet preconditions or too few samples → class status INCONCLUSIVE.
2. **Flight-level evidence**: monitoring + mixed attribution fraction ≥ τ (calibrate τ on induced failures).

| Status | Rule |
|---|---|
| VALIDATED | Class audit passed AND flight-level monitoring attribution ≥ τ |
| CONTEXT-DRIVEN | Class audit failed, OR operational attribution dominates for this flight |
| INCONCLUSIVE | Class audit INCONCLUSIVE, or attribution near τ within uncertainty |

---

## 9. Induced-failure suite (the receipts)

The audit is only trustworthy if it catches failures planted on purpose. Every claim about the audit must cite this table.

**N-CMAPSS:**

| ID | Planted condition | Expected audit result |
|---|---|---|
| F1 | Time-shortcut model: health stack fed only a cycle-counter channel | High R²_c, R²_θ̃ ≈ control level |
| F2 | Context-only model: input W only | Low R²_θ̃, high R²_W |
| F3 | Full model, clean | R²_θ̃ significantly above controls |
| F4 | GRL at extreme λ | CE high (collateral damage detected) |

**NGAFID:**

| ID | Planted condition | Expected audit result |
|---|---|---|
| F5 | OAT offset +x°C added to before-maintenance training flights only | CONTEXT-DRIVEN; accuracy collapses when offset removed at test |
| F6 | Training set subsampled so before-maintenance flights skew longer | Operational-only ceiling rises; matched-pair accuracy drops; CONTEXT-DRIVEN |
| F7 | Synthetic fault: small drift injected into one CHT channel for before flights only | VALIDATED; attribution concentrated on CHT |
| F8 | Clean | Reported as-is |

**Outputs:**
- Confusion matrix: planted condition × audit verdict.
- Recall of planted shortcuts; false alarm rate on F3/F7/F8.
- Threshold calibration (τ, LR, R_eff cut-offs) is done on this suite and frozen before evaluating clean results.

---

## 10. Grounding layer

### 10.1 Issue map

`grounding/issue_map.yaml`: one entry per NGAFID issue class (built from the dataset's label list):

```yaml
- ngafid_class: <name from dataset>
  ata_chapter: <e.g. 24 Electrical Power, 28 Fuel, 74 Ignition, 77 Engine Indicating,
                78 Exhaust, 79 Oil, 80 Starting, 85 Reciprocating Engine — verify numbering>
  poh_section: <Cessna 172S POH, GAMA format: §2 Limitations / §3 Emergency / §7 Systems — section + page only>
  expected_channels: [list of monitoring channels physically linked to this system]
  ntsb_query: <CAROL search terms for C172 events involving this system>
```

`expected_channels` is used to check physical plausibility of attribution. A flag for an oil-system issue whose attribution sits on OAT and IAS is suspicious regardless of the audit.

### 10.2 Envelope checks

- Monitoring-channel limits (oil temperature/pressure ranges, CHT/EGT limits where published, electrical) transcribed from POH Section 2 with section and page reference.
- Store in `grounding/envelopes_c172s.yaml` with source fields.
- Each flight report lists any violations with their source.

### 10.3 NTSB precedent

- Free NTSB data (CAROL / downloadable database).
- Per issue class: count of C172 events involving the same system, with event IDs.
- Precedent is context for the flag, not evidence for it. Label it that way in the report.

### 10.4 Conformal calibration

- **Issue class**: split conformal with APS or RAPS → prediction set at target coverage (e.g. 90%).
- **Binary flag**: conformal threshold with coverage guarantee.
- **N-CMAPSS RUL**: split conformal or CQR intervals.
- Calibration set is group-split (aircraft / event / unit) and disjoint from training. Exchangeability is assumed **across groups**, not across flights. Use one randomly sampled flight per group, or report per-group coverage.
- Always report empirical coverage on held-out groups next to target coverage.

---

## 11. Serving and deployment

### 11.1 Services (docker-compose)

- `api`: FastAPI + uvicorn. Loads model, runs streaming updates.
- `state`: SQLite file by default (Redis optional). Per-aircraft serialized state + metadata.
- `dashboard`: Streamlit fleet view.
- Volumes: model weights, state DB, ingested flight logs (needed for replay on model update).

### 11.2 Images

- `Dockerfile.gpu`: CUDA runtime base, pinned torch + mamba-ssm versions (build friction is real; pin and document).
- `Dockerfile.cpu`: pure-PyTorch scan, same API.

### 11.3 Endpoints

```
POST /v1/aircraft/{aircraft_id}/flights        upload one flight (CSV/parquet); streams through
                                               recurrent mode; returns FlightReport
WS   /v1/aircraft/{aircraft_id}/stream         1 Hz rows in; rolling health score out every N s
POST /v1/aircraft/{aircraft_id}/maintenance    log maintenance event (applies reset policy)
GET  /v1/aircraft/{aircraft_id}/state          state metadata (not raw tensors)
GET  /v1/aircraft/{aircraft_id}/reports        past FlightReports
GET  /v1/fleet                                 latest status per aircraft
GET  /v1/health                                service health, model hash
```

### 11.4 FlightReport schema

```json
{
  "flight_id": "...",
  "aircraft_id": "...",
  "model_version": "<hash>",
  "maintenance_score": 0.0,
  "binary_flag": {"value": true, "coverage_target": 0.9, "empirical_coverage": 0.0},
  "issue_class_set": ["..."],
  "validity_status": "VALIDATED | CONTEXT-DRIVEN | INCONCLUSIVE",
  "validity_evidence": {
    "class_audit": {"excess_overlap_z": 0.0,
                    "preconditions": {"r_eff": 0.0, "loudness_ratio": 0.0, "met": true},
                    "matched_pair_delta": 0.0},
    "attribution": {"monitoring": 0.0, "mixed": 0.0, "operational": 0.0,
                    "top_channels": ["..."]}
  },
  "envelope_violations": [{"channel": "...", "value": 0.0, "limit": "...", "source": "POH 172S §2 p.?"}],
  "grounding": {"ata_chapter": "...", "poh_section": "...", "expected_channels": ["..."],
                "attribution_matches_expected": true, "ntsb_precedent_count": 0},
  "phases": [{"phase": "climb", "start_s": 0, "end_s": 0}]
}
```

Rules:
- No field may be emitted without a computed source.
- Any human-readable summary is a fixed template keyed by status and thresholds.

### 11.5 Dashboard

- **Fleet table**: aircraft, latest score, status, last flight.
- **Aircraft view**: score timeline across flights, status per flight, phase-annotated sensor plot for a selected flight, attribution bar by channel group, envelope violations, grounding references.
- **Audit page**: per-class audit results and the induced-failure confusion matrix (static, from the results report).

---

## 12. Non-goals and hard rules

- Do not claim novelty for: Mamba or Mamba-attention for RUL, domain-adversarial RUL, structured or decoupled SSM state, NGAFID classification, streaming SSM inference, linear probing as a technique. All are cited baselines (Section 14).
- No global attention in the streaming path.
- No C-MAPSS as primary data.
- No random-by-flight splits on NGAFID except to measure leakage.
- `X_v` and `θ` are never model inputs.
- No free-text generation in outputs.
- No compliance / audit-logging / workflow product features. Commercial tools occupy that space.
- No paid APIs.
- No exotic mathematics added for presentation. Every equation in this file is load-bearing. New components must be justifiable in one sentence from the data's physics or the audit's needs.
- No thresholds tuned on clean test results. All thresholds are calibrated on the induced-failure suite and frozen.

---

## 13. Repository layout

```
fleetstate/
  configs/
    channels_ngafid.yaml
    model_*.yaml
    train_*.yaml
  data/
    ngafid.py
    ncmapss.py
    phases.py
    splits.py
  models/
    ssm_block.py          # Mamba-1/2 wrappers + phase-Δ, parallel and step paths
    swa.py                # sliding-window attention with ring-buffer step
    fleetstate.py         # context stack, health stack, routing
    heads.py
    streaming.py          # state (de)serialization, step API
  train/
    train_ngafid.py
    train_ncmapss.py
  audit/
    probes.py
    controls.py
    residualize.py
    erasure.py            # GRL variant, LEACE wrapper, CR/CE
    excess_overlap.py
    preconditions.py
    matched_pairs.py
    leakage.py
    attribution.py        # integrated gradients by channel group
    induced_failures.py
    status.py             # validity status assignment
  grounding/
    issue_map.yaml
    envelopes_c172s.yaml
    ntsb.py
    conformal.py
    report.py             # FlightReport assembly
  serve/
    api.py
    state_store.py
    dashboard.py
  tests/
    test_stream_equivalence.py
    test_state_serialization.py
    test_phase_segmenter.py
    test_conformal_coverage.py
    test_probe_controls.py
    test_report_schema.py
  docker/
    Dockerfile.gpu
    Dockerfile.cpu
    compose.yaml
  docs/
    data_card_ngafid.md
    data_card_ncmapss.md
    phase_validation/
    results.md
```

---

## 14. Positioning: cited versus claimed

### Cited prior work (verify every reference before use in written material)

| Topic | Reference |
|---|---|
| Mamba | Gu & Dao, 2023 |
| Mamba-2 / SSD | Dao & Gu, ICML 2024 |
| Hybrid patterns | Jamba / Jamba-1.5 (AI21, 2024; Mamba-1 vs Mamba-2 in hybrids); Samba (Ren et al.; Mamba + SWA) |
| Mamba for engine RUL | MambAtt (Reliability Engineering & System Safety, 2025); BiMamba + causal discovery (Sensors, 2025); CM-Mamba (Advanced Engineering Informatics, 2026); DACL-Mamba (Meas. Sci. Technol., 2026); PC-MambaSDE (arXiv 2606.01894; structured state space on C-MAPSS and N-CMAPSS) |
| Domain-adversarial RUL | da Costa et al., 2020; ADARUL; CADA; GRADA (2026); BD-GPF (2026); TACDA (arXiv 2512.02610) |
| Gradient reversal | Ganin & Lempitsky, 2015 |
| LEACE | Belrose et al., 2023 |
| Probing controls | Hewitt & Liang, 2019 (control tasks / selectivity) |
| Interpretability on RNNs | Paulo, Marshall, Belrose, 2024 (arXiv 2404.05971). Finding: most transformer interpretability methods transfer to Mamba/RWKV; some improve using the compressed state. Cite as support for probing SSM states, **not** as an open question. |
| Concept bottleneck prognostics | N-CMAPSS, Information Fusion, 2025. Supervised concepts; adjacent to this project's probe bench. |
| NGAFID | Yang & Desell (arXiv 2210.07317); Yang et al., NGAFID-MC with convolutional transformers (arXiv 2110.03757; tail-number-held-out validation); LiteInception (arXiv 2604.01725; random split, offline only); long-micro cascading architecture (arXiv 2603.22885; operational vs monitoring partition, minor-component fault structure) |
| N-CMAPSS | Arias Chao et al., 2021 |
| Streaming Mamba | CaMBRAIN (arXiv 2605.28792; persistent streaming state, streaming–parallel equivalence) |
| Effective rank | Roy & Vetterli, 2007 |
| Conformal | Romano et al., 2020 (APS); Angelopoulos et al. (RAPS); Romano et al., 2019 (CQR) |
| Integrated gradients | Sundararajan et al., 2017 |

### Claimed contributions

1. A probe bench that measures whether a prognostics model's recurrent state encodes ground-truth component health beyond elapsed time and flight class (R²_θ̃), versus operational context and time shortcuts. Includes controls, a causal check, and validation against planted shortcut models.
2. A collateral-erasure measurement: how much ground-truth health information confound-removal methods (GRL, LEACE, condition normalization) destroy, as a CR–CE frontier.
3. Transfer of a precondition-gated, abstaining confound audit (calibrated on planted failures) to real fleet data without ground truth, producing per-flag validity status.
4. A streaming service where each aircraft's recurrent state is the deployed artifact, and each flag carries calibration, validity status, attribution, envelope checks, and POH/ATA/NTSB grounding.

### Novelty status

Claims 1–2 were not found in targeted searches (October 2026). Adjacent work exists (concept bottleneck models on N-CMAPSS supervise concepts rather than auditing an RUL-trained state). Re-run a literature check before any written claim of novelty.

---

## 15. Build order with exit criteria

| Milestone | Work | Exit criterion |
|---|---|---|
| M0 Data verification | NGAFID header audit, channel names, label encoding, ID availability; N-CMAPSS θ variability per subset | Both data cards written; split policy fixed |
| M1 Baselines | Vanilla Mamba on NGAFID under group split and random split; one published baseline re-run under group split | Split-leakage gap reported |
| M2 Full model + streaming | Partition, SWA, phase-Δ; recurrent step path; state serialization | Equivalence test passes; ablation rows for E1 and E2 filled |
| M3 Probe bench | N-CMAPSS probes, controls, residualization, causal check; F1–F3 | Bench correctly separates F1/F2 from F3 |
| M4 Collateral erasure | GRL sweep, LEACE, normalization baseline; F4 | CR–CE frontier plotted |
| M5 NGAFID audit | Operational-only ceiling, matched pairs, excess overlap with preconditions, attribution; F5–F8; threshold calibration | Confusion matrix complete; thresholds frozen |
| M6 Grounding | Issue map, envelopes, NTSB counts, conformal | Empirical coverage reported per target |
| M7 Serving | API, state store, dashboard, Docker images; end-to-end run on held-out aircraft | `docker compose up` produces FlightReports for a held-out aircraft from raw logs |

Do not start M5 threshold use on clean data before F5–F8 are complete.

---

## 16. Metrics reference

| Area | Metrics |
|---|---|
| NGAFID binary | AUROC, balanced accuracy, F1 |
| NGAFID issue class | Macro-F1; conformal set size and empirical coverage |
| N-CMAPSS | RMSE, NASA score, conformal interval width and coverage |
| Probe bench | R²_θ, R²_θ̃, R²_c, R²_W, selectivity vs control task, permutation p-values, causal slope and monotonicity |
| Erasure | CR, CE, RMSE after erasure |
| Audit | Split-leakage gap, operational-only ceiling, matched-pair delta, excess overlap (z), R_eff, LR, induced-failure recall and false-alarm rate |
| Streaming | Per-step latency, state bytes, peak memory vs length, equivalence error |

---

## 17. Open risks

1. **No aircraft ID in public NGAFID.** Fall back to event-level grouping. Identity-decodability tests become unavailable.
2. **Noisy NGAFID labels.** Before/after maintenance ≠ fault severity; issues may be present only in some before-flights. Expect modest accuracy. Report against the operational-only ceiling, not against chance.
3. **Time–health collinearity on N-CMAPSS.** θ̃ may have low variance in some subsets. If R²_θ̃ is uninformative, switch subsets or report the decomposition honestly.
4. **Transfer gap.** Precondition thresholds calibrated on planted failures may not transfer to natural confounds. INCONCLUSIVE is an acceptable outcome; forcing a verdict is not.
5. **Kernel friction.** Patching Δ inside fused `mamba-ssm` kernels may be brittle across versions. The pure-PyTorch scan fallback must stay functional.
6. **Expected null outcome.** If the clean model shows high R²_θ̃ and passes all NGAFID tests, "no confound found, with these controls" is a valid result.
7. **Fast-moving literature.** Mamba-for-PHM papers appear monthly. Re-check positioning before publishing the repo README.
