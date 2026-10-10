# STATUS
Current phase: P1
Phase start date: 2026-10-07
Time box (days): 4    Days used: 4

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P1.1 | DONE | 152efad | NGAFID archives from Zenodo. md5 values match. DEC-03. |
| P1.2 | DONE | 51cfcd9 | `data/raw/ngafid.sha256`, 407 files. |
| P1.3 | DONE | 5be2451 | N-CMAPSS zip from the NASA PCoE repository, 15,760,443,389 bytes. DEC-06. |
| P1.4 | DONE | 5be2451 | `data/raw/ncmapss.sha256`, 12 files, read from the zip as a stream (`scripts/ncmapss_checksums.py`). G1.1 re-runs it with `verify`. |
| P1.5 | DONE | 51cfcd9 | `scripts/inspect_ngafid.py` and `docs/inspect_ngafid.json`. |
| P1.6 | DONE | 3a40693 | `scripts/inspect_ncmapss.py` and `docs/inspect_ncmapss.json`: 10 HDF5 files, unit IDs, Fc, cycles, theta variance over dev cycles. Reads no test theta, W, X, or Y (R15). DS08d cannot be opened by HDF5 (truncated). See DEC-07. |
| P1.7 | DONE | 152efad | DEC-04. Subset = `2days`. |
| P1.8 | DONE | 152efad | Not applied. P1.7 identified the subset. DEC-04. |
| P1.9 | DONE | 152efad | DEC-05. Table P1-A row 3. Group key: predefined. |
| P1.10 | DONE | 152efad | HOLDOUT = predefined fold 0. Row 3 replaces the splitter. |
| P1.11 | DONE | 152efad | DEV folds 0 to 3 = predefined folds 1 to 4. |
| P1.12 | DONE | 152efad | RANDOM folds. StratifiedKFold, 4 folds, seed 0. |
| P1.13 | DONE | 152efad | `data/splits/ngafid_splits.json`. |
| P1.14 | DONE | eb33e40 | `audit/residualize.py`. OLS on spline of c, Fc, W. Fit needs the dev-unit set. |
| P1.15 | DONE | cdd7ba1 | Primary N-CMAPSS subset: DS02 (Table P1-B step 3). `scripts/table_p1b.py`, `docs/table_p1b.json`. DEC-08. |
| P1.16 | DONE | 59b3697 | VAL units [10, 16] of DS02 (seed 0, 2 of 6 dev units). DEC-10. |
| P1.17 | DONE | 59b3697 | `data/splits/ncmapss_splits.json`: TRAIN [2, 5, 18, 20], VAL [10, 16], EVAL [11, 14, 15]. |
| P1.18 | DONE | b188b71 | `configs/channels_ngafid.yaml`. 23 channels, 3 groups. Units cited from the G1000 log format (GPSBabel), NGAFID states none. Updated in bc8421a. |
| P1.19 | DONE | f398756 | `docs/data_card_ngafid.md` (0674a52) and `docs/data_card_ncmapss.md` (f398756). `scripts/make_data_card_ncmapss.py`. |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G1.1 | GATE | PASS (`scripts/ncmapss_checksums.py verify`: 12 entries of `data_set.zip` and 3 unpacked files agree with `data/raw/ncmapss.sha256`. `sha256sum -c`: 407 NGAFID files agree with `data/raw/ngafid.sha256`) | 0 | |
| G1.2 | GATE | PASS (`tests/test_p1_card.py`, real files) | 0 | |
| G1.3 | GATE | PASS (`tests/test_p1_splits.py`, real files) | 0 | |
| G1.4 | GATE | PASS (`tests/test_p1_channels.py`, real parquet columns) | 0 | |
| G1.5 | GATE | PASS (`tests/test_p1_card_ncmapss.py`, real files) | 0 | |
| G1.6 | GATE | PASS (`tests/test_residualize.py`, synthetic) | 0 | |
| R1.1 | RECORD | 19 classes, 11446 flights (`docs/results/R1.md`) | | |
| R1.2 | RECORD | written (`docs/results/R1.md`) | | |

## Fallbacks applied
- none

## Blockers
- none

## Backlog lines added this session
- 1
