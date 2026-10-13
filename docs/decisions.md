# Decision records

## DEC-01
Phase/task: P0.5
Rule: none. The PLAN lists packages without versions. R10 needs one fixed set before lock-P0.
Inputs: `mamba-ssm` 2.3.2.post1 needs `triton>=3.5.0`, which needs torch 2.9 or newer. `tsai` 0.4.1 needs `torch<2.8`. `tsai` 1.0.x needs `torch>=2.12`. Python 3.11 on an RTX 4060 laptop GPU.
Result: torch 2.10.0+cu128 with the prebuilt `mamba-ssm` 2.3.2.post1 and `causal-conv1d` 1.6.2.post1 wheels for cu12 / torch 2.10. `tsai` 0.2.17, installed with `--only-binary=:all:` (the `sktime` source build fails). `pytz` and `ipython` are added because `tsai` 0.2.17 imports them and does not declare them. A pip constraint file holds torch and triton during installs. `pip check` reports no broken requirements. Only `tsai.models.InceptionTime` is checked (GPU forward and backward under bf16). `from tsai.all import *` does not work. P3.9 does not need it. The InceptionTime defaults are those of `tsai` 0.2.17.
Script: `scripts/p0_setup.sh` writes `requirements.lock` (commit: see `git log -- requirements.lock`).

## DEC-02
Phase/task: P0.1
Rule: none. This is a disk limit on the development machine, not a PLAN rule.
Inputs: The repository partition has about 17 GB free. NGAFID is about 4.3 GB raw, plus caches. The root partition has about 88 GB free.
Result: `data/raw/ngafid`, `data/raw/ncmapss`, `data/cache/ngafid`, and `data/cache/ncmapss` are symbolic links into `/opt/fleetstate-data`. All PLAN paths stay the same. Git does not track the four links (see `.gitignore`). The files `data/raw/*.sha256` stay in the repository.
Script: `scripts/p0_setup.sh`.

## DEC-03
Phase/task: P1.1, P1.2
Rule: P1.1. Download the NGAFID full dataset from Zenodo DOI 10.5281/zenodo.6624956. FB1.1 was not needed.
Inputs: The Zenodo record has two archives. `all_flight.tar.gz` is 4,288,990,644 bytes. Its Zenodo md5 is 8d7501a4ea02eb113172938abdc76cf1. Its sha256 is d3066667d710c94e3c62d53c485bcd2be03243f046107720500b84ff8a5193d3. `2days.tar.gz` is 1,133,631,195 bytes. Its Zenodo md5 is 83d70602c5cda57bba3512035c8abab0. Its sha256 is 68ac10009dcfb90a44ce9b3869eff341b99ea0d0df29dc4e0d913839617c0bb8. Both md5 values match the Zenodo values.
Result: The archives unpack to `data/raw/ngafid/all_flights/` and `data/raw/ngafid/2days/`. `data/raw/ngafid.sha256` lists 407 files: 401 parquet parts and 6 other files. The archives stay in `/opt/fleetstate-data/incoming/`. They are deleted only after a separate decision by the user.
Script: Shell commands (curl with resume, tar). They are not in the repository. The checksum command runs in the repository root: `OUT="$PWD/data/raw/ngafid.sha256"; ( cd data/raw/ngafid && find . -type f -print0 | xargs -0 -P4 -n1 sha256sum | LC_ALL=C sort -k2 > "$OUT" )`.

## DEC-04
Phase/task: P1.7, P1.8
Rule: P1.7. Use the subset code in the official NGAFIDDATASET repository (`hyang0129/NGAFIDDATASET`, last commit 2022-06-09, short hash `fa72386`). P1.8 applies only if that code does not identify the subset.
Inputs: The official loader defines two data sets, `all_flights` and `2days`. Its notebooks show 11,446 flights for `2days` and use 5 folds. `2days/flight_header.csv` has 11,446 flights and 19 classes (`class` 1 to 19). It has 5,602 before-flights and 5,844 after-flights. The `all_flights` header has 28,935 flights and 36 labels. Each `2days` flight is in `all_flights`. The fields `label`, `flight_length`, `date_diff`, and `hierarchy` are equal in both headers. The paper values (PLAN R1.1) are 19 classes and 11,446 flights.
Result: The benchmark subset is the `2days` set. P1.8 is not applied. For information: the P1.8 rule on the `all_flights` header would give 28 classes and 21,931 flights.
Script: `scripts/inspect_ngafid.py`. It writes `docs/inspect_ngafid.json` (commit: see `git log -- scripts/inspect_ngafid.py`).

## DEC-05
Phase/task: P1.9, P1.10, P1.11, P1.12, P1.13
Rule: Table P1-A. Check the rows in order. Row 3 applies.
Inputs: The columns of `2days/flight_header.csv` are: Master Index, before_after, date_diff, flight_length, label, hierarchy, fold, class, target_class, hclass, number_flights_before. Row 1: no aircraft identifier column. Row 2: no maintenance-event identifier column. Row 3: the column `fold` has the values 0 to 4. The flight counts are 2290, 2289, 2289, 2289, and 2289.
Result: group key: predefined. HOLDOUT = predefined fold 0 (2,290 flights). DEV folds 0 to 3 = predefined folds 1 to 4 (2,289 flights each). Row 3 supplies the folds, so the splitters of P1.10 and P1.11 are not used. The RANDOM folds (P1.12) are StratifiedKFold over the 9,156 DEV flights: 4 folds, shuffle, seed 0, labels = `target_class` (0 = after maintenance). The splits are in `data/splits/ngafid_splits.json`.
Notes: (1) "The header" in Table P1-A is the header of the file that P1.7 selected (`2days`). The `all_flights` header has no fold column. (2) PLAN 4.1 and P1.10 name StratifiedGroupKFold for HOLDOUT. Row 3 sets HOLDOUT = fold 0 for this case. Claude reads row 3 as the PLAN's own rule, not as a conflict (PLAN 0.1). (3) The header has no aircraft or event identifier. Claude cannot check that the predefined folds keep one aircraft or one maintenance event in one fold. The leakage gap in P3 measures the effect. (4) The parquet column `cluster` has 36 values and is constant within each flight. The data files do not state its meaning. It is not a channel and is not used (P1.18).
Script: `scripts/make_splits_ngafid.py` (commit: see `git log -- scripts/make_splits_ngafid.py`).

## DEC-06
Phase/task: P1.3, P1.4
Rule: P1.3. Download N-CMAPSS from the NASA Prognostics Center of Excellence data repository.
Inputs: The repository item is "17. Turbofan Engine Degradation Simulation Data Set 2". The URL is `https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip`. The file is 15,760,443,389 bytes. Its sha256 is d1271732485dc1ed354e8c7d950edc196aa78ec48d78f38f2d9681dc82fb61c2. Claude did not compare it with a published value. The zip test passes. The zip holds one file, `data_set.zip` (15,814,385,805 bytes). That file holds 10 HDF5 files (DS01-005, DS02-006, DS03-012, DS04, DS05, DS06, DS07, DS08a-009, DS08c-008, DS08d-010), the example loading notebook, and the dataset PDF. Unpacked, they are 29,173,086,046 bytes.
Result: `data/raw/ncmapss.sha256` lists the 12 files of `data_set.zip`. The paths are relative to `data/raw/ncmapss/`. The script reads each file from the zip as a stream and checks its CRC-32 on the way. The files unpack to `data/raw/ncmapss/data_set/`, one subset at a time, because 29.2 GB do not fit on the root partition beside the archives. The archive and `incoming/ncmapss_unpack/` stay in `/opt/fleetstate-data/incoming/`. They are deleted only after a separate decision by the user. DS02, the notebook, and the PDF were unpacked first.
Notes: (1) The release has DS08a, DS08c, and DS08d. It has no DS08b. SUBSET_ORDER names "DS08" only. This matters only if Table P1-B reaches that entry. (2) DEC-06 records 25 GB free on the root partition after the unpack. DEC-02 recorded about 88 GB at P0.
Script: `scripts/ncmapss_checksums.py` (commit: 5be2451).

## DEC-07
Phase/task: P1.6
Rule: none. P1.6 asks for the variable names, unit IDs, and theta variance of each subset. HDF5 cannot open data_set/N-CMAPSS_DS08d-010.h5.
Inputs: `data_set/N-CMAPSS_DS08d-010.h5` has 2885034848 bytes. This is also its size in `data_set.zip`. Its SHA-256 equals the value in `data/raw/ncmapss.sha256`, which Python took from the zip while it checked the CRC-32. The HDF5 superblock stores an end-of-file address of 2885034880. This is 32 bytes more than the file has. HDF5 reports "truncated file" and does not open it. With 32 zero bytes added in memory, h5py still fails when the script reads the layout (failed: RuntimeError: Object visitation failed (free block size is zero?)). So zero padding does not make the file readable here. The missing bytes may not be zeros. Which datasets they belong to is not known. The last 32 bytes of the file are `0000000000000000000000000000000000000000000000000000000000000000`.
Result: `docs/inspect_ncmapss.json` has an error entry for this subset. It has no variable names, unit IDs, or theta variance. Claude does not pad or repair the file on disk. The subset is not used unless Table P1-B reaches the DS08 entry of SUBSET_ORDER. Then Claude asks the user.
Notes: Two online searches found no report of this problem. That does not show that it is unknown. The cause is not known.
Script: `scripts/inspect_ncmapss.py` (commit: 3a40693).

## DEC-08
Phase/task: P1.15
Rule: Table P1-B
Inputs: THETA_VAR_MIN 1e-08. THETA_VAR_RATIO_MIN 0.05. SUBSET_ORDER DS02, DS03, DS01, DS04, DS05, DS06, DS07, DS08. DS02 has 3 varying components and 446 dev cycles. Ratios: HPT_eff_mod 0.07591, LPT_eff_mod 0.7905, LPT_flow_mod 0.7989. At least one ratio is >= the limit.
Result: Primary N-CMAPSS subset: DS02 (Table P1-B step 3). Varying θ components of DS02: HPT_eff_mod, LPT_eff_mod, LPT_flow_mod.
Notes: The subsets after DS02 in SUBSET_ORDER were not read: DS03, DS01, DS04, DS05, DS06, DS07, DS08. The ratio is an in-sample value: the residualizer is fitted on the same dev cycles. The W summaries are the mean or maximum of the rows of a cycle. The dev units have Fc values [3]. The EVAL units have Fc values [1, 2, 3]. 143 of 202 EVAL cycles have an Fc that is not in the dev units. `audit/residualize.py` stops with an error for such a cycle. This is not decided here.
Script: `scripts/table_p1b.py` and `docs/table_p1b.json` (commit: cdd7ba1).

## DEC-09
Phase/task: P1 (disk)
Rule: none. DEC-06 said that the download zip is deleted only after a separate decision by the user. The root partition was at 85 %. The user typed DELETE at the prompt of a block on 2026-10-10.
Inputs: `ncmapss_turbofan2.zip` had 15760443389 bytes. It held `data_set.zip` as its only file. The zip listed the same size and the same CRC-32 for that file as the unpacked `data_set.zip` has. `data/raw/ncmapss.sha256` was made from the unpacked `data_set.zip`. Root partition before: 127G used of 158G (85%). After: 113G used of 158G (76%).
Result: `ncmapss_turbofan2.zip` is deleted. `ncmapss_turbofan2.zip.sha256` (the checksum of the deleted file), `ncmapss_unpack/data_set.zip`, and `data/raw/` stay. To get the download zip again, download it from the URL in DEC-06 (15.76 GB).
Notes: The unpacked `data_set.zip` is still needed to unpack other subsets and for the N-CMAPSS part of G1.1.
Script: none (a block that Claude gave to the user).

## DEC-10
Phase/task: P1.16
Rule: P1.16 (VAL units: 2 dev units, seed 0; 1 unit if fewer than 6 dev units)
Inputs: Primary subset DS02 (DEC for P1.15). Dev units [2, 5, 10, 16, 18, 20]. The subset has 6 dev units, so the rule gives 2 VAL units. Method: sort the dev units. Draw one number for each unit with numpy.random.default_rng(0).random(6). VAL = the 2 smallest. numpy 2.4.6.
Result: VAL units [10, 16]. TRAIN units [2, 5, 18, 20]. EVAL units [11, 14, 15] (the official test units). Written to `data/splits/ncmapss_splits.json` (P1.17).
Notes: The Fc values are TRAIN [3], VAL [3], EVAL [1, 2, 3]. The VAL choice does not use the EVAL units.
Script: `scripts/make_splits_ncmapss.py` (commit: 59b3697).

## DEC-11
Phase/task: P2.1, P2.2, P2.6 (R14)
Rule: P2.6 "Cache each raw flight to data/cache/ngafid/<master_index>.npz. Write a manifest with checksums." R14: the HOLDOUT stays sealed until P11.1. P2.2 "Fill NaN values with a causal forward fill. Then normalize. Then set the remaining NaN values to 0."
Inputs: PLAN P2 and R14 do not say whether HOLDOUT flights go into the cache. They do not say what a non-finite value (inf) is. They do not say whether the loader may fall back to the parquet files.
Result: (1) The cache holds every benchmark flight, HOLDOUT included, so that P11.1 reads the same kind of file. For a HOLDOUT flight the build records rows, bytes, checksum, and the structure of `timestep` only. It computes no sensor statistic for it. `NgafidDataset` refuses a HOLDOUT flight unless `holdout_ok=True`. (2) A value that is not finite (NaN, null, or inf) is missing: the mask marks it, the forward fill replaces it, and the statistics skip it. (3) `load_flight` reads the cache only. It does not fall back to parquet. A missing cache file is an error that names the build script.
Notes: These are readings of the PLAN by Claude. If R14 should also forbid copying HOLDOUT bytes into the cache, the user says so before the cache is built. [p2-decisions-v1]
Script: `data/ngafid.py`, `data/datasets.py`, `scripts/build_ngafid_cache.py`.

## DEC-12
Phase/task: P2.3, P2.4, P2.5
Rule: P2.3 "calculates the per-channel mean and standard deviation from the TRAIN part of each fold." P2.4 `data/stats/ngafid_fold<k>.json`. P2.5 `data/stats/ngafid_alldev.json`.
Inputs: Table P3-A trains A0 and InceptionTime on RANDOM folds 0 to 3. P2.4 names the files of the DEV folds only. P5 trains on N-CMAPSS and needs a normalization for it. P2.3 does not say how the standard deviation is computed.
Result: (1) RANDOM folds get their own files, `data/stats/ngafid_randfold<k>.json`, made in the same way as the DEV-fold files. (2) The N-CMAPSS TRAIN units get `data/stats/ncmapss_train.json` (mean and std of W and X_s over the steps of the TRAIN units). (3) Method: one (n, mean, M2) triple per flight and channel in float64, merged in flight-id order (Chan et al.). The standard deviation is sqrt(M2 / n) (ddof 0). A channel with no value gets mean 0 and std 1. The std is floored at 1e-6 when a batch is made. The all-DEV file is checked by a second method (two passes over the arrays).
Notes: Each file lists the flights and the groups it used (`train_flight_ids`, `train_groups`). `data/raw/ngafid/2days/stats.csv` ships with the dataset. It is printed next to the new numbers and is not used. [p2-decisions-v1]
Script: `data/stats.py`, `scripts/make_stats_ngafid.py`, `scripts/build_ncmapss_cache.py`.

## DEC-13
Phase/task: P2.7, P2.8, P2.9 (R15)
Rule: P2.7 "Downsample by block mean with NCMAPSS_DOWNSAMPLE." P2.8 one segment for each (unit, cycle), store W, X_s, Y, and A. P2.9 θ and X_v go to a separate analysis file that the model loader does not read.
Inputs: NCMAPSS_DOWNSAMPLE = 10. A segment can have a number of rows that is not a multiple of 10. The PLAN does not say what happens to the rest.
Result: (1) A block holds 10 rows. The last block of a segment holds the remaining rows and is their mean. A segment of T rows gives ceil(T / 10) steps. No row is dropped. (2) The model file holds W, X_s, Y (RUL), and A = (unit, cycle, Fc, hs). The analysis file holds θ and X_v on the same blocks, and the mean of θ over the raw rows of each cycle. `data/ncmapss.py` never imports or opens the analysis file. `data/ncmapss_analysis.py` reads it, for the probe bench (P6) only. (3) The build stops when Y, Fc, or hs changes inside a cycle, when the rows of one cycle are not together, when a value is not finite, or when a model variable name is also a θ or X_v name. (4) `NcmapssDataset` refuses the EVAL split unless `eval_ok=True` (R15). The inputs of a batch are W and X_s only.
Notes: The manifest lists the cycle range, the Fc and hs values, and the range of the RUL label of every unit, EVAL units included. These are descriptions of the file. No statistic and no choice uses them (R15). [p2-decisions-v1]
Script: `data/ncmapss.py`, `data/ncmapss_analysis.py`, `scripts/build_ncmapss_cache.py`.

## DEC-14
Phase/task: P2.10 (Table P2-A)
Rule: P2.10 "causal state machine (Table P2-A). It uses AltMSL, IAS, and VSpd only. It reads thresholds from configs/phases.yaml."
Inputs: Table P2-A and its three rules leave several cases open. The units of AltMSL, IAS, and VSpd are assumed (ft, kt, ft/min), not checked against a source (`configs/channels_ngafid.yaml`).
Result: The choices are written in the docstring of `data/phases.py`. (1) A missing value carries the last non-missing value forward. Before the first value, every condition that needs it is false. (2) A phase is active from the second in which it is confirmed. There is no look-back. (3) At most one change per second. If two phases are confirmed in the same second, the first in Table P2-A order wins. (4) A counter keeps counting while its phase is not permitted. (5) After a touch-and-go the roll is labelled APPROACH_LANDING until CLIMB is confirmed, because TAKEOFF can follow TAXI only. (6) The field elevation is the median of the non-missing AltMSL values of the first FIELD_WINDOW_S seconds. While t < FIELD_WINDOW_S the window holds the seconds 0 to t. The whole-flight function and the step-by-step machine give the same answer (G2.6).
Notes: The 20 review plots (P2.12) show the thresholds as lines. A wrong unit shows as bands that do not fit the traces. [p2-decisions-v1]
Script: `data/phases.py`, `configs/phases.yaml`.

## DEC-15
Phase/task: P2.11
Rule: P2.11 "Pad flights on the right in each batch. A length mask marks the valid steps. Each batch contains phase IDs." P3.5 lists the inputs that each model gets.
Inputs: The PLAN does not give the names of the batch fields, the padding values, or the label fields.
Result: A batch holds `x`, `miss`, `phase`, `length`, `length_mask`, `y_binary` (before_after), `y_class` (target_class), `master_index`, and `fold`. Padded steps are 0 in `x`, False in `miss`, and phase id 0 in `phase`. Only `length_mask` tells a padded step from a real one, because id 0 (TAXI) is a real phase. `channel_groups` and `split_channels` give the operational, monitoring, and mixed channels of P3.5 with their masks. `fold_datasets` stops if the statistics file of a fold does not list exactly the TRAIN flights of that fold. There is no length bucketing.
Notes: Phases are computed when a flight is loaded, from the raw AltMSL, IAS, and VSpd of the flight. [p2-decisions-v1]
Script: `data/datasets.py`.

## DEC-16
Phase/task: P2 housekeeping, disk space
Rule: DEC-06 says the unpacked N-CMAPSS files in `incoming/ncmapss_unpack/` are deleted only after a separate decision by the user. The user's own rule: nothing is deleted without an explicit command and a typed confirmation.
Inputs: Date: 2026-10-13 (the last change of `~/fleetstate_disk_cleanup.log`). Free space before: 32.8 GB. DS02 was unpacked to `data/raw/ncmapss/` (2.3 GB), and its sha256 matched `data/raw/ncmapss.sha256` before the deletion. The user typed the confirmation for each of four items: `incoming/ncmapss_unpack/` (15.8 GB), the apt cache (about 539 MB), the systemd journal (about 680 MB listed; 358.5 MB freed), and the npm cache (about 378 MB).
Result: Those four were deleted. Free space after: 49.6 GB. Kept: both NGAFID archives, the N-CMAPSS zip parts and their state files, the checksum files, the pip cache, and the conda cache.
Notes: Only DS02 was ever unpacked from the N-CMAPSS zip, so the deleted folder held nothing that cannot be made again from the zip. The URL and the sha256 of the zip are in DEC-06.
Script: `fleetstate_disk_tools/disk_cleanup.py` (outside the repository; commit: not recorded). Log: `~/fleetstate_disk_cleanup.log`.


## DEC-17
Phase/task: P2.14, who does the review
Rule: PLAN lists P2.14 (the review of 20 phase plots) as a User task. G2.5 needs 18 of 20 PASS (PHASE_REVIEW_PASS_MIN). FB2.1 allows 2 rounds (PHASE_REVIEW_ROUNDS_MAX).
Inputs: The user, 2026-10-13: "no. i would prefer this whole process to be done by you only. ill do final review on only the ALTMSL." This came after the user chose "Keep rules, review now": no change to PLAN.md, Table P2-A, or D6, and no rule change in P2.
Result: Claude writes PASS or FAIL for each of the 20 plots in each round, runs the count (`make_phase_plots.py --count --write`), applies FB2.1 if G2.5 fails, and locks P2. At the end the user looks at the AltMSL trace of the flights with the phase bands and gives a last yes or no. The review.md of each round names Claude as the reviewer.
Notes: (1) Claude wrote the phase code. A review by someone else would be a stronger check, so G2.5 counted by Claude is weaker than G2.5 counted by the user. (2) The AltMSL trace cannot check the labels that depend on IAS (TAXI and TAKEOFF use IAS and h; Table P2-A). (3) Only values in `configs/phases.yaml` can change in FB2.1. The rules and the other values do not.
Script: none.

## DEC-18
Phase/task: P2.14, round 1 review
Rule: G2.5 (18 PASS or more of 20, PHASE_REVIEW_PASS_MIN). The review was done by Claude, as the user asked (DEC-17).
Inputs: The 20 plots in `docs/phase_validation/round1/` (settings: PLAN 4.4 values, configs/phases.yaml round 1, sha256 121c2d04610f). Claude marked a plot PASS if it has none of three defects. E: the aircraft stands still at the end of the record and the last band is not TAXI. M: a CLIMB, DESCENT or APPROACH_LANDING band holds 120 s or more of level flight in one piece (the AltMSL range within 60 s on each side is 200 ft or less). F: 8 or more bands under 60 s (not TAXI, not TAKEOFF) that start within 5 minutes. The limits (120 s, 200 ft, 8 bands, 5 minutes) were chosen while looking at the 20 plots. This is an after-the-fact choice. The same criteria and limits are used in round 2.
Result: 8 PASS (01, 04, 05, 08, 11, 14, 17, 19) and 12 FAIL. G2.5 fails in round 1. E: 02, 09, 10. M: 02, 03, 06, 09, 10, 12, 16, 20. F: 07, 10, 13, 15, 18. Close calls: 06 (FAIL, about 121 s of level flight), 08 (PASS, 113 s), 14 (PASS, 109 s), 15 (FAIL), 19 (PASS). The result does not depend on them: 02, 09 and 10 fail on E, which was read from the data, so at most 17 of 20 can PASS.
Notes: (1) The band times and the lengths of level flight were measured on the plot images (good to a few seconds). (2) Claude wrote the phase code and is not an independent reviewer; the user checks the AltMSL traces with the phase bands at the end of P2 (DEC-17). (3) FB2.1 follows. Rule P (`scripts/phase_whatif.py`, result in `docs/phase_validation/fb2_1_whatif.json`) proposed no change. The diagnosis scripts (`phase_diag.json`, `phase_diag2.json`) gave Claude's reading that the late-TAXI measure of Rule P added up several short ground bands of pattern flights, that VSPD_LEVEL_FPM is not a lever for the flicker, and that CONFIRM_S 15 reduces flicker but raises the end errors. A second rule (Rule P2, `scripts/phase_rule2.py`) is committed before it runs. (4) Problems that values cannot fix are in `docs/BACKLOG.md`.
Script: none (the count is `python scripts/make_phase_plots.py --round 1 --count --write`).

## DEC-19
Phase/task: P2.14, fallback FB2.1
Rule: FB2.1. Trigger: G2.5 failed in round 1 (8 PASS of 20; 18 needed). Rule P2 in `scripts/phase_rule2.py` selects the values. Rule P (`scripts/phase_whatif.py`, result in `docs/phase_validation/fb2_1_whatif.json`) ran first and proposed no change. Rule P2 is a new rule, written before it ran on the data. Why a new rule: the diagnosis showed that the late-TAXI measure of Rule P added up TAXI seconds over all bands of a flight (pattern flights with short stops counted as late takeoffs), and that H_CRUISE_MIN_FT, which PLAN 4.4 allows to change, was not in its grid. Rule P and its result stay recorded as they are.
Inputs: 600 fresh DEV flights (not in the 600 flights of Rule P, seed 2). The 20 review flights are shown but not used for the choice. HOLDOUT flights were not opened. Candidates: CONFIRM_S [10, 15, 20, 25], H_TAXI_MAX_FT [100, 300, 700], H_CRUISE_MIN_FT [500, 700, 1000]. A flight is bad if it has an end error (E), 120 s of level flight inside a CLIMB, DESCENT or APPROACH_LANDING band (M), flicker (F), a late TAXI band (L) or a false TAXI in the air (T). The limits of E, M and F were chosen while looking at the 20 plots of round 1 (a disclosed choice). The table is in `docs/phase_validation/fb2_1_rule2.json` (rule2 sha256 beeb53057381).
Result: CONFIRM_S 10 -> 15. H_TAXI_MAX_FT 100 -> 100. H_CRUISE_MIN_FT 1000 -> 700. The other 4 values do not change. `configs/phases.yaml` is now round 2 and its source is DEC-19. Reasons: CONFIRM_S 10 -> 15, H_CRUISE_MIN_FT 1000 -> 700: bad flights 268 of 600 (44.7%) -> 125 of 600 (20.8%); the best candidate has 20.8%. Among the candidates within 1 point of the best, this one changes the fewest values.
Notes: The rules do not change (Table P2-A, D6). The round 1 review and its notes are in `docs/phase_validation/round1/review.md`. Problems that values do not fix stay as they are and are in `docs/BACKLOG.md`. No value changed before the round 1 count.
Script: `scripts/phase_rule2.py` (commit: a7ea0e3).

## DEC-20
Phase/task: P2.14, round 2 review, end of FB2.1
Rule: G2.5 (18 PASS or more of 20, PHASE_REVIEW_PASS_MIN). FB2.1: change the values, do one more round; after PHASE_REVIEW_ROUNDS_MAX (2) rounds lock the current values, record the PASS count and mark G2.5 "FB2.1". The review was done by Claude, as the user asked (DEC-17).
Inputs: The 20 plots in `docs/phase_validation/round2/`, the same 20 flights as round 1 (settings: configs/phases.yaml round 2, source DEC-19, sha256 f3e9f0f90ffb; CONFIRM_S 15, H_CRUISE_MIN_FT 700, the other 5 values as PLAN 4.4). The same three defects and limits as round 1 (DEC-18), not changed: E (the aircraft stands still at the end and the last band is not TAXI), M (120 s of level flight in one piece inside a CLIMB, DESCENT or APPROACH_LANDING band; level = AltMSL range within 60 s on each side of 200 ft or less), F (8 or more bands under 60 s, not TAXI, not TAKEOFF, that start within 5 minutes). The limits were chosen while looking at the round 1 plots (disclosed in DEC-18).
Result: 13 PASS (01, 04, 05, 06, 07, 08, 11, 12, 15, 16, 17, 18, 19) and 7 FAIL (02, 03, 09, 10, 13, 14, 20). G2.5 fails in round 2 (18 needed). E: 02, 03, 09, 10, 14. M: 02, 09, 13, 20. F: none. Round 1 had 8 PASS, round 2 has 13. FAIL to PASS: 06, 07, 12, 15, 16, 18. PASS to FAIL: 14. This was the last round. The current values (configs/phases.yaml, round 2, DEC-19) are locked at lock P2. G2.5 is recorded "FB2.1" with 13 PASS of 20 in round 2 (8 PASS in round 1).
Notes: (1) The band times and the lengths of level flight were measured on the plot images (good to a few seconds). The Rule P2 report printed data-based defect letters for the same 20 flights; they name the same 7 flights with the same letters. (2) Close calls: 08 (PASS, about 113 s) and 15 (PASS, a CLIMB band of 114 s that is all level). The result does not depend on them: 02, 03, 09, 10 and 14 fail on E, so at most 15 PASS. (3) The cost of the DEC-19 choice: M and F defects fell (six plots changed from FAIL to PASS), and the end errors rose. Plots 03, 10 and 14 now end in CRUISE with the aircraft standing still, because a gentle last descent never confirms APPROACH_LANDING and TAXI cannot follow CRUISE; 14 was a PASS in round 1. This matches the rise of E from 20 to 62 of 600 flights in the Rule P2 table. The rule and the values were not changed after seeing round 2 (R8). (4) Claude wrote the phase code and is not an independent reviewer. The user checks the AltMSL traces with the phase bands at the end of P2 (DEC-17); the sheets for that check are made by `scripts/phase_sheet.py`. (5) Problems that values cannot fix are in `docs/BACKLOG.md`.
Script: none (the count is `python scripts/make_phase_plots.py --round 2 --count --write`).

## DEC-21
Phase/task: P2.14, logic revision 2 of the phase machine and Rule P3, written before it runs
Rule: G2.5 needs 18 PASS of 20 (PHASE_REVIEW_PASS_MIN). Both rounds of FB2.1 failed it (8 and 13 PASS) and PHASE_REVIEW_ROUNDS_MAX (2) is used up (DEC-20). PLAN 5.3: Table P2-A is locked with lock-P0; an unlock needs the user's approval and is not for tuning values. R8: a rule is not changed after a result that uses it. R14: no HOLDOUT flight is opened.
Inputs: After the round 2 review the user looked at the AltMSL sheets (docs/phase_validation/round2/altmsl_sheet_1.png and _2.png) and wrote on 2026-10-13 (about 22:03 IST): "no. we fix all well and then we continue. check in detail and fix it. also- wont this be restrcited/overfitted to just these 20 cases?- is this OOD real data capable?" Claude looked at the sheets: 9 of the 20 flights have a band that does not fit the altitude line. Three kinds of defect. (1) The aircraft stands on the ground after landing and the band is CRUISE, DESCENT or APPROACH_LANDING (02, 03, 09, 10, 14): Table P2-A allows TAXI only after TAKEOFF or APPROACH_LANDING, and it measures height from the field of the first 60 s, so a landing at another field is not "on the ground". (2) A gentle glide under 300 ft/min in each second is labelled CRUISE (06, 18). (3) Level flight inside a CLIMB or DESCENT band (08, 13, 15, 20). Claude proposed: unlock Table P2-A for kinds (1) and (2), with rules that come from physics and not from values chosen for these flights; measure them on 600 DEV flights that neither Rule P nor Rule P2 used (the 20 are shown, not used), with the bar written down first; draw a fresh 20 flights for the next check. Kind (3) goes to docs/BACKLOG.md. The user answered "go for it" (2026-10-13, about 22:10 IST). That is the user's approval of the unlock of Table P2-A, to be used only if the bar below is met.
Decision: (a) data/phases.py gets logic revision 2 (the header of the file explains it; LOGIC_REV 2 in configs/phases.yaml). Without that key the machine is revision 1, as before. This commit changes neither configs/phases.yaml nor PLAN.md. (b) scripts/phase_rule3.py holds Rule P3, in its header: the candidates (the values now; revision 2 with GROUND_CONFIRM_S 30 and VSPD_LEVEL_FPM {150, 200, 300} x TREND_S {1, 30, 60}), the seven defect flags (E, M, F, L, T of Rule P2, and R, A new), the choice among the nine cells, and the bar B1 to B5 (E at most 1.0%; T or A at most 1.0%; the share of bad flights at least 5 points below now; M and F at most 2 points above now; L at most 0.5 point above now). It is committed with this record, before it runs. (c) It runs on 600 fresh DEV flights (numpy default_rng(3)); the 20 review flights are measured too, for the report only. If the bar holds (ACCEPT), a later step writes configs/phases.yaml (LOGIC_REV 2 with the chosen cell), changes Table P2-A in PLAN.md by the unlock of PLAN 5.3 (locks/UNLOCK-01.md, with the user's words above), and draws a fresh 20 plots and AltMSL sheets for the user's check. If not (REJECT), nothing changes and the result is shown to the user.
Result: not run yet.
Notes: (1) The honest limit of the method. The three kinds of defect, and the flags R and A, were designed while looking at the 20 round 2 flights. The limits of E, M, F were chosen while looking at the round 1 plots (DEC-18). R (a CRUISE band whose altitude changes by 400 ft or more within 180 s) was designed while looking at flights 06 and 18. These choices are disclosed, they are not fitted to the 600 fresh flights, and the bar is fixed before those are measured. (2) The machine has no fitted weights, so there is no train/test gap. The risk is that the rules suit only the way the 20 flights look; the 600 fresh DEV flights are the test of that, and the next eyeball check uses a fresh 20. HOLDOUT stays sealed. (3) Choosing 2 values from a grid of 9 cells is a small tuning step. It is done by a rule written in advance: the cell nearest to "ground rule only" unless another cell is clearly better. (4) Known limits that stay (BACKLOG): height is measured from the field of the first 60 s, so a landing at a field H_CRUISE_MIN_FT or more above it gets no APPROACH_LANDING (revision 2 still reaches TAXI by IAS and vertical speed); a second take-off from a higher field shows a short false CRUISE; level flight inside a CLIMB or DESCENT band is not treated. The run reports where the flights stop relative to the first field. (5) Averaging VSpd delays the end of a CLIMB or DESCENT. At level 300 and 60 s the delay is about 400 ft, which flag R counts as a defect. (6) Claude wrote the code and the rule and is not an independent reviewer; the user checks the AltMSL traces at the end of P2 (DEC-17).
Script: `python scripts/phase_rule3.py` (resumes if stopped; changes no setting and no PLAN file; opens no HOLDOUT flight).
