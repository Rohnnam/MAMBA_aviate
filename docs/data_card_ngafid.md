# Data card: NGAFID Aviation Maintenance Dataset

Written by `scripts/make_data_card_ngafid.py` (PLAN P1.19). Do not edit by hand.
Every measured number comes from the three files below. Figures marked CONTEXT 4.1 are the expectations stated there.
The sections follow the CONTEXT 4.1 day-one checklist.

| Input | SHA-256 (first 16) |
|---|---|
| `docs/inspect_ngafid.json` | 178df01db351e99c |
| `data/splits/ngafid_splits.json` | eea15bf10ff35a4a |
| `configs/channels_ngafid.yaml` | 7b49fcc2a5c4e51a |

## 0. Summary

| Item | Value |
|---|---|
| Source | NGAFID, Zenodo DOI 10.5281/zenodo.6624956, files all_flight.tar.gz and 2days.tar.gz |
| Flights in the all_flights header | 28935 |
| Flights in the parquet files | 28935 (112239320 rows, 401 parts, 5961110387 bytes) |
| Distinct issue labels in the all_flights header | 36 |
| Header ids found in the parquet files | 28935 of 28935 (header only: 0, parquet only: 0) |
| Parquet rows equal to header flight_length | 28935 of 28935 flights |
| Benchmark subset (2days): flights in the header | 11446 |
| Benchmark subset: flights in the splits file | 11446 |
| Benchmark subset: issue classes (class 0 not counted) | 19 |
| Group key | predefined (Table P1-A row 3) |
| HOLDOUT flights | 2290 |
| DEV flights | 9156 |
| DEV fold VAL sizes (fold: flights) | 0: 2289, 1: 2289, 2: 2289, 3: 2289 |
| RANDOM fold VAL sizes (fold: flights) | 0: 2289, 1: 2289, 2: 2289, 3: 2289 |

## 1. Item 1: flight_header.csv columns

### all_flights header

Rows: 28935. Id column: `Master Index`. Duplicate ids: 0.

| Column | dtype | Unique | Null | Min | Max |
|---|---|---|---|---|---|
| `Master Index` | int64 | 28935 | 0 | 1 | 32820 |
| `before_after` | str | 3 | 0 | n/a | n/a |
| `date_diff` | int64 | 84 | 0 | -108 | 70 |
| `flight_length` | float64 | 5519 | 0 | 12 | 30059 |
| `label` | str | 36 | 0 | n/a | n/a |
| `hierarchy` | str | 4 | 18354 | n/a | n/a |
| `number_flights_before` | int64 | 6 | 0 | -1 | 4 |

### 2days header (the benchmark subset)

Rows: 11446. Id column: `Master Index`. Duplicate ids: 0.

| Column | dtype | Unique | Null | Min | Max |
|---|---|---|---|---|---|
| `Master Index` | int64 | 11446 | 0 | 1 | 32820 |
| `before_after` | int64 | 2 | 0 | 0 | 1 |
| `date_diff` | int64 | 4 | 0 | -2 | 2 |
| `flight_length` | float64 | 4140 | 0 | 605 | 20679 |
| `label` | str | 19 | 0 | n/a | n/a |
| `hierarchy` | str | 4 | 7336 | n/a | n/a |
| `fold` | int64 | 5 | 0 | 0 | 4 |
| `class` | int64 | 19 | 0 | 1 | 19 |
| `target_class` | int64 | 20 | 0 | 0 | 19 |
| `hclass` | int64 | 5 | 0 | 0 | 4 |
| `number_flights_before` | int64 | 6 | 0 | -1 | 4 |

### Named columns

Column names are matched on the token lists of `scripts/make_splits_ngafid.py` (Table P1-A).

| Look for | all_flights header | 2days header |
|---|---|---|
| Anonymized aircraft ID column | none | none |
| Maintenance-event ID column | none | none |
| Predefined split or fold column | none | present: `fold`. values 0: 2290, 1: 2289, 2: 2289, 3: 2289, 4: 2289 |
| `date_diff` | present. min -108, max 70, null 0 | present. min -2, max 2, null 0. values -2: 2151, -1: 3451, 1: 4282, 2: 1562 |
| `flight_length` | present. min 12, max 30059, null 0 | present. min 605, max 20679, null 0 |
| `number_flights_before` | present. min -1, max 4, null 0 | present. min -1, max 4, null 0. values -1: 5845, 0: 1386, 1: 1221, 2: 1126, 3: 1009, 4: 859 |

Table P1-A applied to the 2days header: row 3.

## 2. Item 2: label encoding (before / after / same-day)

### before_after

| Header | dtype | Values (flights) |
|---|---|---|
| all_flights | str | after: 10291, before: 12140, same: 6504 |
| 2days | int64 | 0: 5844, 1: 5602 |

Each 2days value, matched on `Master Index` to the all_flights label of the same flight:

| 2days value | all_flights label (flights) |
|---|---|
| `0` | after: 5844 |
| `1` | before: 5602 |

All_flights labels that no 2days flight carries: `same`.

### Issue label by before_after, all_flights header

| label | after | before | same | Total |
|---|---|---|---|---|
| aircraft start/external issue | 88 | 90 | 74 | 252 |
| baffle bracket loose/damage | 30 | 35 | 17 | 82 |
| baffle crack/damage/loose/miss | 487 | 545 | 262 | 1294 |
| baffle mount loose/damage | 40 | 42 | 30 | 112 |
| baffle plug need repair/replace | 417 | 465 | 260 | 1142 |
| baffle rivet loose/miss/damage | 85 | 92 | 47 | 224 |
| baffle screw miss/loose | 325 | 348 | 221 | 894 |
| baffle seal loose/damage | 307 | 336 | 216 | 859 |
| baffle spring damage | 74 | 79 | 35 | 188 |
| baffle tie/tie rod loose or damage | 215 | 303 | 138 | 656 |
| cowling miss/loose/damage | 77 | 89 | 45 | 211 |
| cylinder compression issue | 215 | 302 | 100 | 617 |
| cylinder crack/fail/need part repair | 163 | 196 | 106 | 465 |
| cylinder exhaust valve/stuck valve issue | 30 | 48 | 14 | 92 |
| cylinder head/exhaust gas temperature issue | 50 | 71 | 32 | 153 |
| cylinder/exhaust push rod/tube damage | 95 | 106 | 50 | 251 |
| drain line/tube damage | 65 | 127 | 36 | 228 |
| engine crankcase/crankshaft/firewall near repair | 58 | 99 | 32 | 189 |
| engine failure/fire/time out | 221 | 236 | 186 | 643 |
| engine idle/rpm issue | 127 | 150 | 101 | 378 |
| engine need repair/reinstall/clean | 145 | 148 | 78 | 371 |
| engine run rough | 212 | 311 | 147 | 670 |
| engine seal/tube/bolt loose or damage | 136 | 144 | 65 | 345 |
| engine/propeller overspeed or damage | 133 | 137 | 93 | 363 |
| induction damage/hardware fail | 50 | 51 | 32 | 133 |
| intake gasket leak/damage | 3622 | 4244 | 2274 | 10140 |
| intake tube/bolt/seal/boot loose or damage | 491 | 556 | 325 | 1372 |
| magneto failure | 45 | 51 | 45 | 141 |
| mixture fail/need adjust | 15 | 17 | 8 | 40 |
| oil cooler need maintenance | 110 | 123 | 79 | 312 |
| oil dipstick/tube need repair | 20 | 20 | 11 | 51 |
| oil leak/pressure issue | 55 | 53 | 22 | 130 |
| oil return line issue | 40 | 37 | 23 | 100 |
| pilot/in-flight noticed issue | 138 | 317 | 124 | 579 |
| rocker cover leak/loose/damage | 1895 | 2157 | 1167 | 5219 |
| spark plug need repair/replace | 15 | 15 | 9 | 39 |

### Flight class in the 2days header

`target_class` is the flight class ID. Value 0: 5844 flights. `before_after` = 0: 5844 flights. Equal: yes.

| target_class | Issue name (`label`) | Flights |
|---|---|---|
| 0 | after maintenance (no issue) | 5844 |
| 1 | baffle tie/tie rod loose or damage | 144 |
| 2 | cylinder compression issue | 143 |
| 3 | cylinder crack/fail/need part repair | 108 |
| 4 | engine failure/fire/time out | 161 |
| 5 | engine idle/rpm issue | 93 |
| 6 | engine need repair/reinstall/clean | 80 |
| 7 | engine run rough | 141 |
| 8 | engine seal/tube/bolt loose or damage | 76 |
| 9 | engine/propeller overspeed or damage | 94 |
| 10 | intake gasket leak/damage | 2098 |
| 11 | intake tube/bolt/seal/boot loose or damage | 269 |
| 12 | oil cooler need maintenance | 75 |
| 13 | pilot/in-flight noticed issue | 75 |
| 14 | rocker cover leak/loose/damage | 1024 |
| 15 | baffle crack/damage/loose/miss | 304 |
| 16 | baffle plug need repair/replace | 254 |
| 17 | baffle rivet loose/miss/damage | 55 |
| 18 | baffle screw miss/loose | 211 |
| 19 | baffle seal loose/damage | 197 |

### Predefined fold by before_after, 2days header

| fold | before_after = 0 | before_after = 1 | Total |
|---|---|---|---|
| 0 | 1167 | 1123 | 2290 |
| 1 | 1123 | 1166 | 2289 |
| 2 | 1162 | 1127 | 2289 |
| 3 | 1192 | 1097 | 2289 |
| 4 | 1200 | 1089 | 2289 |

## 3. Item 3: channel names and units

Parquet columns: 26. Mapped channels: 23. Excluded columns: 3. Columns neither mapped nor excluded: 0. Mapped or excluded names that are not parquet columns: 0.

Group sizes: monitoring 16, mixed 2, operational 5.

### Channels, in model input order

| # | Channel | Group | Parquet type | Unit | G1000 unit row | Note |
|---|---|---|---|---|---|---|
| 0 | `volt1` | monitoring | double | V | volts |  |
| 1 | `volt2` | monitoring | double | V | volts |  |
| 2 | `amp1` | monitoring | double | A | amps |  |
| 3 | `amp2` | monitoring | double | A | amps |  |
| 4 | `FQtyL` | monitoring | double | gal | gals | decreases with time in flight; time-correlated (CONTEXT 4.1) |
| 5 | `FQtyR` | monitoring | double | gal | gals | decreases with time in flight; time-correlated (CONTEXT 4.1) |
| 6 | `E1 FFlow` | mixed | double | gph | gph |  |
| 7 | `E1 OilT` | monitoring | double | degF | deg F |  |
| 8 | `E1 OilP` | monitoring | double | psi | psi |  |
| 9 | `E1 RPM` | mixed | double | rpm | rpm |  |
| 10 | `E1 CHT1` | monitoring | double | degF | deg F | depends on power setting (CONTEXT 4.1) |
| 11 | `E1 CHT2` | monitoring | double | degF | deg F | depends on power setting (CONTEXT 4.1) |
| 12 | `E1 CHT3` | monitoring | double | degF | deg F | depends on power setting (CONTEXT 4.1) |
| 13 | `E1 CHT4` | monitoring | double | degF | deg F | depends on power setting (CONTEXT 4.1) |
| 14 | `E1 EGT1` | monitoring | double | degF | deg F | depends on power setting (CONTEXT 4.1) |
| 15 | `E1 EGT2` | monitoring | double | degF | deg F | depends on power setting (CONTEXT 4.1) |
| 16 | `E1 EGT3` | monitoring | double | degF | deg F | depends on power setting (CONTEXT 4.1) |
| 17 | `E1 EGT4` | monitoring | double | degF | deg F | depends on power setting (CONTEXT 4.1) |
| 18 | `OAT` | operational | double | degC | deg C |  |
| 19 | `IAS` | operational | double | kt | kt |  |
| 20 | `VSpd` | operational | double | ft/min | fpm |  |
| 21 | `NormAc` | operational | double | g | G |  |
| 22 | `AltMSL` | operational | double | ft | ft msl | paper Table 1 says miles; the G1000 format says ft msl |

### Excluded columns

| Column | Parquet type | Reason |
|---|---|---|
| `Master Index` | int64 | Flight identifier. It links a flight to its header row. It is not a sensor. |
| `timestep` | int64 | Integer step counter within a flight. The NGAFIDDATASET README says 0 is the first timestep and that the rows of a flight must be sorted by it. It is not one of the 23 sensors of CONTEXT 4.1. |
| `cluster` | string | String column in the parquet files. It is constant within a flight and has the same number of distinct values as the header has labels. The NGAFID paper says the logbook entries were clustered into 36 maintenance issue types, which is probably what this column holds, but no source names the column. It is not one of the 23 sensors of CONTEXT 4.1. If it equals the issue label, it would be a label leak as an input. |

### Units

- Units in the parquet metadata: none. The inspect script reports: "no units found in the parquet field metadata".
- Parquet schema metadata keys: pandas.
- Status of the units in `configs/channels_ngafid.yaml`: **cited from the G1000 log format. NGAFID does not state units.**
- Source of the units: GPSBabel style file for the Garmin G1000 datalog CSV format (https://github.com/GPSBabel/gpsbabel/blob/master/style/garmin_g1000.style), read October 2026, master branch. Matched on: the units row and the column-name row of the file header, matched column by column (69 columns). All 23 channel names below appear in that column-name row with the same spelling.
- Not established: No NGAFID document says that the NGAFID files kept the G1000 units. A conversion on ingest is not excluded by any source. The scale of the extremes in data/raw/ngafid/2days/stats.csv fits these units where it can tell them apart (AltMSL in thousands, CHT and EGT in hundreds to thousands).

### The cluster column

`cluster` has 36 distinct values. The most distinct values within one flight: 1. The all_flights header has 36 distinct labels. The JSON has no cross-tabulation of `cluster` against `label`.

## 4. Item 4: flight-length distribution

Lengths are in rows. 1 row = 1 s. The NGAFID paper states that the sensors record every second (section 7). The JSON has no timestamp column to confirm it.

| Source | n | mean | std | min | q0.01 | q0.05 | q0.25 | q0.5 | q0.75 | q0.95 | q0.99 | max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all_flights header `flight_length` | 28935 | 3879.02 | 3065.59 | 12 | 14 | 29 | 419 | 4402 | 5771 | 9212.3 | 12107.7 | 30059 |
| parquet rows per flight (all flights) | 28935 | 3879.02 | 3065.59 | 12 | 14 | 29 | 419 | 4402 | 5771 | 9212.3 | 12107.7 | 30059 |
| 2days header `flight_length` | 11446 | 5517.54 | 2211.16 | 605 | 1134.45 | 2255 | 4288.25 | 5282.5 | 6253 | 9942.75 | 12512.2 | 20679 |

### Median

| Source | Median (rows) | Median (h) | Median / 1 h (CONTEXT 4.1 expectation) |
|---|---|---|---|
| all_flights header `flight_length` | 4402 | 1.22 | 1.22 |
| parquet rows per flight (all flights) | 4402 | 1.22 | 1.22 |
| 2days header `flight_length` | 5282.5 | 1.47 | 1.47 |

## 5. Item 5: missingness per channel

Counted over the parquet rows of all flights (not only the 2days flights). A value counts as missing when it is NaN or null.

| Channel | Rows | NaN or null | Rate (%) = NaN or null / Rows |
|---|---|---|---|
| `volt1` | 112239320 | 17084 | 0.015 |
| `volt2` | 112239320 | 5497765 | 4.898 |
| `amp1` | 112239320 | 27432 | 0.024 |
| `amp2` | 112239320 | 5507225 | 4.907 |
| `FQtyL` | 112239320 | 19369 | 0.017 |
| `FQtyR` | 112239320 | 17233 | 0.015 |
| `E1 FFlow` | 112239320 | 19338 | 0.017 |
| `E1 OilT` | 112239320 | 20446 | 0.018 |
| `E1 OilP` | 112239320 | 22997 | 0.020 |
| `E1 RPM` | 112239320 | 21104 | 0.019 |
| `E1 CHT1` | 112239320 | 593590 | 0.529 |
| `E1 CHT2` | 112239320 | 5527945 | 4.925 |
| `E1 CHT3` | 112239320 | 5517505 | 4.916 |
| `E1 CHT4` | 112239320 | 5514479 | 4.913 |
| `E1 EGT1` | 112239320 | 51360 | 0.046 |
| `E1 EGT2` | 112239320 | 67321 | 0.060 |
| `E1 EGT3` | 112239320 | 52409 | 0.047 |
| `E1 EGT4` | 112239320 | 34197 | 0.030 |
| `OAT` | 112239320 | 63993 | 0.057 |
| `IAS` | 112239320 | 53170 | 0.047 |
| `VSpd` | 112239320 | 56889 | 0.051 |
| `NormAc` | 112239320 | 452406 | 0.403 |
| `AltMSL` | 112239320 | 501969 | 0.447 |

All mapped channels together: 29657226 of 2581504360 values, 1.149 %. CONTEXT 4.1 reports about 1 %.

Channels above 1 %: volt2 (4.898 %), amp2 (4.907 %), E1 CHT2 (4.925 %), E1 CHT3 (4.916 %), E1 CHT4 (4.913 %).

## 6. What the JSON files do not contain

- The 2days header has no aircraft ID and no maintenance-event ID column. Whether the predefined folds are disjoint in aircraft or in maintenance events cannot be checked from these files. The P3 leakage gap measures it (DEC-05).
- The units come from the G1000 log format, not from NGAFID. No NGAFID document states them (sections 3 and 7).
- The JSON has no cross-tabulation of `date_diff` against `before_after`. The card does not state the sign of `date_diff`.
- The JSON has no per-flight pattern of missing values. The rates in section 5 are totals.
- 1 row = 1 s. The NGAFID paper states that the sensors record every second (section 7). The JSON has no timestamp column to confirm it.

## 7. Published descriptions checked

These statements were read from the cited pages in October 2026 with a fetch tool. The wording is a paraphrase.
They are not measured here. No number in sections 0 to 5 uses them.

| Item | What the sources say | Source |
|---|---|---|
| Sampling rate | The 23 sensors record data every second. | Yang & Desell, arXiv 2210.07317; Yang, LaBella & Desell, arXiv 2110.03757 |
| Units | Not stated: not in the channel table of the paper, the README, or the Zenodo page. The G1000 log format lists a unit for each of the 23 column names (section 3). | Yang & Desell, arXiv 2210.07317; github.com/hyang0129/NGAFIDDATASET, README; Zenodo record 10.5281/zenodo.6624956; GPSBabel garmin_g1000.style, https://github.com/GPSBabel/gpsbabel/blob/master/style/garmin_g1000.style |
| Benchmark subset | All flights within two days of the maintenance period, without the flights during the maintenance period, for issue classes with at least 50 flights. | Yang & Desell, arXiv 2210.07317 |
| Labels | A flight is labelled before or after maintenance from the date of the flight and the date of the maintenance. Some flights fall on the day of maintenance. | Yang & Desell, arXiv 2210.07317 |
| Missing values | About 1 % of all data points are NaN. The full dataset keeps them. | Yang & Desell, arXiv 2210.07317 |
| Issue types | The logbook entries were clustered into 36 maintenance issue types, and the paper also describes five groups (engine, baffle, oil, cylinder, other). No source names the parquet column `cluster` or the header column `hierarchy`. | Yang & Desell, arXiv 2210.07317 |
| Normalization | The minimum and maximum of each channel were calculated over all of the data. No source names `stats.csv`. | Yang & Desell, arXiv 2210.07317 |
| Folds | The paper uses 5-fold cross-validation and does not say how the folds were formed. The second paper says its validation flights come from tail numbers that are not in its training data. No source says that the released `fold` column is disjoint in aircraft. | Yang & Desell, arXiv 2210.07317; Yang, LaBella & Desell, arXiv 2110.03757 |
| date_diff | Not defined in the paper, the README, or the Zenodo page. | Yang & Desell, arXiv 2210.07317; github.com/hyang0129/NGAFIDDATASET, README; Zenodo record 10.5281/zenodo.6624956 |
| Aircraft and engine | All flights were flown with Cessna 172 aircraft. The second paper names the 172S. Neither paper names the engine. A reference work lists the 172S with a four-cylinder Lycoming IO-360-L2A, which matches the four CHT and four EGT channels. | Yang & Desell, arXiv 2210.07317; Yang, LaBella & Desell, arXiv 2110.03757; Wikipedia, Cessna 172 (not a primary source) |
| Row order | In the flight data, timestep 0 is the first step. Sort the rows of a flight by timestep. | github.com/hyang0129/NGAFIDDATASET, README |
