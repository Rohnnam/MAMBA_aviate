# The sentences of the web UI (P10.H, DEC-83)

Every sentence that the web UI shows is in `serve/webui/copy.py`, in the dict `COPY`, as a fixed template (R17: no text is written by a model). A template is filled only with numbers, ids and
names that come from a report, from the audit records or from the channel file. The one text that is not a template is the `summary` of a report, which the UI shows as it is, inside
"Technical detail" only (it is the fixed-template text of `grounding/report.py`, DEC-76 (g)). No POH wording is used (R18): the UI shows only the section number that a report carries.

This file has one row for each key of `COPY`: the key, the sentence (`{name}` marks a value that is filled in), and where each claim in the sentence comes from. A test
(`tests/test_p10h_webui_dec83.py`) fails if a key of `COPY` has no row here, if a row has no source, or if a sentence here differs from `copy.py`.
"the UI's own wording" means: the words are the UI's and make no claim beyond what a cited record says. DEC-nn (x) is item (x) of that record in `docs/decisions.md`.
The README that the brief of P10.H mentions is not in the repository; the claims that DEC-73 (b), DEC-68 (a) and DEC-77 (g) mark as "the text that the README must keep" are cited from the DEC.

## The sentences

| key | sentence | source of each claim |
|---|---|---|
| `app_name` | FleetState | the UI's own wording |
| `skip_link` | Skip to content | the UI's own wording |
| `nav_label` | Screens | the UI's own wording |
| `nav_fleet` | Fleet | the UI's own wording; the three screens: DEC-83 (c) |
| `nav_aircraft` | Aircraft | the UI's own wording; DEC-83 (c) |
| `nav_assurance` | Assurance | the UI's own wording; DEC-83 (c) |
| `updated` | Updated {time} | the UI's own wording |
| `updates_announce` | Results updated at {time}. | the UI's own wording |
| `about_link` | About these results | the UI's own wording |
| `about_title` | About these results | the UI's own wording |
| `about_intro` | FleetState compares each flight with flights that came before maintenance. Read every result with these limits in mind. | the UI's own wording; 'resembles flights that came before maintenance': the score is the probability of the before-maintenance class, DEC-76 (h) |
| `close` | Close | the UI's own wording |
| `engineering_link` | Open the engineering view | the UI's own wording; the engineering view is the Streamlit dashboard, DEC-78, DEC-83 (b) |
| `loading` | Loading | the UI's own wording |
| `show_numbers` | Show the numbers | the UI's own wording |
| `show_numbers_for` | for {name} | the UI's own wording |
| `show_numbers_history` | for the score of each flight | the UI's own wording |
| `state_attention` | Needs attention | the four-state rule, DEC-83 (d): flag raised and status VALIDATED |
| `state_attention_sub` | The audit found no sign that this comes from how the flight was flown. | DEC-67 (b): a VALIDATED verdict means that no large shortcut is visible, not a proof; DEC-65 (f) (the status rule); DEC-83 (d) |
| `state_caution` | Review with caution | the four-state rule, DEC-83 (d): flag raised and status CONTEXT-DRIVEN or INCONCLUSIVE |
| `state_caution_context` | This may reflect how the flight was flown, not the health of the engine. | grounding/report.py (fixed templates of the report), DEC-76 (g): 'the flag may reflect flight context and not system health' (CONTEXT-DRIVEN) |
| `state_caution_inconclusive` | The audit could not tell whether this reflects the engine or how the flight was flown. | grounding/report.py (fixed templates of the report), DEC-76 (g): the three INCONCLUSIVE rows say that the audit could not be completed or is not conclusive |
| `state_no_flag` | No flag raised | DEC-76 (c): the flag is raised only when the LAC set is exactly the before-maintenance class |
| `state_no_flag_sub` | This is not a clearance. | DEC-76 (c) (a flight that the model cannot decide is not flagged); DEC-73 (b) (37.2% of DEV flights); the UI's own wording |
| `state_awaiting` | Awaiting first report | DEC-77 (l): GET /v1/fleet gives an aircraft without a report a null score, status and flight |
| `state_awaiting_sub` | No flight has been analysed yet. | the UI's own wording |
| `state_broken` | This report could not be read | the UI's own wording; the case is a report that the page cannot read (DEC-83 (g)) |
| `state_broken_sub` | The rest of the fleet is shown as usual. | the UI's own wording |
| `fleet_title` | Fleet | the UI's own wording |
| `fleet_hero_attention` | {a} of {n} aircraft need attention. | the counts of the four-state rule, DEC-83 (d); GET /v1/fleet, DEC-77 (l) |
| `fleet_hero_caution` | {c} of {n} aircraft have a flag to review with caution. | as above |
| `fleet_hero_no_flag` | No flag raised on {f} aircraft. | as above; never 'all clear' (DEC-83 (c)) |
| `fleet_hero_awaiting` | No flight has been analysed on {w} aircraft yet. | as above |
| `fleet_detail_caution` | {c} more to review with caution. | as above |
| `fleet_detail_awaiting` | {w} awaiting a first report. | as above |
| `fleet_detail_no_flag` | No flag is not a clearance. | DEC-76 (c) and the UI's own wording |
| `fleet_empty_title` | No flights analysed yet. | the UI's own wording |
| `fleet_empty_text` | Upload a flight to the service to see results here. | DEC-76 (i): an aircraft is made by its first write (an upload, a stream or a maintenance event); DEC-77 (d) (upload); the UI's own wording |
| `card_flights_one` | Last flight {flight} · 1 flight analysed | GET /v1/fleet: last_flight_id, n_flights (DEC-77 (l)) |
| `card_flights_many` | Last flight {flight} · {n} flights analysed | as above |
| `card_no_flights` | No flight analysed | the UI's own wording |
| `card_score` | Latest score {score} | GET /v1/fleet: maintenance_score (DEC-76 (h)); two decimals: the UI's own wording |
| `card_live` | Live | GET /v1/fleet: live_flight_id (a stream is running, DEC-77 (e)) |
| `card_live_label` | A stream is running for this aircraft | the UI's own wording |
| `card_maintenance` | Maintenance logged {date} | GET /v1/fleet: last_maintenance_time (DEC-77 (k)) |
| `card_no_maintenance` | No maintenance logged | as above (no event stored) |
| `card_history_one` | Score of the only flight: {score}. | GET .../reports, oldest first (DEC-77 (l)) |
| `card_history_many` | Scores of the last {n} flights, oldest first: {scores}. Latest {latest}. | as above |
| `ac_flights` | Flights, newest first | the UI's own wording |
| `ac_flight_aria` | Flight {flight}, score {score}, {state} | the UI's own wording |
| `ac_head_attention` | Flight {flight} resembles flights that came before maintenance. | DEC-76 (h) (the score is the probability of the before-maintenance class); the state: DEC-83 (d) |
| `ac_head_signal_most` | Most of the signal comes from {group}. | DEC-77 (g) (the shares of the attribution of the binary logit); the three groups: configs/channels_ngafid.yaml `groups`, CONTEXT 4.1; 'most' means a share of 0.5 or more (the UI's own wording) |
| `ac_head_signal_largest` | The largest part of the signal comes from {group}. | as above |
| `ac_head_caution_context` | Flight {flight} resembles flights that came before maintenance, but the audit says this may reflect how the flight was flown. | grounding/report.py (fixed templates of the report), DEC-76 (g) (CONTEXT-DRIVEN) |
| `ac_head_caution_inconclusive` | Flight {flight} resembles flights that came before maintenance, but the audit could not confirm what drove it. | grounding/report.py (fixed templates of the report), DEC-76 (g) (INCONCLUSIVE) |
| `ac_head_no_flag` | No flag raised for flight {flight}. That is not a clearance. | DEC-76 (c); the UI's own wording |
| `ac_head_awaiting` | No flight of {aircraft} has been analysed yet. | the UI's own wording |
| `where_title` | Where to look | the UI's own wording |
| `where_system` | System area | grounding.ata_chapter, DEC-76 (d) |
| `where_system_ata` | ATA chapter {chapter} | grounding.ata_chapter ('73 Engine Fuel and Control'), DEC-68 (a) |
| `where_no_system` | No system area is assigned to this issue type. | DEC-76 (d): grounding is null when the entry of the class is not verified or the issue set is empty |
| `where_issue` | Most likely issue | issue_class_set, first class: DEC-76 (d) (the grounding is for the most probable class) |
| `where_issue_of` | 1 of {n} possible issue types | DEC-76 (d) |
| `where_issue_only` | The only possible issue type | DEC-76 (d) |
| `where_issue_all` | All {n} possible issue types | DEC-76 (c) (the names of the APS set, most probable first) |
| `where_issue_none` | No issue type could be narrowed down for this flight. | DEC-76 (c): the set of a raised flag may be empty |
| `where_sensors` | Sensors that drove the flag | attribution.top_channels: the 3 channels with the largest sum of \|IG\|, DEC-77 (g) |
| `where_sensors_none` | No sensor was picked out for this flight. | DEC-77 (g): only channels with a positive value |
| `where_match_yes` | At least one of these sensors is expected for this issue type. | grounding.attribution_matches_expected, DEC-76 (e); expected channels: grounding/issue_map.yaml (DRAFTS, DEC-68 (a)) |
| `where_match_no` | None of these sensors is among those expected for this issue type. | as above |
| `where_match_null` | No sensors are listed as expected for this issue type, so there is nothing to compare. | DEC-76 (e): null when the class lists no expected channels |
| `where_draft` | Draft mapping. The system area and the expected sensors were drafted from general knowledge and have not been validated. | DEC-68 (a), DEC-72 (c): the ATA chapters and expected channels are Claude's drafts from general knowledge and were not validated (the README text of DEC-73 (b)) |
| `where_weak` | A match is a weak sign: with three sensors picked from 23, one often matches by chance. | DEC-77 (g): TOP_CHANNELS = 3 of 23; with 3 expected channels the chance that at least one is in the top 3 is 0.36, 'a weak sign' |
| `sensor_raw` | Sensor {raw} | the UI's own wording |
| `sensor_aria` | {name} over the flight. From {first} to {last}; lowest {lo}, highest {hi}. | the UI's own wording; the numbers are read from the flight log (DEC-77 (m)) |
| `sensor_phase_aria` | Phases: {phases}. | the phases of the report, DEC-77 (h) |
| `sensor_missing` | {n} of {total} readings are missing and are not drawn. | DEC-78 (f): the line breaks where the log has a missing value |
| `sensor_no_log` | There is no sensor recording for this flight, so no chart can be drawn. | DEC-78 (h): a missing log gives a message and the rest of the page |
| `sensor_unreadable` | The sensor recording of this flight could not be read, so no chart can be drawn. | DEC-78 (h) |
| `sensor_not_in_log` | This sensor is not in the recording of this flight. | the UI's own wording |
| `sensor_units` | Units are those of the Garmin G1000 log format. The data source does not state units. | configs/channels_ngafid.yaml `units_status`: 'NGAFID does not state units'; the units are cited from the G1000 log format |
| `sensor_phase` | Phase | the UI's own wording |
| `sensor_from` | From | the UI's own wording |
| `sensor_to` | To | the UI's own wording |
| `sensor_lowest` | Lowest | the UI's own wording |
| `sensor_average` | Average | the UI's own wording |
| `sensor_highest` | Highest | the UI's own wording |
| `sensor_whole_flight` | Whole flight | the UI's own wording |
| `sensor_hover` | {time} · {phase} · {value} | the UI's own wording |
| `sensor_hover_nophase` | {time} · {value} | the UI's own wording |
| `sure_title` | How sure | the UI's own wording |
| `sure_score_label` | Resemblance to pre-maintenance flights | DEC-76 (h): maintenance_score is the probability of class 1 (before maintenance) from the binary head |
| `sure_score_what` | This is the share the model gives to before-maintenance flights. It is not the chance that something will fail. | DEC-76 (h); PLAN/CONTEXT make no claim of failure prediction (DEC-83 (c)) |
| `sure_coverage` | The flag is built so that the right answer, before or after maintenance, is inside the model's set about {target} of the time. On development flights the measured rate was {measured}. That was measured on development data, not on the final model. | DEC-76 (h): binary_flag.coverage_target = 1 - CONFORMAL_ALPHA = 0.9; empirical_coverage is a DEV record of the four fold models and not a measurement of the final model; DEC-77 (f) |
| `sure_holdout_False` | It has not been tested on held-out flights yet. | R14 and PLAN P11.1: the HOLDOUT is first used at P11.1; the sentence follows HOLDOUT_EVALUATED (serve/webui/copy.py) |
| `sure_holdout_True` | It has also been tested on held-out flights. | as above |
| `trust_title` | Can the explanation be trusted? | the UI's own wording |
| `trust_validated` | Audit passed. It found no sign that this flag comes from how the flight was flown. That is not a proof. | grounding/report.py (fixed templates of the report), DEC-76 (g) (VALIDATED); DEC-67 (b): no large shortcut is visible, not a proof |
| `trust_context` | Audit warning. This flag may reflect how the flight was flown, not the health of the engine. | grounding/report.py (fixed templates of the report), DEC-76 (g) (CONTEXT-DRIVEN) |
| `trust_inconclusive` | Audit inconclusive. It could not tell whether this flag reflects the engine or how the flight was flown. | grounding/report.py (fixed templates of the report), DEC-76 (g) (INCONCLUSIVE) |
| `trust_no_flag` | There is no flag, so there is no explanation to check. | DEC-65 (l) 7: the status of a flag is meaningful for flagged flights |
| `trust_basis` | The audit numbers behind this come from four models trained on development data, not from the model that scored this flight. | DEC-77 (i), (r) 1: the class-audit numbers of a report are the least favourable per-fold values of the four DEV-fold models, not of the served model |
| `trust_bar` | Where the signal came from | the UI's own wording |
| `trust_bar_aria` | Where the signal came from: {parts}. | the UI's own wording |
| `trust_no_shares` | No breakdown of the signal is available for this flight. | DEC-76 (b): the three shares are all given or all null |
| `group_monitoring` | Engine, fuel and electrical sensors | configs/channels_ngafid.yaml `groups`: 'Measure system state. Primary carriers of fault signal' (monitoring channels: volt, amp, FQty, OilT, OilP, CHT, EGT) |
| `group_mixed` | Power-setting sensors (RPM, fuel flow) | configs/channels_ngafid.yaml `groups`: 'dominated by throttle and mixture settings' (mixed channels: E1 FFlow and E1 RPM) |
| `group_operational` | How the flight was flown | configs/channels_ngafid.yaml `groups`: 'Flight profile, piloting style, weather' (OAT, IAS, VSpd, NormAc, AltMSL) |
| `env_title` | Operating limits | the UI's own wording |
| `env_none` | No limit exceeded. | DEC-76 (b): envelope_violations is a list, empty when nothing was found |
| `env_some_one` | 1 limit exceeded. | DEC-76 (b) |
| `env_some_many` | {n} limits exceeded. | DEC-76 (b) |
| `env_row` | {channel}: {value}, limit {limit} ({source}) | DEC-76 (b): each violation has channel, value, limit and source (the POH section label only, R18) |
| `env_caution` | A limit is checked once a second with no condition on the phase of flight, so it can be crossed in normal operation, for example at engine start. | DEC-73 (b): 'A limit has no phase condition and a duration of one sample at 1 Hz ... the oil-pressure minimum can fire at engine start' |
| `env_off` | Limit checks are not set up for this aircraft. | FB9.1, DEC-76 (b): the value 'not configured'; never 'no exceedances' |
| `ntsb_title` | Context | the UI's own wording |
| `ntsb_one` | 1 NTSB-recorded event involving this system. Context only: it counts events of the system, not of this fault. | CONTEXT 10.3, DEC-78 (d), DEC-71 (g): a count of events at the system node, context and not evidence; DEC-76 (d): the count is given when the class has a code |
| `ntsb_many` | {n} NTSB-recorded events involving this system. Context only: it counts events of the system, not of this fault. | as above |
| `hist_title` | History | the UI's own wording |
| `hist_order` | Flights are shown in the order they were analysed. A report carries no flight date. | DEC-78 (d): a report carries no flight date; the order is the order of upload |
| `hist_aria` | Score of each flight, oldest first: {items}. | the UI's own wording |
| `hist_item` | {flight} {score} ({state}) | the UI's own wording |
| `hist_flight` | Flight | the UI's own wording |
| `hist_score` | Score | the UI's own wording |
| `hist_state` | State | the UI's own wording |
| `tech_title` | Technical detail | the UI's own wording |
| `tech_summary` | Report summary | the UI's own wording |
| `tech_audit` | Audit numbers | the UI's own wording |
| `tech_model` | Model version | DEC-76 (h): model_version is the sha256 of the F* weights |
| `tech_phases` | Flight phases | the UI's own wording |
| `tech_not_computed` | not computed | DEC-76 (b): a number that was not computed is null |
| `tech_yes` | yes | the UI's own wording |
| `tech_no` | no | the UI's own wording |
| `tech_z` | Excess-overlap z | the field names of the class audit, CONTEXT 11.4 (technical detail only) |
| `tech_reff` | R_eff | as above |
| `tech_loud` | Loudness ratio | as above |
| `tech_drop` | Matched-pair drop | as above |
| `tech_met` | Preconditions met | as above |
| `tech_from` | From (s) | the UI's own wording |
| `tech_to` | To (s) | the UI's own wording |
| `not_available` | not available | the UI's own wording |
| `fleet_detail_broken` | {b} could not be read. | the UI's own wording |
| `as_title` | How this was checked | the UI's own wording |
| `as_hero` | Across {n} development flights, {a} had a validated explanation, {b} were context-driven and {c} inconclusive. | docs/results/P8_clean.json `status_counts.all` (flight_status_rows of serve/dashdata.py); DEC-67 (a): 8726 VALIDATED, 3 CONTEXT-DRIVEN, 427 INCONCLUSIVE of 9156 DEV flights |
| `as_stat_flights` | Development flights | the UI's own wording; the number under it is the one of `as_hero` (docs/results/P8_clean.json `status_counts.all`; DEC-67 (a)) |
| `as_stat_validated` | Validated | the UI's own wording; the number under it is the one of `as_hero` (docs/results/P8_clean.json `status_counts.all`; DEC-67 (a)) |
| `as_stat_context` | Context-driven | the UI's own wording; the number under it is the one of `as_hero` (docs/results/P8_clean.json `status_counts.all`; DEC-67 (a)) |
| `as_stat_inconclusive` | Inconclusive | the UI's own wording; the number under it is the one of `as_hero` (docs/results/P8_clean.json `status_counts.all`; DEC-67 (a)) |
| `as_binary_title` | The audit of the flag | the UI's own wording |
| `as_binary` | The check that the flag does not just read the flight profile was run on {n} models trained on different parts of the development data. {p} of {n} passed. | docs/results/P8_clean.json `folds[].binary_task.class_audit`; DEC-67 (a): PASS in 4 of 4 fold models |
| `as_what_title` | What the audit asks | the UI's own wording |
| `as_what` | For each flight the audit asks two things: whether the model still works as well on flights that were flown alike, and how much of its signal comes from engine, fuel and electrical sensors rather than from how the flight was flown. A fixed rule turns the answers into one of three verdicts. | DEC-65 (d): the matched-pair drop of the balanced accuracy and m, the share of the attribution on monitoring and mixed channels; Table P8-A is the fixed rule |
| `as_rule_title` | How the audit rule was set | the UI's own wording |
| `as_rule` | The cut-offs of the rule were fitted on {n} known cases, so its record on them is a fit and not a test. On those cases the audit found {hit} of {n_shortcut} planted shortcuts and raised {fa} false alarms in {n_genuine} genuine cases. | DEC-64 (d), DEC-67 (b): the thresholds were fitted in sample on the 7 instances of docs/results/R8_1.json; found 2 of 4 planted shortcuts, 0 false alarms in 3 genuine instances (the record is read, not typed) |
| `as_valid_title` | What validated means | the UI's own wording |
| `as_valid` | Validated means that no large shortcut is visible. It does not prove that there is none. | DEC-67 (b); the same sentence as dashdata TEXT['audit_reading'] (DEC-78 (g)) |
| `as_limits_title` | Limits | the UI's own wording |
| `as_missing` | The audit records could not be read. {why} | serve/dashdata.py ResultsError text (DEC-78 (h)) |
| `err_unreachable_title` | Cannot reach the service | the UI's own wording |
| `err_unreachable` | Cannot reach the FleetState service at {url}. Retrying. | the brief of P10.H; the wording of serve/dashdata.py TEXT['api_down'] is the model (DEC-78 (h)) |
| `err_bad_title` | The service answered with something unreadable | the UI's own wording |
| `err_bad` | The FleetState service at {url} answered with something this page cannot read. | serve/dashdata.py TEXT['api_bad'] (DEC-78 (h)) |
| `err_retry` | Retry | the UI's own wording |
| `err_not_found_title` | No such aircraft | the UI's own wording |
| `err_not_found` | There is no aircraft {aircraft} in the fleet. | DEC-77 (l): an unknown aircraft is 404 |
| `err_back` | Back to the fleet | the UI's own wording |
| `err_report` | This report could not be read. | the UI's own wording |
| `err_page` | This page could not be shown. Retry, or open another screen. | the UI's own wording |
| `limit_research` | FleetState is decision support from a research model. It is not an airworthiness determination and not a substitute for inspection. | the UI's own wording; CONTEXT 12 (no compliance or workflow product features); DEC-76 (m) |
| `limit_flag` | A flag means that this flight resembles flights that came before maintenance. It is not a prediction that something will fail. | DEC-76 (c), (g): the flag is the state of the conformal set; the summary says 'the flag may reflect flight context'; the UI's own wording |
| `limit_no_flag` | No flag is not a clearance. On development data the model could not decide for about 37% of flights, and those get no flag. | DEC-73 (b): the LAC set gives both classes in 37.2% of the DEV flights (record values, not a gate); DEC-76 (c): such a flight is not flagged |
| `limit_data` | It was built and checked on public NGAFID flight data, from one flight school and one aircraft type, the Cessna 172S. | CONTEXT 4.1: 'the public release' of the NGAFID dataset (Zenodo, Kaggle); Origin: 'single flight school, all Cessna 172S' |
| `limit_holdout_False` | It has not been tested on held-out flights yet. | R14, PLAN P11.1, DEC-73 (b) ('HOLDOUT coverage is measured at P11.1 only') |
| `limit_holdout_True` | It has also been tested on held-out flights. | as above; used when HOLDOUT_EVALUATED is True |
| `limit_issue` | The list of possible issue types is weak and often long. On development data its first pick was right for 40 to 45 in 100 flights that came before maintenance, and the list held 9 of 19 types on average. | DEC-73 (b): 'top-1 accuracy on the before-flights is 0.40 to 0.45 by fold ... mean set size of 9.142 of 19 classes' (DEV record values, leave-one-fold-out) |
| `limit_draft` | The ATA chapter and the expected sensors of each issue type are drafts. They were drafted from general knowledge and have not been validated. | DEC-68 (a), DEC-72 (c), DEC-73 (b): drafts from general knowledge, not validated |
| `limit_audit` | The explanation check uses audit numbers measured on four development models, not on the model that scored the flight. | DEC-77 (i), (r) 1 |
| `limit_seed` | The model was trained once, with one random seed. There is no spread across seeds. | DEC-74 (k), DEC-77 (r) 3 (the final model is one seed); DEC-65 (l) 6 (the four fold models are seed 0 only) |
| `limit_ntsb` | NTSB counts are context only. They count events of a system, not events of a fault. | CONTEXT 10.3, DEC-71 (g), DEC-78 (d) |

## The names of the sensors

`CHANNEL_NAMES` in `serve/webui/copy.py`. The 23 channel names are the column names of the Garmin G1000 datalog format (`configs/channels_ngafid.yaml`). The words are the usual reading of
those names (E1 = engine 1, CHT = cylinder head temperature, EGT = exhaust gas temperature, FFlow = fuel flow, OilP and OilT = oil pressure and temperature, FQty = fuel quantity,
OAT = outside air temperature, IAS = indicated airspeed, VSpd = vertical speed, NormAc = normal acceleration, AltMSL = altitude above mean sea level). They are the UI's reading and were
**not checked against a Garmin document**. A name that is not in the table is shown as it is.

| channel | shown as |
|---|---|
| `volt1` | Voltage 1 |
| `volt2` | Voltage 2 |
| `amp1` | Current 1 |
| `amp2` | Current 2 |
| `FQtyL` | Fuel quantity, left |
| `FQtyR` | Fuel quantity, right |
| `E1 FFlow` | Engine 1 fuel flow |
| `E1 OilT` | Engine 1 oil temperature |
| `E1 OilP` | Engine 1 oil pressure |
| `E1 RPM` | Engine 1 speed |
| `E1 CHT1` | Engine 1 cylinder 1 head temperature |
| `E1 CHT2` | Engine 1 cylinder 2 head temperature |
| `E1 CHT3` | Engine 1 cylinder 3 head temperature |
| `E1 CHT4` | Engine 1 cylinder 4 head temperature |
| `E1 EGT1` | Engine 1 cylinder 1 exhaust gas temperature |
| `E1 EGT2` | Engine 1 cylinder 2 exhaust gas temperature |
| `E1 EGT3` | Engine 1 cylinder 3 exhaust gas temperature |
| `E1 EGT4` | Engine 1 cylinder 4 exhaust gas temperature |
| `OAT` | Outside air temperature |
| `IAS` | Indicated airspeed |
| `VSpd` | Vertical speed |
| `NormAc` | Normal acceleration |
| `AltMSL` | Altitude above sea level |

## The names of the flight phases

`PHASE_NAMES`: the names of `data/phases.py` in words (DEC-77 (h)): taxi, takeoff, climb, cruise, descent, approach_landing become "Taxi", "Takeoff", "Climb", "Cruise", "Descent",
"Approach and landing". A name that is not in the table is shown with its underscores taken out.

## Claims whose source could not be confirmed

- "no maintenance professional has validated" (the wording of the brief): the records say that the ATA chapters and the expected channels were drafted from general knowledge and
  not checked against a Cessna document (DEC-68 (a), DEC-72 (c)). They do not say who did or did not read them. The UI says "have not been validated".
- The words for the 23 sensors (above): the UI's reading of the G1000 column names.
- "the UI's own wording" rows: no record says these things; they make no claim beyond the cited records.
