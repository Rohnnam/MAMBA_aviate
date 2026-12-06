"""P10.H (DEC-83): every sentence of the web UI, in one place.

R17: no text is written by a model. Each entry is a fixed template. It is filled only with numbers, ids and names that come from a report or from a record (the audit files,
the channel file). The one sentence that is not a template is the `summary` of a report; the UI shows it as it is, inside "Technical detail" only.
R18: no POH wording. The UI shows only the section number that a report carries.
docs/webui_copy.md has one row for each key of COPY, with the source of every claim in the sentence (a test fails if a key is missing there).
"""
from __future__ import annotations

# The owner sets this to True when phase P11.1 (the first and only use of the HOLDOUT flights) is done and its result is recorded (R14).
# While it is False, the UI says that the model has not yet been tested on held-out flights (the sentences `limit_holdout_False` and `sure_holdout_False`).
HOLDOUT_EVALUATED = False

COPY = {
    # ---- the frame of every screen
    "app_name": "FleetState",
    "skip_link": "Skip to content",
    "nav_label": "Screens",
    "nav_fleet": "Fleet",
    "nav_aircraft": "Aircraft",
    "nav_assurance": "Assurance",
    "updated": "Updated {time}",
    "updates_announce": "Results updated at {time}.",
    "about_link": "About these results",
    "about_title": "About these results",
    "about_intro": "FleetState compares each flight with flights that came before maintenance. Read every result with these limits in mind.",
    "close": "Close",
    "engineering_link": "Open the engineering view",
    "loading": "Loading",
    "show_numbers": "Show the numbers",
    "show_numbers_for": "for {name}",
    "show_numbers_history": "for the score of each flight",
    # ---- the four states (the rule is in docs/decisions.md, DEC-83 (d))
    "state_attention": "Needs attention",
    "state_attention_sub": "The audit found no sign that this comes from how the flight was flown.",
    "state_caution": "Review with caution",
    "state_caution_context": "This may reflect how the flight was flown, not the health of the engine.",
    "state_caution_inconclusive": "The audit could not tell whether this reflects the engine or how the flight was flown.",
    "state_no_flag": "No flag raised",
    "state_no_flag_sub": "This is not a clearance.",
    "state_awaiting": "Awaiting first report",
    "state_awaiting_sub": "No flight has been analysed yet.",
    "state_broken": "This report could not be read",
    "state_broken_sub": "The rest of the fleet is shown as usual.",
    # ---- screen 1: the fleet
    "fleet_title": "Fleet",
    "fleet_hero_attention": "{a} of {n} aircraft need attention.",
    "fleet_hero_caution": "{c} of {n} aircraft have a flag to review with caution.",
    "fleet_hero_no_flag": "No flag raised on {f} aircraft.",
    "fleet_hero_awaiting": "No flight has been analysed on {w} aircraft yet.",
    "fleet_detail_caution": "{c} more to review with caution.",
    "fleet_detail_awaiting": "{w} awaiting a first report.",
    "fleet_detail_no_flag": "No flag is not a clearance.",
    "fleet_empty_title": "No flights analysed yet.",
    "fleet_empty_text": "Upload a flight to the service to see results here.",
    "card_flights_one": "Last flight {flight} · 1 flight analysed",
    "card_flights_many": "Last flight {flight} · {n} flights analysed",
    "card_no_flights": "No flight analysed",
    "card_score": "Latest score {score}",
    "card_live": "Live",
    "card_live_label": "A stream is running for this aircraft",
    "card_maintenance": "Maintenance logged {date}",
    "card_no_maintenance": "No maintenance logged",
    "card_history_one": "Score of the only flight: {score}.",
    "card_history_many": "Scores of the last {n} flights, oldest first: {scores}. Latest {latest}.",
    # ---- screen 2: an aircraft
    "ac_flights": "Flights, newest first",
    "ac_flight_aria": "Flight {flight}, score {score}, {state}",
    "ac_head_attention": "Flight {flight} resembles flights that came before maintenance.",
    "ac_head_signal_most": "Most of the signal comes from {group}.",
    "ac_head_signal_largest": "The largest part of the signal comes from {group}.",
    "ac_head_caution_context": "Flight {flight} resembles flights that came before maintenance, but the audit says this may reflect how the flight was flown.",
    "ac_head_caution_inconclusive": "Flight {flight} resembles flights that came before maintenance, but the audit could not confirm what drove it.",
    "ac_head_no_flag": "No flag raised for flight {flight}. That is not a clearance.",
    "ac_head_awaiting": "No flight of {aircraft} has been analysed yet.",
    "where_title": "Where to look",
    "where_system": "System area",
    "where_system_ata": "ATA chapter {chapter}",
    "where_no_system": "No system area is assigned to this issue type.",
    "where_issue": "Most likely issue",
    "where_issue_of": "1 of {n} possible issue types",
    "where_issue_only": "The only possible issue type",
    "where_issue_all": "All {n} possible issue types",
    "where_issue_none": "No issue type could be narrowed down for this flight.",
    "where_sensors": "Sensors that drove the flag",
    "where_sensors_none": "No sensor was picked out for this flight.",
    "where_match_yes": "At least one of these sensors is expected for this issue type.",
    "where_match_no": "None of these sensors is among those expected for this issue type.",
    "where_match_null": "No sensors are listed as expected for this issue type, so there is nothing to compare.",
    "where_draft": "Draft mapping. The system area and the expected sensors were drafted from general knowledge and have not been validated.",
    "where_weak": "A match is a weak sign: with three sensors picked from 23, one often matches by chance.",
    "sensor_raw": "Sensor {raw}",
    "sensor_aria": "{name} over the flight. From {first} to {last}; lowest {lo}, highest {hi}.",
    "sensor_phase_aria": "Phases: {phases}.",
    "sensor_missing": "{n} of {total} readings are missing and are not drawn.",
    "sensor_no_log": "There is no sensor recording for this flight, so no chart can be drawn.",
    "sensor_unreadable": "The sensor recording of this flight could not be read, so no chart can be drawn.",
    "sensor_not_in_log": "This sensor is not in the recording of this flight.",
    "sensor_units": "Units are those of the Garmin G1000 log format. The data source does not state units.",
    "sensor_phase": "Phase",
    "sensor_from": "From",
    "sensor_to": "To",
    "sensor_lowest": "Lowest",
    "sensor_average": "Average",
    "sensor_highest": "Highest",
    "sensor_whole_flight": "Whole flight",
    "sensor_hover": "{time} · {phase} · {value}",
    "sensor_hover_nophase": "{time} · {value}",
    "sure_title": "How sure",
    "sure_score_label": "Resemblance to pre-maintenance flights",
    "sure_score_what": "This is the share the model gives to before-maintenance flights. It is not the chance that something will fail.",
    "sure_coverage": "The flag is built so that the right answer, before or after maintenance, is inside the model's set about {target} of the time. On development flights the measured rate was {measured}. That was measured on development data, not on the final model.",
    "sure_holdout_False": "It has not been tested on held-out flights yet.",
    "sure_holdout_True": "It has also been tested on held-out flights.",
    "trust_title": "Can the explanation be trusted?",
    "trust_validated": "Audit passed. It found no sign that this flag comes from how the flight was flown. That is not a proof.",
    "trust_context": "Audit warning. This flag may reflect how the flight was flown, not the health of the engine.",
    "trust_inconclusive": "Audit inconclusive. It could not tell whether this flag reflects the engine or how the flight was flown.",
    "trust_no_flag": "There is no flag, so there is no explanation to check.",
    "trust_basis": "The audit numbers behind this come from four models trained on development data, not from the model that scored this flight.",
    "trust_bar": "Where the signal came from",
    "trust_bar_aria": "Where the signal came from: {parts}.",
    "trust_no_shares": "No breakdown of the signal is available for this flight.",
    "group_monitoring": "Engine, fuel and electrical sensors",
    "group_mixed": "Power-setting sensors (RPM, fuel flow)",
    "group_operational": "How the flight was flown",
    "env_title": "Operating limits",
    "env_none": "No limit exceeded.",
    "env_some_one": "1 limit exceeded.",
    "env_some_many": "{n} limits exceeded.",
    "env_row": "{channel}: {value}, limit {limit} ({source})",
    "env_caution": "A limit is checked once a second with no condition on the phase of flight, so it can be crossed in normal operation, for example at engine start.",
    "env_off": "Limit checks are not set up for this aircraft.",
    "ntsb_title": "Context",
    "ntsb_one": "1 NTSB-recorded event involving this system. Context only: it counts events of the system, not of this fault.",
    "ntsb_many": "{n} NTSB-recorded events involving this system. Context only: it counts events of the system, not of this fault.",
    "hist_title": "History",
    "hist_order": "Flights are shown in the order they were analysed. A report carries no flight date.",
    "hist_aria": "Score of each flight, oldest first: {items}.",
    "hist_item": "{flight} {score} ({state})",
    "hist_flight": "Flight",
    "hist_score": "Score",
    "hist_state": "State",
    "tech_title": "Technical detail",
    "tech_summary": "Report summary",
    "tech_audit": "Audit numbers",
    "tech_model": "Model version",
    "tech_phases": "Flight phases",
    "tech_not_computed": "not computed",
    "tech_yes": "yes",
    "tech_no": "no",
    "tech_z": "Excess-overlap z",
    "tech_reff": "R_eff",
    "tech_loud": "Loudness ratio",
    "tech_drop": "Matched-pair drop",
    "tech_met": "Preconditions met",
    "tech_from": "From (s)",
    "tech_to": "To (s)",
    "not_available": "not available",
    "fleet_detail_broken": "{b} could not be read.",
    # ---- screen 3: how this was checked
    "as_title": "How this was checked",
    "as_hero": "Across {n} development flights, {a} had a validated explanation, {b} were context-driven and {c} inconclusive.",
    "as_stat_flights": "Development flights",
    "as_stat_validated": "Validated",
    "as_stat_context": "Context-driven",
    "as_stat_inconclusive": "Inconclusive",
    "as_binary_title": "The audit of the flag",
    "as_binary": "The check that the flag does not just read the flight profile was run on {n} models trained on different parts of the development data. {p} of {n} passed.",
    "as_what_title": "What the audit asks",
    "as_what": "For each flight the audit asks two things: whether the model still works as well on flights that were flown alike, and how much of its signal comes from engine, fuel and electrical sensors rather than from how the flight was flown. A fixed rule turns the answers into one of three verdicts.",
    "as_rule_title": "How the audit rule was set",
    "as_rule": "The cut-offs of the rule were fitted on {n} known cases, so its record on them is a fit and not a test. On those cases the audit found {hit} of {n_shortcut} planted shortcuts and raised {fa} false alarms in {n_genuine} genuine cases.",
    "as_valid_title": "What validated means",
    "as_valid": "Validated means that no large shortcut is visible. It does not prove that there is none.",
    "as_limits_title": "Limits",
    "as_missing": "The audit records could not be read. {why}",
    # ---- empty and error screens
    "err_unreachable_title": "Cannot reach the service",
    "err_unreachable": "Cannot reach the FleetState service at {url}. Retrying.",
    "err_bad_title": "The service answered with something unreadable",
    "err_bad": "The FleetState service at {url} answered with something this page cannot read.",
    "err_retry": "Retry",
    "err_not_found_title": "No such aircraft",
    "err_not_found": "There is no aircraft {aircraft} in the fleet.",
    "err_back": "Back to the fleet",
    "err_report": "This report could not be read.",
    "err_page": "This page could not be shown. Retry, or open another screen.",
    # ---- the limits (shown in the About sheet and on the Assurance screen; each line has its source in docs/webui_copy.md)
    "limit_research": "FleetState is decision support from a research model. It is not an airworthiness determination and not a substitute for inspection.",
    "limit_flag": "A flag means that this flight resembles flights that came before maintenance. It is not a prediction that something will fail.",
    "limit_no_flag": "No flag is not a clearance. On development data the model could not decide for about 37% of flights, and those get no flag.",
    "limit_data": "It was built and checked on public NGAFID flight data, from one flight school and one aircraft type, the Cessna 172S.",
    "limit_holdout_False": "It has not been tested on held-out flights yet.",
    "limit_holdout_True": "It has also been tested on held-out flights.",
    "limit_issue": "The list of possible issue types is weak and often long. On development data its first pick was right for 40 to 45 in 100 flights that came before maintenance, and the list held 9 of 19 types on average.",
    "limit_draft": "The ATA chapter and the expected sensors of each issue type are drafts. They were drafted from general knowledge and have not been validated.",
    "limit_audit": "The explanation check uses audit numbers measured on four development models, not on the model that scored the flight.",
    "limit_seed": "The model was trained once, with one random seed. There is no spread across seeds.",
    "limit_ntsb": "NTSB counts are context only. They count events of a system, not events of a fault.",
}

LIMITS = ["limit_research", "limit_flag", "limit_no_flag", "limit_data", "limit_holdout", "limit_issue", "limit_draft", "limit_audit", "limit_seed", "limit_ntsb"]

# The names of the sensors. The 23 channel names are column names of the Garmin G1000 datalog format (configs/channels_ngafid.yaml); the words below are the usual reading of
# those names (E1 = engine 1, CHT = cylinder head temperature, EGT = exhaust gas temperature, FFlow = fuel flow, OilP / OilT = oil pressure / temperature, FQty = fuel quantity,
# OAT = outside air temperature, IAS = indicated airspeed, VSpd = vertical speed, NormAc = normal acceleration, AltMSL = altitude above mean sea level). They were not checked
# against a Garmin document. A name that is not in this table is shown as it is (see display_name).
CHANNEL_NAMES = {
    "volt1": "Voltage 1", "volt2": "Voltage 2", "amp1": "Current 1", "amp2": "Current 2",
    "FQtyL": "Fuel quantity, left", "FQtyR": "Fuel quantity, right",
    "E1 FFlow": "Engine 1 fuel flow", "E1 OilT": "Engine 1 oil temperature", "E1 OilP": "Engine 1 oil pressure", "E1 RPM": "Engine 1 speed",
    "E1 CHT1": "Engine 1 cylinder 1 head temperature", "E1 CHT2": "Engine 1 cylinder 2 head temperature", "E1 CHT3": "Engine 1 cylinder 3 head temperature",
    "E1 CHT4": "Engine 1 cylinder 4 head temperature",
    "E1 EGT1": "Engine 1 cylinder 1 exhaust gas temperature", "E1 EGT2": "Engine 1 cylinder 2 exhaust gas temperature", "E1 EGT3": "Engine 1 cylinder 3 exhaust gas temperature",
    "E1 EGT4": "Engine 1 cylinder 4 exhaust gas temperature",
    "OAT": "Outside air temperature", "IAS": "Indicated airspeed", "VSpd": "Vertical speed", "NormAc": "Normal acceleration", "AltMSL": "Altitude above sea level",
}
# The names of the flight phases are those of data/phases.py (DEC-77 (h)); the page shows them in words.
PHASE_NAMES = {"taxi": "Taxi", "takeoff": "Takeoff", "climb": "Climb", "cruise": "Cruise", "descent": "Descent", "approach_landing": "Approach and landing"}
# configs/channels_ngafid.yaml writes the unit of a channel as plain letters; the page writes it with its sign.
UNIT_SIGNS = {"degF": "°F", "degC": "°C", "V": "V", "A": "A", "gal": "gal", "gph": "gph", "psi": "psi", "rpm": "rpm", "kt": "kt", "ft/min": "ft/min", "g": "g", "ft": "ft"}

# What the chrome of the page needs in JavaScript (the page puts these in with textContent; it has no sentence of its own).
UI_KEYS = ("app_name", "nav_fleet", "nav_aircraft", "nav_assurance", "updated", "updates_announce", "about_link", "about_title", "about_intro", "close", "engineering_link",
           "loading", "show_numbers", "err_unreachable_title", "err_unreachable", "err_bad_title", "err_retry", "err_not_found_title", "err_back", "err_page", "sensor_hover",
           "sensor_hover_nophase", "as_limits_title")


def text(key: str, **values) -> str:
    """A sentence of the table, filled. A key that is not in the table, or a value that is missing, is an error here and not a gap on the page."""
    return COPY[key].format(**values)


def limits() -> list[str]:
    """The limits, in order; the line about the held-out flights follows HOLDOUT_EVALUATED."""
    return [COPY[f"limit_holdout_{HOLDOUT_EVALUATED}"] if k == "limit_holdout" else COPY[k] for k in LIMITS]


def holdout_sentence(prefix: str = "sure") -> str:
    return COPY[f"{prefix}_holdout_{HOLDOUT_EVALUATED}"]


def display_name(channel: str) -> str | None:
    """The readable name of a sensor, or None where the name is not in the table (the page then shows the raw name only)."""
    return CHANNEL_NAMES.get(channel)


def ui() -> dict:
    """The strings that the chrome of the page needs, and the limits (the About sheet is on every screen)."""
    return {**{k: COPY[k] for k in UI_KEYS}, "limits": limits()}
