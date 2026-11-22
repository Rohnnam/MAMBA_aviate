"""P10.9 (DEC-78): the data layer of the dashboard. No Streamlit here, no model, no torch, no free text.

Everything the three pages show is made here from three sources and nothing else:
  the API          GET /v1/fleet, GET /v1/aircraft/{id}/state, GET /v1/aircraft/{id}/reports   (ApiClient)
  the flight logs  <FLEETSTATE_LOGS>/<aircraft_id>/<flight_id>.npz, read only, for the sensor plot   (read_flight_log)
  the results      <FLEETSTATE_ROOT>/docs/results/P8_clean.json and R8_1.json, grounding/issue_map.yaml, for the audit page   (load_audit)
Text is a fixed string (TEXT) or a field copied from a report or a file (R17). No POH text is shown, only the section name that a report carries (R18).
The charts are Vega-Lite specs (plain dicts), so a test can read them without a browser and Streamlit draws them with st.vega_lite_chart.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
API_ENV, LOGS_ENV, ROOT_ENV = "FLEETSTATE_API", "FLEETSTATE_LOGS", "FLEETSTATE_ROOT"
DEFAULT_API = "http://127.0.0.1:8000"
CLEAN, CLEAN_SCHEMA = "docs/results/P8_clean.json", "p8_clean/1"
R81, R81_SCHEMA = "docs/results/R8_1.json", "p8_r81/1"
ISSUE_MAP, CHANNELS_YAML = "grounding/issue_map.yaml", "configs/channels_ngafid.yaml"
PAGE = 1000  # the largest page of GET .../reports
STATUSES = ("VALIDATED", "CONTEXT-DRIVEN", "INCONCLUSIVE")  # = audit.status (a test compares them)
GROUPS = ("monitoring", "mixed", "operational")
PHASE_ORDER = ("taxi", "takeoff", "climb", "cruise", "descent", "approach_landing")  # = data.phases.PHASES in lower case (a test compares them)
# Palette slots 1 to 6 of the reference palette of the dataviz skill; checked with its validator (3 slots on all pairs, 6 on adjacent pairs): all gates PASS.
# The contrast of three of the colours against the page is below 3:1, so every chart has a table under it and a legend (relief rule).
STATUS_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
STATUS_SHAPES = ("circle", "square", "diamond")
PHASE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
INK = "#52514e"
BAR_COLOR = "#2a78d6"
MAX_PLOT_CHANNELS = 6
PLOT_BUCKETS = 1200  # per channel: the minimum and the maximum of each bucket are kept, so a spike is never averaged away
VEGA = "https://vega.github.io/schema/vega-lite/v5.json"
# The look of every chart (P10.G, DEC-81): light grid, ink text, no frame, legends above the plot (so every plot is as wide as the others).
VEGA_CONFIG = {"view": {"stroke": None},
               "axis": {"labelColor": INK, "titleColor": INK, "gridColor": "#e3e7ee", "domainColor": "#b8c0cc", "tickColor": "#b8c0cc", "labelFontSize": 11, "titleFontSize": 11,
                        "titleFontWeight": "normal", "titlePadding": 8},
               "legend": {"labelColor": INK, "titleColor": INK, "labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": "normal", "orient": "top", "direction": "horizontal"}}

TEXT = {
    "api_down": "The API at {url} cannot be reached ({why}). The dashboard shows nothing until it answers.",
    "api_bad": "The API at {url} answered with something this page cannot read ({why}).",
    "no_aircraft": "The fleet is empty: no aircraft has uploaded a flight yet.",
    "no_reports": "This aircraft has no report yet.",
    "no_report_yet": "no report yet",
    "no_log": "There is no flight log for this flight in {where}, so there is no sensor plot. The service writes the log when a flight finishes; the dashboard needs the same logs folder.",
    "bad_log": "The flight log of this flight cannot be read ({why}).",
    "not_computed": "not computed",
    "none": "none",
    "no_attribution": "This report has no attribution shares.",
    "env_none": "No envelope violation was found.",
    "env_off": "The envelope check is not configured, so this report says nothing about the limits.",
    "no_grounding": "This report has no grounding (no flag is raised, or the issue-class set is empty).",
    "ntsb_note": "The NTSB count is context for the flag, not evidence for it. It counts events of the system, not events of this fault.",
    "order_note": "The x axis is the order in which the reports were made; a report carries no flight date.",
    "gap_note": "Values that are missing in the log are not drawn: the line has a gap there.",
    "decimated_note": "Long flights are drawn with the smallest and the largest value of each stretch, so spikes stay visible.",
    "audit_in_sample": "The thresholds that give these verdicts were fitted on the 7 instances of this table (in sample).",
    "audit_reading": "A VALIDATED verdict means that no large shortcut is visible; it is not a proof that there is none.",
    "audit_fold_note": "The four folds are four models with different representation spaces; the counts are counts of folds, not replications.",
    "audit_class_note": "Each cell is the verdict of the class audit of that class in that fold. The step of Table P8-A and the numbers of each audit that was run are in the first two tables below; the reason for each audit that was not run is in the third.",
    "results_missing": "A results file is not available ({why}). The audit page needs the files of docs/results in the repository.",
    "api_note": "Data: the API at {url}. Flight logs: {logs}. Results files: {root}.",
}


class DashError(Exception):
    """A readable reason that a page cannot show something. Its text is shown as it is."""


class ApiError(DashError):
    pass


class ResultsError(DashError):
    pass


def env_root() -> Path:
    return Path(os.environ.get(ROOT_ENV) or ROOT)


def env_logs(root=None) -> Path:
    return Path(os.environ.get(LOGS_ENV) or (Path(root or env_root()) / "state" / "flight_logs"))


# ---------------------------------------------------------------------------------------------- the API
class ApiClient:
    """Reads the service. `client` is an httpx.Client (or a Starlette TestClient); without one a client for `base_url` is made."""

    def __init__(self, base_url=None, client=None, timeout=10.0):
        self.base_url = (base_url or os.environ.get(API_ENV) or DEFAULT_API).rstrip("/")
        if client is None:
            import httpx

            client = httpx.Client(base_url=self.base_url, timeout=timeout)
        self._c = client

    def _get(self, path, params=None):
        try:
            r = self._c.get(path, params=params)
        except Exception as e:  # httpx.HTTPError, OSError, a TestClient transport error: all mean "not answering"
            raise ApiError(TEXT["api_down"].format(url=self.base_url, why=type(e).__name__)) from None
        if r.status_code != 200:
            raise ApiError(TEXT["api_bad"].format(url=self.base_url, why=f"GET {path} gave HTTP {r.status_code}"))
        try:
            d = r.json()
        except ValueError:
            raise ApiError(TEXT["api_bad"].format(url=self.base_url, why=f"GET {path} gave no JSON")) from None
        if not isinstance(d, dict):
            raise ApiError(TEXT["api_bad"].format(url=self.base_url, why=f"GET {path} gave no JSON object"))
        return d

    def health(self):
        try:
            r = self._c.get("/v1/health")
        except Exception as e:
            raise ApiError(TEXT["api_down"].format(url=self.base_url, why=type(e).__name__)) from None
        try:
            d = r.json()
        except ValueError:
            raise ApiError(TEXT["api_bad"].format(url=self.base_url, why="GET /v1/health gave no JSON")) from None
        if not isinstance(d, dict):
            raise ApiError(TEXT["api_bad"].format(url=self.base_url, why="GET /v1/health gave no JSON object"))
        return {"http_status": r.status_code, **d}  # 503 with status "degraded" is an answer too

    def fleet(self):
        d = self._get("/v1/fleet")
        rows = d.get("aircraft")
        if not isinstance(rows, list):
            raise ApiError(TEXT["api_bad"].format(url=self.base_url, why="GET /v1/fleet has no list `aircraft`"))
        return rows

    def state(self, aircraft_id):
        return self._get(f"/v1/aircraft/{quote(str(aircraft_id), safe='')}/state")

    def reports(self, aircraft_id):
        """All reports of the aircraft, the oldest first (page after page)."""
        out, offset = [], 0
        while True:
            d = self._get(f"/v1/aircraft/{quote(str(aircraft_id), safe='')}/reports", {"limit": PAGE, "offset": offset, "newest_first": "false"})
            rows, n = d.get("reports"), d.get("n_reports")
            if not isinstance(rows, list) or not isinstance(n, int):
                raise ApiError(TEXT["api_bad"].format(url=self.base_url, why="GET .../reports has no `reports` and `n_reports`"))
            out += rows
            offset += len(rows)
            if not rows or len(out) >= n:
                return out


def default_client() -> ApiClient:
    """The client the pages use. A test replaces this function."""
    return ApiClient()


# ---------------------------------------------------------------------------------------------- fleet page
def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def fleet_rows(fleet):
    """Rows of the fleet table (CONTEXT 11.5): aircraft, latest score, status, last flight; plus the counts that the API gives. A missing value stays None."""
    rows = []
    for a in fleet:
        mv = a.get("model_version")
        rows.append({
            "Aircraft": a.get("aircraft_id"), "Latest score": _r(a.get("maintenance_score")), "Status": a.get("validity_status") or TEXT["no_report_yet"],
            "Flag raised": a.get("flag_raised"), "Last flight": a.get("last_flight_id"), "Last report at": a.get("last_report_at"),
            "Reports": a.get("n_flights"), "Stream running": a.get("live_flight_id"), "Last maintenance": a.get("last_maintenance_time"),
            "Model": None if not mv else str(mv)[:12],
        })
    return rows


def status_counts(fleet):
    """{status: number of aircraft whose latest report has it}; aircraft without a report are counted under None."""
    out = {s: 0 for s in STATUSES}
    out[None] = 0
    for a in fleet:
        s = a.get("validity_status")
        out[s if s in STATUSES else None] += 1
    return out


# ---------------------------------------------------------------------------------------------- aircraft page
def state_rows(state):
    """The state strip: counts from GET .../state (no tensors)."""
    live = state.get("live")
    return [
        ("Reports", state.get("n_flights")), ("Last flight", state.get("last_flight_id")),
        ("Stream running", None if not live else f"{live.get('flight_id')} (row {live.get('step_count')})"),
        ("Embeddings kept", None if state.get("n_embeddings") is None else f"{state.get('n_embeddings')} of {state.get('embed_fifo')}"),
        ("Maintenance events", state.get("n_maintenance")), ("Last maintenance", state.get("last_maintenance_time")),
    ]


def timeline_rows(reports):
    """One row per report, in the order of the list: n (1 to N), flight, score, status, flag, size of the issue-class set."""
    rows = []
    for i, r in enumerate(reports, 1):
        try:
            rows.append({"n": i, "flight_id": r["flight_id"], "score": _r(r["maintenance_score"]), "status": r["validity_status"],
                         "flag": bool(r["binary_flag"]["value"]), "n_issue_classes": len(r["issue_class_set"])})
        except (KeyError, TypeError) as e:
            raise ApiError(TEXT["api_bad"].format(url="the API", why=f"report {i} lacks {e}")) from None
    return rows


def timeline_table(rows):
    """The table under the timeline: status per flight."""
    return [{"Report": r["n"], "Flight": r["flight_id"], "Score": r["score"], "Status": r["status"], "Flag raised": r["flag"], "Issue classes in the set": r["n_issue_classes"]} for r in rows]


def _scale(domain, rng):
    return {"domain": list(domain), "range": list(rng)}


def timeline_spec(rows):
    """Score against report number; colour and shape by status (so a status is never told by colour alone)."""
    return {
        "$schema": VEGA, "config": VEGA_CONFIG, "width": "container", "height": 260, "data": {"values": rows},
        "encoding": {"x": {"field": "n", "type": "quantitative", "title": "Report number", "axis": {"tickMinStep": 1, "format": "d", "grid": False}},
                     "y": {"field": "score", "type": "quantitative", "title": "Maintenance score", "scale": {"domain": [0, 1]}}},
        "layer": [
            {"mark": {"type": "line", "strokeWidth": 2, "color": INK}},
            {"mark": {"type": "point", "filled": True, "size": 110, "opacity": 1},
             "encoding": {"color": {"field": "status", "type": "nominal", "scale": _scale(STATUSES, STATUS_COLORS), "legend": {"title": "Validity status"}},
                          "shape": {"field": "status", "type": "nominal", "scale": _scale(STATUSES, STATUS_SHAPES), "legend": {"title": "Validity status"}},
                          "tooltip": [{"field": "n", "title": "Report"}, {"field": "flight_id", "title": "Flight"}, {"field": "score", "title": "Score"},
                                      {"field": "status", "title": "Status"}, {"field": "flag", "title": "Flag raised"}]}},
        ],
    }


def find_report(reports, flight_id):
    for r in reports:
        if r.get("flight_id") == flight_id:
            return r
    return None


def attribution_rows(report):
    """[(group, share)] in the fixed order, or None where the report has no shares."""
    a = (report.get("validity_evidence") or {}).get("attribution") or {}
    if any(a.get(g) is None for g in GROUPS):
        return None
    return [{"group": g, "share": _r(a[g])} for g in GROUPS]


def attribution_spec(rows):
    return {
        "$schema": VEGA, "config": VEGA_CONFIG, "width": "container", "height": 170, "data": {"values": rows},
        "encoding": {"y": {"field": "group", "type": "nominal", "sort": list(GROUPS), "title": None, "axis": {"labelLimit": 120}},
                     "x": {"field": "share", "type": "quantitative", "title": "Share of the attribution", "scale": {"domain": [0, 1]}, "axis": {"tickCount": 5, "format": ".1f"}}},
        "layer": [
            {"mark": {"type": "bar", "color": BAR_COLOR, "cornerRadiusEnd": 4, "height": {"band": 0.6}}, "encoding": {"tooltip": [{"field": "group"}, {"field": "share"}]}},
            {"mark": {"type": "text", "align": "left", "dx": 4, "color": INK}, "encoding": {"text": {"field": "share", "type": "quantitative", "format": ".3f"}}},
        ],
    }


def top_channels(report):
    return list(((report.get("validity_evidence") or {}).get("attribution") or {}).get("top_channels") or [])


def evidence_rows(report):
    """The numbers of the class audit that stand behind the status, as the report gives them (None = not computed)."""
    ca = (report.get("validity_evidence") or {}).get("class_audit") or {}
    pre = ca.get("preconditions") or {}
    return [("Excess-overlap z", _r(ca.get("excess_overlap_z"))), ("R_eff", _r(pre.get("r_eff"))), ("Loudness ratio", _r(pre.get("loudness_ratio"))),
            ("Preconditions met", pre.get("met")), ("Matched-pair drop", _r(ca.get("matched_pair_delta")))]


def envelope_view(report):
    """('off', []) if the check is not configured, ('none', []) if no violation, ('some', rows) otherwise."""
    ev = report.get("envelope_violations")
    if ev == "not configured":
        return "off", []
    if not ev:
        return "none", []
    return "some", [{"Channel": e.get("channel"), "Value": _r(e.get("value")), "Limit": e.get("limit"), "Source": e.get("source")} for e in ev]


def grounding_rows(report):
    """None where the report has no grounding, else (label, value) pairs; the NTSB count is labelled as in the report text."""
    g = report.get("grounding")
    if not g:
        return None
    m = g.get("attribution_matches_expected")
    rows = [("Flagged class (first of the set)", (report.get("issue_class_set") or [None])[0]), ("ATA chapter", g.get("ata_chapter")), ("POH section", g.get("poh_section")),
            ("Expected channels", ", ".join(g.get("expected_channels") or []) or None),
            ("Top attributed channels agree with the expected ones", None if m is None else ("yes" if m else "no"))]
    if "ntsb_precedent_count" in g:
        rows.append(("NTSB system-node count (context)", g["ntsb_precedent_count"]))
    return rows


LONG_GROUNDING = ("Expected channels",)  # a list of channel names is longer than a table cell: the page writes it as a line under the table (P10.H, DEC-82)


def split_long(pairs, long=LONG_GROUNDING):
    """(short, long): the (label, value) pairs that fit a table cell, and the ones (named in `long`) that the page writes as text lines under the table. Order kept."""
    pairs = list(pairs)
    return [p for p in pairs if p[0] not in long], [p for p in pairs if p[0] in long]


def phase_rows(report):
    return [{"Phase": p.get("phase"), "Start (s)": _r(p.get("start_s"), 1), "End (s)": _r(p.get("end_s"), 1)} for p in report.get("phases") or []]


# ---------------------------------------------------------------------------------------------- sensor plot
def read_flight_log(logs_dir, aircraft_id, flight_id):
    """(x, channels, meta) of the log, or None if there is no file. DashError if the file cannot be read or the ids are not usable."""
    from serve import flightlog

    try:
        p = flightlog.log_path(logs_dir, aircraft_id, flight_id)
    except Exception as e:
        raise DashError(TEXT["bad_log"].format(why=str(e))) from None
    if not p.is_file():
        return None
    try:
        return flightlog.read_log(p)
    except Exception as e:
        raise DashError(TEXT["bad_log"].format(why=f"{type(e).__name__}: {e}")) from None


def decimate_minmax(y, n_buckets=PLOT_BUCKETS):
    """Indices (sorted) of the points to draw: all finite points when there are at most 2 * n_buckets of them, else the smallest and the largest finite value of each bucket."""
    y = np.asarray(y, dtype=np.float64)
    fin = np.isfinite(y)
    if int(fin.sum()) <= 2 * n_buckets:
        return np.flatnonzero(fin)
    edges = np.linspace(0, y.shape[0], n_buckets + 1).astype(np.int64)
    keep = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = np.flatnonzero(fin[a:b])
        if seg.size == 0:
            continue
        v = y[a:b][seg]
        keep.append(a + seg[int(np.argmin(v))])
        keep.append(a + seg[int(np.argmax(v))])
    return np.unique(np.asarray(keep, dtype=np.int64))


def default_channels(report, log_channels):
    """The channels drawn first: the top attributed channels of the report that the log has (at most MAX_PLOT_CHANNELS), else the first three of the log."""
    pick = [c for c in top_channels(report) if c in log_channels][:MAX_PLOT_CHANNELS]
    return pick or list(log_channels[:3])


def channel_groups(root=None):
    """{channel: group} from configs/channels_ngafid.yaml, or {} if the file is not there."""
    p = Path(root or env_root()) / CHANNELS_YAML
    if not p.is_file():
        return {}
    import yaml

    return {c["name"]: c["group"] for c in yaml.safe_load(p.read_text(encoding="utf-8"))["channels"]}


def sensor_series(x, channels, channel, hz=1.0):
    """(points, n_missing) of one channel: [{"t": seconds, "value": v, "seg": k}], decimated; the time of row i is i / hz.
    `seg` counts the stretches of the line: it goes up by one where the log has a missing value between two drawn points, so the line breaks there."""
    j = list(channels).index(channel)
    col = np.asarray(x[:, j], dtype=np.float64)
    idx = decimate_minmax(col)
    gone = np.cumsum(~np.isfinite(col))  # missing values up to and including each row
    seg = np.concatenate([[0], np.cumsum(gone[idx[1:]] - gone[idx[:-1]] > 0)]).astype(int) if idx.size else np.zeros(0, dtype=int)
    pts = [{"t": round(float(i) / hz, 3), "value": float(col[i]), "seg": int(k)} for i, k in zip(idx, seg)]
    return pts, int(gone[-1]) if col.size else 0


def sensor_spec(channel, points, bands, t_max, show_legend):
    """One chart per channel: the line over the phase bands. The y axis of each channel is its own (no second axis); the colour of a band is its phase (fixed colours)."""
    xs = {"field": "t", "type": "quantitative", "title": "Time since the start of the flight (s)", "scale": {"domain": [0, t_max], "nice": False}}
    band_x = {"field": "start_s", "type": "quantitative", "scale": {"domain": [0, t_max], "nice": False}}
    return {
        "$schema": VEGA, "config": VEGA_CONFIG, "width": "container", "height": 170, "datasets": {"bands": bands, "series": points},
        "layer": [
            {"data": {"name": "bands"}, "mark": {"type": "rect", "opacity": 0.18},
             "encoding": {"x": band_x, "x2": {"field": "end_s"},
                          "color": {"field": "phase", "type": "nominal", "scale": _scale(PHASE_ORDER, PHASE_COLORS), "legend": {"title": "Phase"} if show_legend else None},
                          "tooltip": [{"field": "phase", "title": "Phase"}, {"field": "start_s", "title": "Start (s)"}, {"field": "end_s", "title": "End (s)"}]}},
            {"data": {"name": "series"}, "mark": {"type": "line", "strokeWidth": 1.5, "color": INK, "clip": True},
             "encoding": {"x": xs, "y": {"field": "value", "type": "quantitative", "title": channel, "scale": {"zero": False}}, "detail": {"field": "seg", "type": "nominal"}}},
        ],
    }


def sensor_charts(x, channels, selected, phases, hz=1.0):
    """[(channel, spec, n_missing)] for the selected channels (at most MAX_PLOT_CHANNELS), in the order selected."""
    bands = [{"phase": p["phase"], "start_s": float(p["start_s"]), "end_s": float(p["end_s"])} for p in phases]
    t_max = max([float(x.shape[0] - 1) / hz] + [b["end_s"] for b in bands])
    out = []
    for k, c in enumerate(list(selected)[:MAX_PLOT_CHANNELS]):
        pts, miss = sensor_series(x, channels, c, hz)
        out.append((c, sensor_spec(c, pts, bands, t_max, show_legend=(k == 0)), miss))
    return out


# ---------------------------------------------------------------------------------------------- audit page
def _load_json(root, rel, schema):
    p = Path(root) / rel
    if not p.is_file():
        raise ResultsError(TEXT["results_missing"].format(why=f"{rel} is not in {root}"))
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        raise ResultsError(TEXT["results_missing"].format(why=f"{rel} is not valid JSON")) from None
    if not isinstance(d, dict) or d.get("schema") != schema:
        raise ResultsError(TEXT["results_missing"].format(why=f"{rel} does not have the schema {schema}"))
    return d


def class_names(root):
    """[name of class 1, ..., name of class 19] from grounding/issue_map.yaml; [] if the file is not there."""
    p = Path(root) / ISSUE_MAP
    if not p.is_file():
        return []
    import yaml

    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    return [e["class"] for e in d["entries"]]


def load_audit(root=None):
    """{'clean': P8_clean.json, 'r81': R8_1.json, 'names': [...]}; ResultsError if a file is missing or has another schema."""
    root = Path(root or env_root())
    return {"clean": _load_json(root, CLEAN, CLEAN_SCHEMA), "r81": _load_json(root, R81, R81_SCHEMA), "names": class_names(root)}


def class_name(names, k):
    return names[k - 1] if isinstance(k, int) and 1 <= k <= len(names) else f"class {k}"


def _audit_numbers(e):
    st = e.get("stats") or {}
    m = e.get("m") or {}
    return {"z": _r(st.get("z")), "R_eff": _r(st.get("r_eff")), "Loudness ratio": _r(st.get("loudness")), "Matched-pair drop": _r(st.get("mp_drop")), "Median m": _r(m.get("median"))}


def binary_task_rows(clean):
    """The binary-task class audit of each fold (the one that gives the status of every flight, D22)."""
    rows = []
    for f in clean["folds"]:
        b = f["binary_task"]
        rows.append({"Fold": f["fold"], "Validity status": b.get("status"), "Step": b.get("step"), "Class audit": b.get("class_audit"), **_audit_numbers(b),
                     "Before flights": b.get("n_before"), "After flights": b.get("n_after"), "Note": b.get("reason")})
    return rows


def class_cells(clean, names, short=False):
    """One row per issue class: its name, in how many folds it was audited, and its verdict in each fold ('not audited' where the audit was not run).
    `short`: the cell holds the verdict only (a fold column is then narrow enough for a table at 1440 px); the step and the class audit are in class_stat_rows, the reason in not_run_rows."""
    folds = clean["folds"]
    ks = sorted({c["class"] for f in folds for c in f["classes"]})
    rows = []
    for k in ks:
        row = {"Class": k, "Name": class_name(names, k), "Folds audited": 0}
        for f in folds:
            c = next((c for c in f["classes"] if c["class"] == k), None)
            if c is None:
                cell = "absent"
            elif not c.get("audited"):
                cell = "not audited" if short else f"not audited (step {c.get('step')})"
            else:
                row["Folds audited"] += 1
                cell = str(c.get("status")) if short else f"{c.get('status')} (step {c.get('step')}, class audit {c.get('class_audit')})"
            row[f"Fold {f['fold']}"] = cell
        rows.append(row)
    return rows


def class_stat_rows(clean, names):
    """One row per class audit that was run (fold, class), with its numbers."""
    rows = []
    for f in clean["folds"]:
        for c in f["classes"]:
            if c.get("audited"):
                rows.append({"Fold": f["fold"], "Class": c["class"], "Name": class_name(names, c["class"]), "Validity status": c.get("status"), "Step": c.get("step"),
                             "Class audit": c.get("class_audit"), **_audit_numbers(c), "Before flights": c.get("n_before")})
    return rows


def not_run_rows(clean, names):
    """The class audits that were not run, with the reason that the file gives."""
    rows = []
    for f in clean["folds"]:
        for c in f["classes"]:
            if not c.get("audited"):
                rows.append({"Fold": f["fold"], "Class": c["class"], "Name": class_name(names, c["class"]), "Reason": c.get("reason")})
    return rows


def flight_status_rows(clean):
    """The count of DEV flights per status: overall and per fold (the record of the clean audit)."""
    sc = clean.get("status_counts") or {}
    rows = []
    if "all" in sc:
        rows.append({"Group": "all", **{s: sc["all"].get(s) for s in STATUSES}, "Flights": sc["all"].get("n")})
    for k, v in sorted((sc.get("by_fold") or {}).items(), key=lambda kv: int(kv[0])):
        rows.append({"Group": f"fold {k}", **{s: v.get(s) for s in STATUSES}, "Flights": v.get("n")})
    return rows


def pooled_row(clean):
    p = clean.get("pooled")
    if not p:
        return None
    st = p.get("stats") or {}
    return {"Validity status": p.get("status"), "Step": p.get("step"), "Class audit": p.get("class_audit"), "z": _r(st.get("z")), "R_eff": _r(st.get("r_eff")),
            "Loudness ratio": _r(st.get("loudness")), "Matched-pair drop": _r(st.get("mp_drop")), "Note": p.get("note")}


def confusion_view(r81, which="widened"):
    """The induced-failure record of one calibration: the confusion matrix (expected x verdict), the instances, the two rates as 'k of n', the thresholds."""
    b = r81[which]
    conf = b["confusion"]
    matrix = [{"Expected": e, **{v: conf[e].get(v) for v in STATUSES}} for e in conf]
    inst = [{"Instance": i.get("id"), "Expected": i.get("expected"), "Verdict": i.get("verdict"), "Step": i.get("step"), "z": _r(i.get("z"), 1), "R_eff": _r(i.get("r_eff"), 2),
             "Loudness ratio": _r(i.get("loudness"), 3), "Matched-pair drop": _r(i.get("mp_drop")), "m": _r(i.get("m"), 3)} for i in b["instances"]]
    s, g = b["shortcut"], b["genuine"]
    return {
        "label": b.get("label"), "calibrated": b.get("calibrated"), "selected": dict(b.get("selected") or {}), "score": b.get("score"), "n_combinations": b.get("n_combinations"),
        "n_tied": (b.get("arbitrariness") or {}).get("n_tied"), "matrix": matrix, "instances": inst, "excluded": list(b.get("excluded") or []),
        "recall": f"{s['hit']} of {s['n']}", "recall_abstained": s["abstained"], "recall_missed": s["called_validated"],
        "false_alarms": f"{g['false_alarm']} of {g['n']}", "false_alarm_abstained": g["abstained"], "genuine_called_validated": g["called_validated"],
    }
