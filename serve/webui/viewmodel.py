"""P10.H (DEC-83): view models. Pure functions: reports, states, the fleet and the audit records in; the exact data of a screen out (the plain sentences already filled in).

No HTTP, no FastAPI, no files here (app.py reads them). Every sentence comes from serve/webui/copy.py (R17); a value that is missing becomes a stated "not available" and
never the word None or nan. The "primary" part of a view model holds no statistic; the numbers of the audit are under `technical` only.
"""
from __future__ import annotations

import re
from datetime import datetime
from urllib.parse import quote

import numpy as np

from serve import dashdata as dd
from serve.webui import copy as C

STATE_ORDER = ("attention", "caution", "no_flag", "awaiting", "broken")  # the order of the cards on the fleet screen
SHAPES = {"attention": "triangle", "caution": "diamond", "no_flag": "circle", "awaiting": "dash", "broken": "dash"}  # a state is never colour alone
GROUPS = dd.GROUPS  # monitoring, mixed, operational
HISTORY_DOTS = 12  # the dots of the small history on a fleet card
TOP_SENSORS = 3
READ_ERRORS = (KeyError, TypeError, ValueError, AttributeError, IndexError)


class NotFound(Exception):
    """An aircraft or a flight that is not there."""


# ---------------------------------------------------------------------------------------------- small formats
def na():
    return C.COPY["not_available"]


def fmt_score(x):
    return na() if x is None or not _finite(x) else f"{float(x):.2f}"


def fmt_int(n):
    return na() if n is None else f"{int(n):,}"


def fmt_pct(x):
    return na() if x is None or not _finite(x) else f"{float(x) * 100:.0f}%"


def _finite(x):
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def fmt_num(v):
    """A sensor value: three significant figures or so, thousands separators. (static/app.js has the same rule.)"""
    if v is None or not _finite(v):
        return na()
    a = abs(float(v))
    return f"{float(v):,.0f}" if a >= 100 else f"{float(v):.1f}" if a >= 10 else f"{float(v):.2f}"


def unit_sign(unit):
    return C.UNIT_SIGNS.get(unit, unit) if unit else ""


def with_unit(v, unit):
    s = fmt_num(v)
    u = unit_sign(unit)
    return f"{s} {u}" if u and s != na() else s


def fmt_time(seconds):
    s = int(round(float(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def fmt_date(iso):
    """'12 Nov 2026' from an ISO time; a time that cannot be read is shown as it was given."""
    if not iso:
        return na()
    try:
        d = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return str(iso)
    return f"{d.day} {d:%b %Y}"


def cap(s):
    s = str(s)
    return s[:1].upper() + s[1:]


def lower_first(s):
    return s[:1].lower() + s[1:]


def href(aircraft_id, flight_id=None):
    base = f"#/aircraft/{quote(str(aircraft_id), safe='')}"
    return base if flight_id is None else f"{base}/{quote(str(flight_id), safe='')}"


def phase_name(p):
    return C.PHASE_NAMES.get(p) or cap(str(p).replace("_", " "))


# ---------------------------------------------------------------------------------------------- the four states (DEC-83 (d))
def state_code(flag_raised, status, has_report=True):
    """No report: awaiting. Flag not raised: no flag, whatever the status says (the status of a flag is meaningful for a flagged flight, DEC-65 (l) 7).
    Flag raised and VALIDATED: attention. Flag raised and CONTEXT-DRIVEN or INCONCLUSIVE (or anything else): caution."""
    if not has_report:
        return "awaiting"
    if flag_raised is not True:
        return "no_flag"
    return "attention" if status == "VALIDATED" else "caution"


def state_view(code, status=None):
    if code == "attention":
        label, sub = C.COPY["state_attention"], C.COPY["state_attention_sub"]
    elif code == "caution":
        label = C.COPY["state_caution"]
        sub = C.COPY["state_caution_context"] if status == "CONTEXT-DRIVEN" else C.COPY["state_caution_inconclusive"]
    elif code == "no_flag":
        label, sub = C.COPY["state_no_flag"], C.COPY["state_no_flag_sub"]
    elif code == "broken":
        label, sub = C.COPY["state_broken"], C.COPY["state_broken_sub"]
    else:
        code, label, sub = "awaiting", C.COPY["state_awaiting"], C.COPY["state_awaiting_sub"]
    return {"code": code, "label": label, "sub": sub, "shape": SHAPES[code]}


def report_state(report):
    """The state of one report (a dict as the service gives it)."""
    return state_code(bool(report["binary_flag"]["value"]), report.get("validity_status"))


# ---------------------------------------------------------------------------------------------- screen 1: the fleet
def _history(reports):
    """The small history of a card: the last dots, oldest first. A report that cannot be read is left out."""
    pts = []
    for r in reports or []:
        try:
            code = report_state(r)
            pts.append({"flight_id": str(r["flight_id"]), "score": float(r["maintenance_score"]), "score_text": fmt_score(r["maintenance_score"]),
                        "state": code, "shape": SHAPES[code]})
        except READ_ERRORS:
            continue
    return pts


def history_label(pts):
    if not pts:
        return None
    if len(pts) == 1:
        return C.text("card_history_one", score=pts[0]["score_text"])
    shown = pts[-HISTORY_DOTS:]
    return C.text("card_history_many", n=len(shown), scores=", ".join(p["score_text"] for p in shown), latest=shown[-1]["score_text"])


def card_view(row, reports=None):
    aid = str(row["aircraft_id"])
    n = int(row.get("n_flights") or 0)
    has = row.get("last_flight_id") is not None and row.get("validity_status") is not None
    code = state_code(row.get("flag_raised"), row.get("validity_status"), has_report=has)
    pts = _history(reports)[-HISTORY_DOTS:]
    flight = row.get("last_flight_id")
    score = row.get("maintenance_score")
    return {
        "id": aid, "href": href(aid), "state": state_view(code, row.get("validity_status")),
        "meta": C.text("card_flights_one" if n == 1 else "card_flights_many", flight=flight, n=fmt_int(n)) if has else C.COPY["card_no_flights"],
        "score": None if not has else score, "score_text": None if not has else C.text("card_score", score=fmt_score(score)),
        "history": pts if len(pts) else None, "history_label": history_label(pts),
        "live": bool(row.get("live_flight_id")), "live_text": C.COPY["card_live"], "live_label": C.COPY["card_live_label"],
        "maintenance": C.text("card_maintenance", date=fmt_date(row["last_maintenance_time"])) if row.get("last_maintenance_time") else C.COPY["card_no_maintenance"],
    }


def broken_card(aircraft_id):
    aid = str(aircraft_id)
    return {"id": aid, "href": href(aid), "state": state_view("broken"), "meta": C.COPY["err_report"], "score": None, "score_text": None, "history": None,
            "history_label": None, "live": False, "live_text": C.COPY["card_live"], "live_label": C.COPY["card_live_label"], "maintenance": C.COPY["card_no_maintenance"]}


def fleet_hero(counts):
    n, a, c, f, w, b = (counts[k] for k in ("total", "attention", "caution", "no_flag", "awaiting", "broken"))
    details = []
    if a:
        hero = C.text("fleet_hero_attention", a=a, n=n)
        if c:
            details.append(C.text("fleet_detail_caution", c=c))
    elif c:
        hero = C.text("fleet_hero_caution", c=c, n=n)
    elif f:
        hero = C.text("fleet_hero_no_flag", f=f)
        details.append(C.COPY["fleet_detail_no_flag"])
    else:
        hero = C.text("fleet_hero_awaiting", w=w + b)
        w = 0
    if w:
        details.append(C.text("fleet_detail_awaiting", w=w))
    if b:
        details.append(C.text("fleet_detail_broken", b=b))
    return hero, " ".join(details) or None


def fleet_view(fleet, histories=None):
    """The fleet screen: one sentence, then one card for each aircraft (needs attention first, then caution, no flag, awaiting; by latest score inside a group)."""
    histories = histories or {}
    cards = []
    for row in fleet or []:
        try:
            cards.append(card_view(row, histories.get(row.get("aircraft_id"))))
        except READ_ERRORS:
            cards.append(broken_card(row.get("aircraft_id") if isinstance(row, dict) else "?"))
    cards.sort(key=lambda c: (STATE_ORDER.index(c["state"]["code"]), -(c["score"] if isinstance(c["score"], (int, float)) else -1.0), c["id"]))
    counts = {k: sum(c["state"]["code"] == k for c in cards) for k in STATE_ORDER}
    counts["total"] = len(cards)
    legend = [{**state_view(k), "count": counts[k]} for k in STATE_ORDER if k != "broken" or counts["broken"]]
    for item in legend:
        item.pop("sub", None)
    view = {"kind": "fleet", "title": C.COPY["fleet_title"], "counts": counts, "legend": legend, "cards": cards, "hero": None, "detail": None, "empty": None}
    if not cards:
        view["empty"] = {"title": C.COPY["fleet_empty_title"], "text": C.COPY["fleet_empty_text"]}
    else:
        view["hero"], view["detail"] = fleet_hero(counts)
    return view


# ---------------------------------------------------------------------------------------------- screen 2: an aircraft
def split_ata(ata):
    """('73', 'Engine Fuel and Control') from '73 Engine Fuel and Control'; a text without a chapter number gives (None, the text)."""
    m = re.match(r"^\s*(\d+)\s+(.+?)\s*$", str(ata))
    return (m.group(1), m.group(2)) if m else (None, str(ata).strip())


def attribution_parts(report):
    """[(group, share)] in the order monitoring, mixed, operational; None where the report has no shares."""
    a = (report.get("validity_evidence") or {}).get("attribution") or {}
    if any(a.get(g) is None for g in GROUPS):
        return None
    return [(g, float(a[g])) for g in GROUPS]


def headline(aircraft_id, report, code, status):
    flight = report["flight_id"]
    if code == "attention":
        s = C.text("ac_head_attention", flight=flight)
        parts = attribution_parts(report)
        if parts:
            g, share = max(parts, key=lambda p: p[1])  # the first of the three on a tie
            s += " " + C.text("ac_head_signal_most" if share >= 0.5 else "ac_head_signal_largest", group=lower_first(C.COPY[f"group_{g}"]))
        return s
    if code == "caution":
        return C.text("ac_head_caution_context" if status == "CONTEXT-DRIVEN" else "ac_head_caution_inconclusive", flight=flight)
    return C.text("ac_head_no_flag", flight=flight)


def _where(report, info, sensors):
    g = report.get("grounding")
    issues = list(report.get("issue_class_set") or [])
    w = {"title": C.COPY["where_title"], "system": None, "no_system": None, "issue": None, "issue_none": None, "sensors": [], "sensors_none": None, "match": None,
         "draft": C.COPY["where_draft"], "weak": C.COPY["where_weak"], "log_message": sensors.get("message") if sensors else None, "units_note": (sensors or {}).get("units")}
    ata = g.get("ata_chapter") if g else None
    if ata:
        chapter, name = split_ata(ata)
        w["system"] = {"label": C.COPY["where_system"], "name": name, "detail": C.text("where_system_ata", chapter=chapter) if chapter else None}
    else:
        w["no_system"] = C.COPY["where_no_system"]
    if issues:
        n = len(issues)
        w["issue"] = {"label": C.COPY["where_issue"], "name": cap(issues[0]), "of": C.text("where_issue_of", n=n) if n > 1 else C.COPY["where_issue_only"],
                      "all_label": C.text("where_issue_all", n=n) if n > 1 else None, "all": [cap(x) for x in issues] if n > 1 else []}
    else:
        w["issue_none"] = C.COPY["where_issue_none"]
    top = list(((report.get("validity_evidence") or {}).get("attribution") or {}).get("top_channels") or [])[:TOP_SENSORS]
    charts = (sensors or {}).get("charts") or {}
    for raw in top:
        ch = info.get(raw) or {}
        w["sensors"].append({"raw": raw, "raw_label": C.text("sensor_raw", raw=raw), "name": C.display_name(raw), "unit": unit_sign(ch.get("unit")), "chart": charts.get(raw),
                             "chart_message": None if raw in charts or not sensors or sensors.get("message") else C.COPY["sensor_not_in_log"]})
    if not top:
        w["sensors_none"] = C.COPY["where_sensors_none"]
    if g is not None:
        m = g.get("attribution_matches_expected")
        w["match"] = C.COPY["where_match_yes"] if m is True else C.COPY["where_match_no"] if m is False else C.COPY["where_match_null"]
    w["sensors_title"] = C.COPY["where_sensors"]
    return w


def _sure(report):
    flag = report["binary_flag"]
    return {"title": C.COPY["sure_title"], "label": C.COPY["sure_score_label"], "score": float(report["maintenance_score"]), "score_text": fmt_score(report["maintenance_score"]),
            "what": C.COPY["sure_score_what"],
            "coverage": C.text("sure_coverage", target=fmt_pct(flag.get("coverage_target")), measured=fmt_pct(flag.get("empirical_coverage"))),
            "holdout": C.holdout_sentence("sure")}


def _trust(report, code, status):
    t = {"title": C.COPY["trust_title"], "icon": "dash", "text": C.COPY["trust_no_flag"], "basis": None, "bar": None, "no_shares": None, "status": status}
    if code == "no_flag":
        return t
    t["basis"] = C.COPY["trust_basis"]
    t["icon"] = "check" if status == "VALIDATED" else "alert"
    t["text"] = C.COPY["trust_validated"] if status == "VALIDATED" else C.COPY["trust_context"] if status == "CONTEXT-DRIVEN" else C.COPY["trust_inconclusive"]
    parts = attribution_parts(report)
    if parts is None:
        t["no_shares"] = C.COPY["trust_no_shares"]
    else:
        segs = [{"key": g, "label": C.COPY[f"group_{g}"], "share": s, "percent": fmt_pct(s)} for g, s in parts]
        t["bar"] = {"title": C.COPY["trust_bar"], "segments": segs, "aria": C.text("trust_bar_aria", parts="; ".join(f"{x['label']} {x['percent']}" for x in segs))}
    return t


def _limits(report, info):
    ev = report.get("envelope_violations")
    out = {"title": C.COPY["env_title"], "state": "off", "text": C.COPY["env_off"], "rows": [], "caution": None}
    if ev == "not configured" or ev is None:
        return out
    if not ev:
        out.update(state="none", text=C.COPY["env_none"])
        return out
    rows = []
    for e in ev:
        raw = str(e["channel"])
        unit = (info.get(raw) or {}).get("unit")
        rows.append({"channel": raw, "text": C.text("env_row", channel=C.display_name(raw) or raw, value=with_unit(e["value"], unit), limit=e["limit"], source=e["source"])})
    out.update(state="some", text=C.COPY["env_some_one"] if len(rows) == 1 else C.text("env_some_many", n=fmt_int(len(rows))), rows=rows, caution=C.COPY["env_caution"])
    return out


def _context(report):
    g = report.get("grounding")
    if not g or g.get("ntsb_precedent_count") is None:
        return None
    n = int(g["ntsb_precedent_count"])
    return {"title": C.COPY["ntsb_title"], "text": C.COPY["ntsb_one"] if n == 1 else C.text("ntsb_many", n=fmt_int(n))}


def _history_view(reports, selected, aircraft_id):
    pts = []
    for i, r in enumerate(reports, 1):
        try:
            code = report_state(r)
            pts.append({"n": i, "flight_id": str(r["flight_id"]), "score": float(r["maintenance_score"]), "score_text": fmt_score(r["maintenance_score"]), "state": code,
                        "state_label": state_view(code, r.get("validity_status"))["label"], "shape": SHAPES[code], "href": href(aircraft_id, r["flight_id"]),
                        "selected": str(r["flight_id"]) == selected})
        except READ_ERRORS:
            continue
    items = "; ".join(C.text("hist_item", flight=p["flight_id"], score=p["score_text"], state=p["state_label"]) for p in pts)
    return {"title": C.COPY["hist_title"], "points": pts, "aria": C.text("hist_aria", items=items) if pts else None, "order": C.COPY["hist_order"],
            "table_head": {"flight": C.COPY["hist_flight"], "score": C.COPY["hist_score"], "state": C.COPY["hist_state"]},
            "numbers_for": C.COPY["show_numbers_history"]}


def _technical(report):
    ca = (report.get("validity_evidence") or {}).get("class_audit") or {}
    pre = ca.get("preconditions") or {}

    def num(v):
        return C.COPY["tech_not_computed"] if v is None or not _finite(v) else f"{float(v):.4g}"

    met = pre.get("met")
    rows = [{"label": C.COPY["tech_z"], "value": num(ca.get("excess_overlap_z"))}, {"label": C.COPY["tech_reff"], "value": num(pre.get("r_eff"))},
            {"label": C.COPY["tech_loud"], "value": num(pre.get("loudness_ratio"))},
            {"label": C.COPY["tech_met"], "value": C.COPY["tech_not_computed"] if met is None else C.COPY["tech_yes"] if met else C.COPY["tech_no"]},
            {"label": C.COPY["tech_drop"], "value": num(ca.get("matched_pair_delta"))}]
    phases = [{"phase": phase_name(p.get("phase")), "start": f"{float(p['start_s']):.0f}", "end": f"{float(p['end_s']):.0f}"} for p in report.get("phases") or []]
    return {"title": C.COPY["tech_title"], "summary_label": C.COPY["tech_summary"], "summary": str(report.get("summary") or ""), "model_label": C.COPY["tech_model"],
            "model": str(report.get("model_version") or "")[:12], "audit_label": C.COPY["tech_audit"], "audit": rows, "phases_label": C.COPY["tech_phases"], "phases": phases,
            "phase_from": C.COPY["tech_from"], "phase_to": C.COPY["tech_to"], "phase_head": C.COPY["sensor_phase"]}


def flight_chips(reports, aircraft_id, selected):
    chips = []
    for r in reversed(reports):  # the newest first
        try:
            code = report_state(r)
            chips.append({"flight_id": str(r["flight_id"]), "score_text": fmt_score(r["maintenance_score"]), "state": code, "shape": SHAPES[code],
                          "href": href(aircraft_id, r["flight_id"]), "selected": str(r["flight_id"]) == selected,
                          "aria": C.text("ac_flight_aria", flight=r["flight_id"], score=fmt_score(r["maintenance_score"]), state=state_view(code, r.get("validity_status"))["label"])})
        except READ_ERRORS:
            chips.append({"flight_id": str(r.get("flight_id", "?")) if isinstance(r, dict) else "?", "score_text": na(), "state": "broken", "shape": SHAPES["broken"],
                          "href": href(aircraft_id, r.get("flight_id", "?")) if isinstance(r, dict) else href(aircraft_id), "selected": False, "aria": C.COPY["err_report"]})
    return chips


def find_report(reports, flight_id):
    if flight_id is None:
        return reports[-1] if reports else None
    r = dd.find_report(reports, flight_id)
    if r is None:
        raise NotFound(flight_id)
    return r


def aircraft_view(aircraft_id, state, reports, flight_id=None, sensors=None, info=None):
    """The aircraft screen. `reports`: all reports of the aircraft, the oldest first. `sensors`: the result of sensor_view, or {"message": ...}, or None.
    A report that cannot be read leaves the rest of the screen as it is: the flight chooser and the history stay, the sections say so."""
    info = info or {}
    state = state or {}
    base = {"kind": "aircraft", "id": str(aircraft_id), "flights_label": C.COPY["ac_flights"], "flights": [], "selected": None, "sections": None, "broken": None, "headline": None,
            "state": state_view("awaiting"), "title": str(aircraft_id), "live": bool(state.get("live")), "live_text": C.COPY["card_live"], "live_label": C.COPY["card_live_label"],
            "maintenance": C.text("card_maintenance", date=fmt_date(state["last_maintenance_time"])) if state.get("last_maintenance_time") else C.COPY["card_no_maintenance"]}
    if not reports:
        base["headline"] = C.text("ac_head_awaiting", aircraft=aircraft_id)
        return base
    r = find_report(reports, flight_id)
    selected = str(r.get("flight_id")) if isinstance(r, dict) else None
    base["selected"] = selected
    base["flights"] = flight_chips(reports, aircraft_id, selected)
    try:
        code = report_state(r)
        status = r.get("validity_status")
        base["state"] = state_view(code, status)
        base["headline"] = headline(aircraft_id, r, code, status)
        base["sections"] = {
            "where": _where(r, info, sensors) if code != "no_flag" else None,
            "sure": _sure(r), "trust": _trust(r, code, status), "limits": _limits(r, info), "context": _context(r) if code != "no_flag" else None,
            "history": _history_view(reports, selected, aircraft_id), "technical": _technical(r),
        }
    except READ_ERRORS:
        base["state"] = state_view("broken")
        base["headline"] = C.COPY["err_report"]
        base["broken"] = C.COPY["err_report"]
        base["sections"] = None
    return base


# ---------------------------------------------------------------------------------------------- the sensor charts
def load_channel_info(channels_yaml_text):
    """{channel: {'group': ..., 'unit': ...}} from the text of configs/channels_ngafid.yaml."""
    import yaml

    d = yaml.safe_load(channels_yaml_text)
    return {c["name"]: {"group": c.get("group"), "unit": c.get("unit")} for c in d["channels"]}


def _phase_rows(col, phases, hz, unit):
    bands = [(phase_name(p["phase"]), float(p["start_s"]), float(p["end_s"])) for p in phases] or [(C.COPY["sensor_whole_flight"], 0.0, (len(col) - 1) / hz)]
    rows = []
    for name, a, b in bands:
        i0, i1 = int(a * hz), max(int(b * hz), int(a * hz) + 1)
        seg = col[i0:i1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            rows.append({"phase": name, "from": fmt_time(a), "to": fmt_time(b), "lowest": with_unit(seg.min(), unit), "average": with_unit(seg.mean(), unit), "highest": with_unit(seg.max(), unit)})
        else:
            rows.append({"phase": name, "from": fmt_time(a), "to": fmt_time(b), "lowest": na(), "average": na(), "highest": na()})
    return rows


def sensor_view(x, channels, meta, report, info):
    """{'charts': {channel: chart}, 'phases': [...]} for the top sensors of the report that the log has. A chart holds the drawn points (decimated, so a spike stays), the phase
    bands, the extremes, and a table of the lowest, average and highest value in each phase."""
    hz = float(meta.get("hz", 1) or 1)
    phases = [{"phase": phase_name(p["phase"]), "key": str(p["phase"]), "start": float(p["start_s"]), "end": float(p["end_s"])} for p in report.get("phases") or []]
    top = list(((report.get("validity_evidence") or {}).get("attribution") or {}).get("top_channels") or [])[:TOP_SENSORS]
    t_max = max([(x.shape[0] - 1) / hz] + [p["end"] for p in phases])
    charts = {}
    for raw in top:
        if raw not in channels:
            continue
        unit = unit_sign((info.get(raw) or {}).get("unit"))
        pts, missing = dd.sensor_series(x, channels, raw, hz)
        col = np.asarray(x[:, list(channels).index(raw)], dtype=np.float64)
        fin = np.flatnonzero(np.isfinite(col))
        if fin.size == 0:
            charts[raw] = {"empty": True, "raw": raw, "name": C.display_name(raw), "unit": unit, "aria": C.text("sensor_aria", name=C.display_name(raw) or raw, first=na(), last=na(), lo=na(), hi=na()),
                           "missing": C.text("sensor_missing", n=fmt_int(missing), total=fmt_int(col.size)), "points": [], "phases": phases, "t_max": t_max, "table": []}
            continue
        lo_i, hi_i = fin[int(np.argmin(col[fin]))], fin[int(np.argmax(col[fin]))]
        lo, hi = float(col[lo_i]), float(col[hi_i])
        charts[raw] = {
            "raw": raw, "name": C.display_name(raw), "unit": unit, "empty": False,
            "points": [[p["t"], round(p["value"], 4), p["seg"]] for p in pts], "phases": phases, "t_max": t_max, "y_min": lo, "y_max": hi,
            "lo_text": with_unit(lo, unit), "hi_text": with_unit(hi, unit), "first_text": with_unit(col[fin[0]], unit), "last_text": with_unit(col[fin[-1]], unit),
            "t_start_text": fmt_time(0), "t_end_text": fmt_time(t_max),
            "aria": C.text("sensor_aria", name=C.display_name(raw) or raw, first=with_unit(col[fin[0]], unit), last=with_unit(col[fin[-1]], unit), lo=with_unit(lo, unit), hi=with_unit(hi, unit))
                    + (" " + C.text("sensor_phase_aria", phases=", ".join(p["phase"] for p in phases)) if phases else ""),
            "missing": C.text("sensor_missing", n=fmt_int(missing), total=fmt_int(col.size)) if missing else None,
            "table": _phase_rows(col, report.get("phases") or [], hz, unit),
            "table_head": {k: C.COPY[f"sensor_{k}"] for k in ("phase", "from", "to", "lowest", "average", "highest")},
            "numbers_for": C.text("show_numbers_for", name=C.display_name(raw) or raw),
        }
    return {"charts": charts, "message": None, "units": C.COPY["sensor_units"], "show_numbers": C.COPY["show_numbers"]}


def no_sensors(kind):
    """kind: 'no_log' (there is no recording) or 'unreadable'."""
    return {"charts": {}, "message": C.COPY["sensor_no_log" if kind == "no_log" else "sensor_unreadable"]}


# ---------------------------------------------------------------------------------------------- screen 3: how this was checked
def assurance_view(audit=None, error=None):
    """`audit`: dashdata.load_audit(...); or `error`: the readable reason that the records could not be read. The limits are shown in both cases."""
    view = {"kind": "assurance", "title": C.COPY["as_title"], "hero": None, "stats": [], "cards": [], "limits_title": C.COPY["as_limits_title"], "limits": C.limits(), "missing": None}
    if audit is None:
        view["missing"] = C.text("as_missing", why=error or na())
        return view
    clean, r81 = audit["clean"], audit["r81"]
    row = next((r for r in dd.flight_status_rows(clean) if r.get("Group") == "all"), None)
    if row:
        view["hero"] = C.text("as_hero", n=fmt_int(row.get("Flights")), a=fmt_int(row.get("VALIDATED")), b=fmt_int(row.get("CONTEXT-DRIVEN")), c=fmt_int(row.get("INCONCLUSIVE")))
    if row:
        view["stats"] = [{"key": k, "value": fmt_int(row.get(col)), "label": C.COPY["as_stat_" + k]}
                         for k, col in (("flights", "Flights"), ("validated", "VALIDATED"), ("context", "CONTEXT-DRIVEN"), ("inconclusive", "INCONCLUSIVE"))]
    folds = clean.get("folds") or []
    passed = sum(1 for f in folds if (f.get("binary_task") or {}).get("class_audit") == "PASS")
    cards = [{"key": "binary", "title": C.COPY["as_binary_title"], "text": C.text("as_binary", n=len(folds), p=passed)}, {"key": "what", "title": C.COPY["as_what_title"], "text": C.COPY["as_what"]}]
    w = r81.get("widened") or {}
    s, g = w.get("shortcut") or {}, w.get("genuine") or {}
    if s and g:
        cards.append({"key": "rule", "title": C.COPY["as_rule_title"], "text": C.text("as_rule", n=s["n"] + g["n"], hit=s["hit"], n_shortcut=s["n"], fa=g["false_alarm"], n_genuine=g["n"])})
    cards.append({"key": "valid", "title": C.COPY["as_valid_title"], "text": C.COPY["as_valid"]})
    view["cards"] = cards
    return view


# ---------------------------------------------------------------------------------------------- errors
def error_view(kind, url=None, aircraft=None):
    """kind: unreachable, bad (the service answered with something unreadable), not_found, page."""
    if kind == "unreachable":
        e = {"title": C.COPY["err_unreachable_title"], "text": C.text("err_unreachable", url=url or na()), "retry": True, "back": False}
    elif kind == "bad":
        e = {"title": C.COPY["err_bad_title"], "text": C.text("err_bad", url=url or na()), "retry": True, "back": False}
    elif kind == "not_found":
        e = {"title": C.COPY["err_not_found_title"], "text": C.text("err_not_found", aircraft=aircraft if aircraft is not None else na()), "retry": False, "back": True}
    else:
        e = {"title": C.COPY["err_bad_title"], "text": C.COPY["err_page"], "retry": True, "back": False}
    return {"kind": "error", "error": {"code": kind, **e, "retry_label": C.COPY["err_retry"], "back_label": C.COPY["err_back"]}}
