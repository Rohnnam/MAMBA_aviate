"""P10.9 (DEC-78): the Streamlit dashboard (CONTEXT 11.5). Three pages: Fleet, Aircraft, Audit.

Run (from the repository root; the API must be running):
    FLEETSTATE_API=http://127.0.0.1:8000 streamlit run serve/dashboard.py
Settings from the environment: FLEETSTATE_API (the service, default http://127.0.0.1:8000), FLEETSTATE_LOGS (the flight-log folder of the service, read only),
FLEETSTATE_ROOT (the repository, for docs/results and grounding/issue_map.yaml).
This file only draws. What is drawn is made in serve/dashdata.py. It writes nothing, calls no model and sends only GET requests (DEC-78).
The look (P10.G, DEC-81): the theme is in .streamlit/config.toml (read from the folder the dashboard is started in); the few rules that a theme cannot say are CSS below.
What is drawn did not change: the same pages, tables, charts and texts, in the same order.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run serve/dashboard.py` puts serve/ on the path, not the repository root
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from serve import dashdata as dd  # noqa: E402

PAGES = ("Fleet", "Aircraft", "Audit")
T = dd.TEXT
MISSING = "\u2014"  # shown for a value that the service did not give
GLYPH = {"circle": "\u25cf", "square": "\u25a0", "diamond": "\u25c6"}
MARK = {s: GLYPH[shape] for s, shape in zip(dd.STATUSES, dd.STATUS_SHAPES)}  # the shape of a status in the charts, written in front of it in a table
TINT = dict(zip(dd.STATUSES, ("#dfeaf9", "#fce9e1", "#dbf3ea")))  # a pale tint of the chart colour of the status; the text stays ink, so it stays readable

CSS = """
.block-container {padding-top: 2.6rem; max-width: 1500px;}
[data-testid="stMetric"] {min-height: 5.6rem;}
[data-testid="stMetricLabel"] p {font-size: 0.7rem; font-weight: 600; letter-spacing: 0.03em; text-transform: uppercase; color: #5b6675; white-space: normal; line-height: 1.25;}
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] {overflow: visible; text-overflow: clip;}
[data-testid="stMetricValue"] p {white-space: normal; overflow-wrap: break-word; line-height: 1.15;}
"""


def md_text(s):
    """Text that is shown as it is: every character that Markdown reads as a mark is escaped."""
    return "".join("\\" + ch if ch in "\\`*_{}[]()#+-.!|<>~$&" else ch for ch in str(s))


def kv(pairs):
    """A two-column table of text (one type per column, so the table always renders): None becomes 'not computed', True and False become yes and no."""
    def s(v):
        if v is None:
            return T["not_computed"]
        if isinstance(v, bool):
            return "yes" if v else "no"
        return str(v)
    return [{"Field": k, "Value": s(v)} for k, v in pairs]


def _missing(v):
    return v is None or (isinstance(v, (float, np.floating)) and v != v)


def _text(v):
    """A value as text, for a column that has a missing value or a bool. (Streamlit draws a null as the word None and a bool as a checkbox whatever the styling says, so
    these columns are made of text before they are drawn.)"""
    if _missing(v):
        return MISSING
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.10g}"
    return v if isinstance(v, str) else str(v)


def _cell(v):
    """How one value is written in the browser: a status with its shape, a float as it was rounded by serve/dashdata.py (no padding zeros)."""
    if isinstance(v, (float, np.floating)) and v == v:
        return f"{float(v):.10g}"
    if isinstance(v, str) and v in MARK:
        return f"{MARK[v]} {v}"
    return str(v)


def _tint(v):
    return f"background-color: {TINT[v]}; font-weight: 600" if isinstance(v, str) and v in TINT else ""


def shown(rows):
    """The rows as the page draws them. A column with a missing value or a bool is made of text (`_text`); the other columns keep their data (a test reads them). A status
    cell gets its shape in front and a tint. Without jinja2 (pandas needs it for a styled table) the plain frame is drawn."""
    if not rows:
        return rows
    import pandas as pd

    rows = [dict(r) for r in rows]
    for col in rows[0]:
        if any(_missing(r.get(col)) or isinstance(r.get(col), (bool, np.bool_)) for r in rows):
            for r in rows:
                r[col] = _text(r.get(col))
    df = pd.DataFrame(rows)
    try:
        return df.style.format(_cell).map(_tint)
    except ImportError:
        return df


def table(rows, **kw):
    st.dataframe(shown(rows), hide_index=True, width="stretch", **kw)


def wrapped_table(rows):
    """A table whose cells wrap, for a column of long text: a cell of st.dataframe is cut at the edge of its column, a cell of st.table is not (P10.H, DEC-82).
    It does not scroll or sort; use it only where the text is the point."""
    if rows:
        st.table(shown(rows), hide_index=True)


def note_lines(pairs):
    """Text lines under a table, for values that are too long for a cell: '**label**' and the value as text (missing = 'not computed')."""
    for label, v in pairs:
        st.markdown(f"**{label}**  \n" + (T["not_computed"] if v is None else md_text(v)))


def style():
    """The one place where HTML goes onto a page: the constant CSS above, never a field of a report (a test reads this file for that)."""
    st.html("<style>" + CSS + "</style>")


def page_fleet(client):
    st.header("Fleet")
    fleet = client.fleet()
    if not fleet:
        st.info(T["no_aircraft"])
        return
    st.caption("One row per aircraft: its latest report.")
    c = dd.status_counts(fleet)
    cols = st.columns(5)
    cols[0].metric("Aircraft", len(fleet), border=True)
    for col, s in zip(cols[1:4], dd.STATUSES):
        col.metric(s, c[s], help="Number of aircraft whose latest report has this status.", border=True)
    cols[4].metric(T["no_report_yet"], c[None], border=True)
    table(dd.fleet_rows(fleet))


def page_aircraft(client, logs, root):
    st.header("Aircraft")
    fleet = client.fleet()
    ids = [a["aircraft_id"] for a in fleet]
    if not ids:
        st.info(T["no_aircraft"])
        return
    aid = st.selectbox("Aircraft", ids)
    state, reports = client.state(aid), client.reports(aid)
    with st.container(horizontal=True, wrap=True):  # six cards in a row where there is room, three and three (or fewer) where there is not
        for label, v in dd.state_rows(state):
            st.metric(label, T["none"] if v is None else str(v), border=True, width="stretch")
    if not reports:
        st.info(T["no_reports"])
        return

    rows = dd.timeline_rows(reports)
    with st.container(border=True):
        st.subheader("Score across flights")
        st.vega_lite_chart(spec=dd.timeline_spec(rows), width="stretch")
        st.caption(T["order_note"])
        table(dd.timeline_table(rows))

    with st.container(border=True):
        st.subheader("One flight")
        flight = st.selectbox("Flight (the newest first)", [r["flight_id"] for r in reversed(reports)], key=f"flight-{aid}")
        rep = dd.find_report(reports, flight)
        flag = rep["binary_flag"]
        cols = st.columns(3)
        cols[0].metric("Score", f"{rep['maintenance_score']:.3f}")
        cols[1].metric("Flag raised", "yes" if flag["value"] else "no")
        cols[2].metric("Validity status", rep["validity_status"])
        st.markdown("**Issue-class set**  \n" + (md_text(", ".join(rep["issue_class_set"])) or T["none"]))  # a list of names, as text (it can be long: a card would cut it)
        st.info(rep["summary"])

        left, right = st.columns(2)
        with left:
            st.markdown("**Attribution by channel group**")
            att = dd.attribution_rows(rep)
            if att is None:
                st.write(T["no_attribution"])
            else:
                st.vega_lite_chart(spec=dd.attribution_spec(att), width="stretch")
                table(att)
            st.write("Top channels: " + (", ".join(dd.top_channels(rep)) or T["none"]))
        with right:
            st.markdown("**Class audit behind the status**")
            table(kv(dd.evidence_rows(rep)))

        st.markdown("**Envelope violations**")
        kind, env = dd.envelope_view(rep)
        if kind == "off":
            st.warning(T["env_off"])
        elif kind == "none":
            st.write(T["env_none"])
        else:
            table(env)

        st.markdown("**Grounding**")
        g = dd.grounding_rows(rep)
        if g is None:
            st.write(T["no_grounding"])
        else:
            short, long = dd.split_long(g)
            table(kv(short))
            note_lines(long)  # the expected channels: a list that a table cell would cut (P10.H)
            st.caption(T["ntsb_note"])

    with st.container(border=True):
        st.subheader("Sensors with the flight phases")
        try:
            log = dd.read_flight_log(logs, aid, flight)
        except dd.DashError as e:
            st.warning(str(e))
            log = None
        if log is None:
            st.info(T["no_log"].format(where=logs))
        else:
            x, chans, meta = log
            groups = dd.channel_groups(root)
            pick = st.multiselect(f"Channels (up to {dd.MAX_PLOT_CHANNELS}; the top attributed channels first)", chans, default=dd.default_channels(rep, chans),
                                  max_selections=dd.MAX_PLOT_CHANNELS, key=f"channels-{aid}-{flight}", format_func=lambda c: f"{c} ({groups[c]})" if c in groups else c)
            for c, spec, miss in dd.sensor_charts(x, chans, pick, rep["phases"], hz=float(meta.get("hz", 1))):
                st.vega_lite_chart(spec=spec, width="stretch")
                if miss:
                    st.caption(f"{c}: {miss} of {x.shape[0]} values are missing in the log.")
            st.caption(T["gap_note"] + " " + T["decimated_note"])
        table(dd.phase_rows(rep))


def page_audit(root):
    st.header("Audit")
    try:
        a = dd.load_audit(root)
    except dd.ResultsError as e:
        st.error(str(e))
        return
    clean, r81, names = a["clean"], a["r81"], a["names"]
    st.caption("Static: read from docs/results/P8_clean.json and docs/results/R8_1.json. Nothing here is recomputed.")

    with st.container(border=True):
        st.subheader("Induced-failure suite: confusion matrix")
        cv = dd.confusion_view(r81, "widened")
        st.write(f"Calibration of the lock: {cv['label']}.")
        table(cv["matrix"])
        cols = st.columns(4)
        cols[0].metric("Shortcut instances found", cv["recall"], help="Instances with a planted shortcut that got the verdict CONTEXT-DRIVEN.", border=True)
        cols[1].metric("Shortcut instances left open", cv["recall_abstained"], help="Verdict INCONCLUSIVE (not a hit, not a miss).", border=True)
        cols[2].metric("False alarms on genuine instances", cv["false_alarms"], help="Genuine instances that got the verdict CONTEXT-DRIVEN.", border=True)
        cols[3].metric("Genuine instances left open", cv["false_alarm_abstained"], help="Verdict INCONCLUSIVE.", border=True)
        st.caption(T["audit_in_sample"])
        table(cv["instances"])
        table([{"Threshold": k, "Value": str(v)} for k, v in cv["selected"].items()])
        with st.expander("The same suite with the grids of the PLAN as written"):
            w = dd.confusion_view(r81, "as_written")
            st.write(w["label"] + ".")
            table(w["matrix"])
            table(w["instances"])
        if r81.get("note"):
            st.caption(str(r81["note"]))

    with st.container(border=True):
        st.subheader("Clean audit of the DEV folds: binary task")
        if clean.get("ok") is not True or clean.get("problems"):
            st.warning("The record P8_clean.json says ok = " + str(clean.get("ok")) + "; problems: " + (", ".join(map(str, clean.get("problems") or [])) or T["none"]) + ".")
        table(dd.binary_task_rows(clean))
        pooled = dd.pooled_row(clean)
        if pooled:
            st.markdown("**Pooled over the four fold models** (a summary; no rule reads it)")
            note = pooled.pop("Note", None)  # a sentence: it goes under the table, a cell would cut it (P10.H)
            table([pooled])
            if note:
                st.caption(md_text(note))

    with st.container(border=True):
        st.subheader("Clean audit of the DEV folds: per issue class")
        wrapped_table(dd.class_cells(clean, names, short=True))  # all classes, the verdict only; a cell wraps, so a narrow fold column cuts nothing (P10.H)
        st.caption(T["audit_class_note"])
        with st.expander("Numbers of the class audits that were run"):
            runs = dd.class_stat_rows(clean, names)  # two tables of seven columns each: one of twelve is wider than the page
            table([{k: r[k] for k in ("Fold", "Class", "Name", "Validity status", "Step", "Class audit", "Before flights")} for r in runs], height="content")
            table([{k: r[k] for k in ("Fold", "Class", "z", "R_eff", "Loudness ratio", "Matched-pair drop", "Median m")} for r in runs], height="content")
        with st.expander("Class audits that were not run, and why"):
            wrapped_table(dd.not_run_rows(clean, names))  # the reason is a sentence of the record: the cell wraps

    with st.container(border=True):
        st.subheader("Status of the DEV flights")
        table(dd.flight_status_rows(clean))
    st.caption(T["audit_reading"] + " " + T["audit_fold_note"])


def main():
    st.set_page_config(page_title="FleetState", page_icon="\u2708\ufe0f", layout="wide")
    style()
    client = dd.default_client()
    root = dd.env_root()
    logs = dd.env_logs(root)
    with st.sidebar:
        st.title("FleetState")
        page = st.radio("Page", PAGES, label_visibility="collapsed")
        st.button("Refresh", width="stretch")
        try:
            h = client.health()
            st.caption(f"API: {h.get('status', '?')}; model {str(h.get('model_version', ''))[:12] or 'unknown'}; {h.get('n_aircraft', '?')} aircraft.")
        except dd.DashError as e:
            st.caption(str(e))
        with st.expander("Connection"):
            st.caption(T["api_note"].format(url=client.base_url, logs=logs, root=root))
    try:
        if page == "Fleet":
            page_fleet(client)
        elif page == "Aircraft":
            page_aircraft(client, logs, root)
        else:
            page_audit(root)
    except dd.DashError as e:
        st.error(str(e))


if __name__ == "__main__":  # Streamlit runs the script with __name__ == "__main__"; an import (a test) does not draw anything
    main()
