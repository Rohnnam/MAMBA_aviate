"""P10.9 (DEC-78): the Streamlit dashboard (CONTEXT 11.5). Three pages: Fleet, Aircraft, Audit.

Run (from the repository root; the API must be running):
    FLEETSTATE_API=http://127.0.0.1:8000 streamlit run serve/dashboard.py
Settings from the environment: FLEETSTATE_API (the service, default http://127.0.0.1:8000), FLEETSTATE_LOGS (the flight-log folder of the service, read only),
FLEETSTATE_ROOT (the repository, for docs/results and grounding/issue_map.yaml).
This file only draws. What is drawn is made in serve/dashdata.py. It writes nothing, calls no model and sends only GET requests (DEC-78).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run serve/dashboard.py` puts serve/ on the path, not the repository root
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from serve import dashdata as dd  # noqa: E402

PAGES = ("Fleet", "Aircraft", "Audit")
T = dd.TEXT


def kv(pairs):
    """A two-column table of text (one type per column, so the table always renders): None becomes 'not computed', True and False become yes and no."""
    def s(v):
        if v is None:
            return T["not_computed"]
        if isinstance(v, bool):
            return "yes" if v else "no"
        return str(v)
    return [{"Field": k, "Value": s(v)} for k, v in pairs]


def table(rows, **kw):
    st.dataframe(rows, hide_index=True, width="stretch", **kw)


def page_fleet(client):
    st.header("Fleet")
    fleet = client.fleet()
    if not fleet:
        st.info(T["no_aircraft"])
        return
    c = dd.status_counts(fleet)
    cols = st.columns(5)
    cols[0].metric("Aircraft", len(fleet))
    for col, s in zip(cols[1:4], dd.STATUSES):
        col.metric(s, c[s], help="Number of aircraft whose latest report has this status.")
    cols[4].metric(T["no_report_yet"], c[None])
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
    cols = st.columns(6)
    for col, (label, v) in zip(cols, dd.state_rows(state)):
        col.metric(label, T["none"] if v is None else str(v))
    if not reports:
        st.info(T["no_reports"])
        return

    rows = dd.timeline_rows(reports)
    st.subheader("Score across flights")
    st.vega_lite_chart(spec=dd.timeline_spec(rows), width="stretch")
    st.caption(T["order_note"])
    table(dd.timeline_table(rows))

    st.subheader("One flight")
    flight = st.selectbox("Flight (the newest first)", [r["flight_id"] for r in reversed(reports)], key=f"flight-{aid}")
    rep = dd.find_report(reports, flight)
    flag = rep["binary_flag"]
    cols = st.columns(4)
    cols[0].metric("Score", f"{rep['maintenance_score']:.3f}")
    cols[1].metric("Flag raised", "yes" if flag["value"] else "no")
    cols[2].metric("Validity status", rep["validity_status"])
    cols[3].metric("Issue-class set", ", ".join(rep["issue_class_set"]) or T["none"])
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
        st.dataframe(kv(dd.evidence_rows(rep)), hide_index=True, width="stretch")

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
        st.dataframe(kv(g), hide_index=True, width="stretch")
        st.caption(T["ntsb_note"])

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

    st.subheader("Induced-failure suite: confusion matrix")
    cv = dd.confusion_view(r81, "widened")
    st.write(f"Calibration of the lock: {cv['label']}.")
    table(cv["matrix"])
    cols = st.columns(4)
    cols[0].metric("Shortcut instances found", cv["recall"], help="Instances with a planted shortcut that got the verdict CONTEXT-DRIVEN.")
    cols[1].metric("Shortcut instances left open", cv["recall_abstained"], help="Verdict INCONCLUSIVE (not a hit, not a miss).")
    cols[2].metric("False alarms on genuine instances", cv["false_alarms"], help="Genuine instances that got the verdict CONTEXT-DRIVEN.")
    cols[3].metric("Genuine instances left open", cv["false_alarm_abstained"], help="Verdict INCONCLUSIVE.")
    st.caption(T["audit_in_sample"])
    table(cv["instances"])
    st.dataframe([{"Threshold": k, "Value": str(v)} for k, v in cv["selected"].items()], hide_index=True, width="stretch")
    with st.expander("The same suite with the grids of the PLAN as written"):
        w = dd.confusion_view(r81, "as_written")
        st.write(w["label"] + ".")
        table(w["matrix"])
        table(w["instances"])
    if r81.get("note"):
        st.caption(str(r81["note"]))

    st.subheader("Clean audit of the DEV folds: binary task")
    if clean.get("ok") is not True or clean.get("problems"):
        st.warning("The record P8_clean.json says ok = " + str(clean.get("ok")) + "; problems: " + (", ".join(map(str, clean.get("problems") or [])) or T["none"]) + ".")
    table(dd.binary_task_rows(clean))
    pooled = dd.pooled_row(clean)
    if pooled:
        st.markdown("**Pooled over the four fold models** (a summary; no rule reads it)")
        table([pooled])

    st.subheader("Clean audit of the DEV folds: per issue class")
    table(dd.class_cells(clean, names))
    with st.expander("Numbers of the class audits that were run"):
        table(dd.class_stat_rows(clean, names))
    with st.expander("Class audits that were not run, and why"):
        table(dd.not_run_rows(clean, names))
    st.subheader("Status of the DEV flights")
    table(dd.flight_status_rows(clean))
    st.caption(T["audit_reading"] + " " + T["audit_fold_note"])


def main():
    st.set_page_config(page_title="FleetState", layout="wide")
    client = dd.default_client()
    root = dd.env_root()
    logs = dd.env_logs(root)
    with st.sidebar:
        st.title("FleetState")
        page = st.radio("Page", PAGES, label_visibility="collapsed")
        st.button("Refresh")
        try:
            h = client.health()
            st.caption(f"API: {h.get('status', '?')}; model {str(h.get('model_version', ''))[:12] or 'unknown'}; {h.get('n_aircraft', '?')} aircraft.")
        except dd.DashError as e:
            st.caption(str(e))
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
