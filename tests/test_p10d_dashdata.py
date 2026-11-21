"""P10D: serve/dashdata.py, the data layer of the dashboard (P10.9, DEC-78). No Streamlit, no model."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from audit import status as audit_status
from data import phases as ph
from serve import dashdata as dd
from serve import flightlog

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------- the constants agree with the code they copy
def test_the_statuses_and_the_phases_are_those_of_the_repository():
    assert dd.STATUSES == (audit_status.VALIDATED, audit_status.CONTEXT_DRIVEN, audit_status.INCONCLUSIVE)
    assert dd.PHASE_ORDER == tuple(p.lower() for p in ph.PHASES)
    assert len(dd.STATUS_COLORS) == len(dd.STATUSES) == len(dd.STATUS_SHAPES) and len(set(dd.STATUS_SHAPES)) == len(dd.STATUS_SHAPES)
    assert len(dd.PHASE_COLORS) == len(dd.PHASE_ORDER) and len(set(dd.PHASE_COLORS)) == len(dd.PHASE_COLORS)


# ---------------------------------------------------------------------------------------------- a fake API
class Resp:
    def __init__(self, status=200, body=None, text_ok=True):
        self.status_code, self._b, self._ok = status, body, text_ok

    def json(self):
        if not self._ok:
            raise ValueError("no json")
        return self._b


class FakeHttp:
    def __init__(self, table):
        self.table, self.calls = table, []

    def get(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        v = self.table[path]
        if isinstance(v, Exception):
            raise v
        return v(params) if callable(v) else v


def test_an_api_that_does_not_answer_is_a_readable_error():
    c = dd.ApiClient("http://x:1", client=FakeHttp({"/v1/fleet": ConnectionError("refused")}))
    with pytest.raises(dd.ApiError) as e:
        c.fleet()
    assert "http://x:1" in str(e.value) and "cannot be reached" in str(e.value) and "ConnectionError" in str(e.value)


def test_a_bad_answer_is_a_readable_error():
    for resp in (Resp(500, {}), Resp(200, None, text_ok=False), Resp(200, [1, 2]), Resp(200, {"aircraft": "no"})):
        c = dd.ApiClient("http://x:1", client=FakeHttp({"/v1/fleet": resp}))
        with pytest.raises(dd.ApiError) as e:
            c.fleet()
        assert "cannot read" in str(e.value)


def test_health_gives_the_answer_of_a_degraded_service_too():
    c = dd.ApiClient("http://x:1", client=FakeHttp({"/v1/health": Resp(503, {"status": "degraded"})}))
    assert c.health() == {"http_status": 503, "status": "degraded"}


def test_the_reports_are_read_page_after_page_oldest_first(monkeypatch):
    monkeypatch.setattr(dd, "PAGE", 2)
    reports = [{"flight_id": f"f{i}"} for i in range(5)]

    def page(params):
        assert params["newest_first"] == "false" and params["limit"] == 2
        o = params["offset"]
        return Resp(200, {"aircraft_id": "A", "n_reports": 5, "reports": reports[o:o + 2]})

    http = FakeHttp({"/v1/aircraft/A/reports": page})
    assert dd.ApiClient("http://x:1", client=http).reports("A") == reports
    assert [c[1]["offset"] for c in http.calls] == [0, 2, 4]


def test_a_page_that_comes_back_empty_ends_the_loop(monkeypatch):
    http = FakeHttp({"/v1/aircraft/A/reports": Resp(200, {"n_reports": 9, "reports": []})})
    assert dd.ApiClient("http://x:1", client=http).reports("A") == []
    assert len(http.calls) == 1


def test_an_id_is_quoted_in_the_path():
    http = FakeHttp({"/v1/aircraft/a%2Fb/state": Resp(200, {"n_flights": 0})})
    assert dd.ApiClient("http://x:1", client=http).state("a/b") == {"n_flights": 0}


def test_the_settings_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(dd.API_ENV, "http://api:8000/")
    assert dd.ApiClient(client=FakeHttp({})).base_url == "http://api:8000"
    monkeypatch.setenv(dd.ROOT_ENV, str(tmp_path))
    monkeypatch.setenv(dd.LOGS_ENV, str(tmp_path / "L"))
    assert dd.env_root() == tmp_path and dd.env_logs() == tmp_path / "L"
    monkeypatch.delenv(dd.LOGS_ENV)
    assert dd.env_logs() == tmp_path / "state" / "flight_logs"


# ---------------------------------------------------------------------------------------------- fleet and aircraft pages
def report(i, status="VALIDATED", flag=False, score=0.2, **over):
    d = {
        "flight_id": f"f{i}", "aircraft_id": "A", "model_version": "a" * 64, "maintenance_score": score,
        "binary_flag": {"value": flag, "coverage_target": 0.9, "empirical_coverage": 0.9},
        "issue_class_set": ["Oil leak"] if flag else [], "validity_status": status,
        "validity_evidence": {"class_audit": {"excess_overlap_z": 1.23456789, "preconditions": {"r_eff": 14.0, "loudness_ratio": 0.9, "met": True}, "matched_pair_delta": -0.01},
                              "attribution": {"monitoring": 0.5, "mixed": 0.3, "operational": 0.2, "top_channels": ["OilT", "OilP"]}},
        "envelope_violations": [], "grounding": None, "phases": [{"phase": "taxi", "start_s": 0, "end_s": 10}, {"phase": "cruise", "start_s": 10, "end_s": 50}], "summary": "s",
    }
    d.update(over)
    return d


def test_fleet_rows_and_counts():
    fleet = [
        {"aircraft_id": "A", "n_flights": 2, "last_flight_id": "f2", "last_report_at": "t", "maintenance_score": 0.123456, "validity_status": "VALIDATED", "flag_raised": False,
         "model_version": "ab" * 32, "live_flight_id": None, "last_maintenance_time": None},
        {"aircraft_id": "B", "n_flights": 0, "last_flight_id": None, "last_report_at": None, "maintenance_score": None, "validity_status": None, "flag_raised": None,
         "model_version": None, "live_flight_id": "x", "last_maintenance_time": "m"},
    ]
    rows = dd.fleet_rows(fleet)
    assert [r["Aircraft"] for r in rows] == ["A", "B"]
    assert rows[0]["Latest score"] == 0.1235 and rows[0]["Status"] == "VALIDATED" and rows[0]["Last flight"] == "f2" and rows[0]["Model"] == "ab" * 6
    assert rows[1]["Status"] == "no report yet" and rows[1]["Latest score"] is None and rows[1]["Stream running"] == "x"
    assert dd.status_counts(fleet) == {"VALIDATED": 1, "CONTEXT-DRIVEN": 0, "INCONCLUSIVE": 0, None: 1}
    assert dd.fleet_rows([]) == []


def test_timeline_rows_keep_the_order_and_the_spec_says_what_it_draws():
    reps = [report(1), report(2, "CONTEXT-DRIVEN", True, 0.8), report(3, "INCONCLUSIVE")]
    rows = dd.timeline_rows(reps)
    assert [r["n"] for r in rows] == [1, 2, 3] and [r["flight_id"] for r in rows] == ["f1", "f2", "f3"]
    assert rows[1]["flag"] is True and rows[1]["n_issue_classes"] == 1 and rows[1]["score"] == 0.8
    t = dd.timeline_table(rows)
    assert [r["Status"] for r in t] == ["VALIDATED", "CONTEXT-DRIVEN", "INCONCLUSIVE"] and t[1]["Flag raised"] is True
    spec = dd.timeline_spec(rows)
    assert spec["data"]["values"] == rows and spec["encoding"]["y"]["scale"]["domain"] == [0, 1]
    pts = spec["layer"][1]["encoding"]
    assert pts["color"]["scale"]["domain"] == list(dd.STATUSES) and pts["shape"]["scale"]["domain"] == list(dd.STATUSES)
    assert pts["color"]["scale"]["range"] == list(dd.STATUS_COLORS) and pts["shape"]["scale"]["range"] == list(dd.STATUS_SHAPES)
    json.dumps(spec, allow_nan=False)  # a spec is plain JSON


def test_a_report_that_lacks_a_field_is_a_readable_error():
    bad = report(1)
    del bad["binary_flag"]
    with pytest.raises(dd.ApiError) as e:
        dd.timeline_rows([bad])
    assert "report 1" in str(e.value)


def test_state_rows():
    rows = dict(dd.state_rows({"n_flights": 3, "last_flight_id": "f3", "live": {"flight_id": "f4", "step_count": 20}, "n_embeddings": 3, "embed_fifo": 50, "n_maintenance": 1,
                               "last_maintenance_time": "t"}))
    assert rows["Reports"] == 3 and rows["Stream running"] == "f4 (row 20)" and rows["Embeddings kept"] == "3 of 50" and rows["Maintenance events"] == 1
    none = dict(dd.state_rows({"n_flights": 0, "live": None, "n_embeddings": 0, "embed_fifo": 50, "n_maintenance": 0}))
    assert none["Stream running"] is None and none["Last flight"] is None and none["Embeddings kept"] == "0 of 50"


def test_find_report():
    reps = [report(1), report(2)]
    assert dd.find_report(reps, "f2") is reps[1] and dd.find_report(reps, "zz") is None


def test_attribution():
    r = report(1)
    rows = dd.attribution_rows(r)
    assert [x["group"] for x in rows] == list(dd.GROUPS) and [x["share"] for x in rows] == [0.5, 0.3, 0.2]
    assert dd.top_channels(r) == ["OilT", "OilP"]
    spec = dd.attribution_spec(rows)
    assert spec["encoding"]["x"]["scale"]["domain"] == [0, 1] and spec["encoding"]["y"]["sort"] == list(dd.GROUPS)
    r["validity_evidence"]["attribution"].update(monitoring=None, mixed=None, operational=None)
    assert dd.attribution_rows(r) is None


def test_evidence_rows_say_none_where_the_report_has_none():
    ev = dict(dd.evidence_rows(report(1)))
    assert ev["Excess-overlap z"] == 1.2346 and ev["R_eff"] == 14.0 and ev["Preconditions met"] is True and ev["Matched-pair drop"] == -0.01
    r = report(1)
    r["validity_evidence"]["class_audit"] = {"excess_overlap_z": None, "preconditions": {"r_eff": None, "loudness_ratio": None, "met": None}, "matched_pair_delta": None}
    assert all(v is None for _, v in dd.evidence_rows(r))


def test_envelope_view():
    assert dd.envelope_view(report(1, envelope_violations="not configured")) == ("off", [])
    assert dd.envelope_view(report(1, envelope_violations=[])) == ("none", [])
    kind, rows = dd.envelope_view(report(1, envelope_violations=[{"channel": "OilT", "value": 250.123456, "limit": "<= 245", "source": "POH 172S section 2 p.2-9"}]))
    assert kind == "some" and rows == [{"Channel": "OilT", "Value": 250.1235, "Limit": "<= 245", "Source": "POH 172S section 2 p.2-9"}]


def test_grounding_rows():
    assert dd.grounding_rows(report(1)) is None
    g = {"ata_chapter": "79 Oil", "poh_section": "Section 7", "expected_channels": ["OilT", "OilP"], "attribution_matches_expected": True, "ntsb_precedent_count": 12}
    rows = dict(dd.grounding_rows(report(1, grounding=g, issue_class_set=["Oil leak"])))
    assert rows["Flagged class (first of the set)"] == "Oil leak" and rows["ATA chapter"] == "79 Oil" and rows["POH section"] == "Section 7"
    assert rows["Expected channels"] == "OilT, OilP" and rows["Top attributed channels agree with the expected ones"] == "yes" and rows["NTSB system-node count (context)"] == 12
    g2 = {"ata_chapter": None, "poh_section": "S", "expected_channels": [], "attribution_matches_expected": None}  # no count: no key (FB9.2)
    rows2 = dict(dd.grounding_rows(report(1, grounding=g2, issue_class_set=["X"])))
    assert "NTSB system-node count (context)" not in rows2 and rows2["Expected channels"] is None and rows2["Top attributed channels agree with the expected ones"] is None
    g2["attribution_matches_expected"] = False
    assert dict(dd.grounding_rows(report(1, grounding=g2, issue_class_set=["X"])))["Top attributed channels agree with the expected ones"] == "no"


def test_phase_rows():
    assert dd.phase_rows(report(1)) == [{"Phase": "taxi", "Start (s)": 0.0, "End (s)": 10.0}, {"Phase": "cruise", "Start (s)": 10.0, "End (s)": 50.0}]


# ---------------------------------------------------------------------------------------------- the sensor plot
def test_decimation_keeps_a_single_spike_and_the_count_down():
    y = np.zeros(100000)
    y[54321] = 99.0
    y[12345] = -50.0
    idx = dd.decimate_minmax(y, 1000)
    assert idx.size <= 2000 and np.all(np.diff(idx) > 0)
    assert 54321 in idx and 12345 in idx


def test_decimation_of_a_short_series_keeps_every_finite_point():
    y = np.array([1.0, np.nan, 3.0, np.inf, 5.0])
    assert dd.decimate_minmax(y, 10).tolist() == [0, 2, 4]
    assert dd.decimate_minmax(np.array([np.nan, np.nan]), 10).size == 0


def test_decimation_skips_the_missing_values_of_a_long_series():
    y = np.arange(10000, dtype=np.float64)
    y[::3] = np.nan
    idx = dd.decimate_minmax(y, 100)
    assert np.all(np.isfinite(y[idx])) and idx.size <= 200


def test_sensor_series_time_and_missing():
    x = np.arange(20, dtype=np.float32).reshape(10, 2)
    x[3, 1] = np.nan
    pts, miss = dd.sensor_series(x, ["a", "b"], "b", hz=2.0)
    assert miss == 1 and len(pts) == 9 and pts[0] == {"t": 0.0, "value": 1.0, "seg": 0} and pts[2]["seg"] == 0 and pts[3] == {"t": 2.0, "value": 9.0, "seg": 1}  # row 3 is missing: a new stretch starts
    pts_a, miss_a = dd.sensor_series(x, ["a", "b"], "a")
    assert miss_a == 0 and [p["t"] for p in pts_a] == list(map(float, range(10)))


def test_the_line_breaks_where_the_log_has_a_gap_and_nowhere_else():
    y = np.sin(np.arange(20000) / 50.0)
    y[7000:7010] = np.nan
    y[15000] = np.nan
    x = y.reshape(-1, 1).astype(np.float32)
    pts, miss = dd.sensor_series(x, ["a"], "a")  # 20000 points: decimated, so drawn points are not neighbours
    assert miss == 11 and len(pts) <= 2 * dd.PLOT_BUCKETS
    segs = [p["seg"] for p in pts]
    assert segs == sorted(segs) and set(segs) == {0, 1, 2}  # two gaps, three stretches; a bucket edge does not break the line
    t = [p["t"] for p in pts]
    assert max(tt for tt, s in zip(t, segs) if s == 0) < 7000 <= min(tt for tt, s in zip(t, segs) if s == 1)
    assert max(tt for tt, s in zip(t, segs) if s == 1) < 15000 <= min(tt for tt, s in zip(t, segs) if s == 2)
    clean, _ = dd.sensor_series(np.zeros((5000, 1), dtype=np.float32), ["a"], "a")
    assert {p["seg"] for p in clean} == {0}
    assert dd.sensor_series(np.full((5, 1), np.nan, dtype=np.float32), ["a"], "a") == ([], 5)


def test_sensor_charts_one_chart_per_channel_with_the_phase_bands():
    x = np.random.default_rng(0).normal(size=(60, 8)).astype(np.float32)
    chans = [f"c{i}" for i in range(8)]
    phases = [{"phase": "taxi", "start_s": 0, "end_s": 10}, {"phase": "cruise", "start_s": 10, "end_s": 59}]
    out = dd.sensor_charts(x, chans, chans, phases)
    assert [c for c, _, _ in out] == chans[:dd.MAX_PLOT_CHANNELS]  # at most six, in the order given
    legends = [spec["layer"][0]["encoding"]["color"]["legend"] for _, spec, _ in out]
    assert legends[0] == {"title": "Phase"} and all(lg is None for lg in legends[1:])  # one legend; the colours are fixed, so all charts agree
    spec = out[0][1]
    assert spec["datasets"]["bands"] == [{"phase": "taxi", "start_s": 0.0, "end_s": 10.0}, {"phase": "cruise", "start_s": 10.0, "end_s": 59.0}]
    assert spec["layer"][0]["encoding"]["color"]["scale"] == {"domain": list(dd.PHASE_ORDER), "range": list(dd.PHASE_COLORS)}
    assert spec["layer"][0]["encoding"]["x"]["scale"]["domain"] == [0, 59.0] == spec["layer"][1]["encoding"]["x"]["scale"]["domain"]
    assert spec["layer"][1]["encoding"]["y"]["title"] == "c0" and len(spec["datasets"]["series"]) == 60
    assert spec["layer"][1]["encoding"]["detail"] == {"field": "seg", "type": "nominal"}
    json.dumps(spec, allow_nan=False)
    assert dd.sensor_charts(x, chans, [], phases) == []


def test_the_time_axis_reaches_the_end_of_a_phase_that_is_longer_than_the_log():
    x = np.zeros((10, 1), dtype=np.float32)
    spec = dd.sensor_charts(x, ["a"], ["a"], [{"phase": "taxi", "start_s": 0, "end_s": 30}])[0][1]
    assert spec["layer"][1]["encoding"]["x"]["scale"]["domain"] == [0, 30.0]


def test_default_channels():
    r = report(1)
    assert dd.default_channels(r, ["OilT", "OilP", "x", "y"]) == ["OilT", "OilP"]
    assert dd.default_channels(r, ["x", "y", "z", "w"]) == ["x", "y", "z"]  # none of the top channels is in the log: the first three
    assert dd.default_channels(r, ["OilP"]) == ["OilP"]


def test_read_flight_log(tmp_path):
    assert dd.read_flight_log(tmp_path, "A", "f1") is None
    x = np.arange(12, dtype=np.float32).reshape(6, 2)
    flightlog.write_log(tmp_path, "A", "f1", x, ["a", "b"], {"hz": 1})
    got_x, ch, meta = dd.read_flight_log(tmp_path, "A", "f1")
    assert np.array_equal(got_x, x) and ch == ["a", "b"] and meta["hz"] == 1 and meta["rows"] == 6
    with pytest.raises(dd.DashError):
        dd.read_flight_log(tmp_path, "..", "f1")  # an id that is a folder name never reaches the file system
    with pytest.raises(dd.DashError):
        dd.read_flight_log(tmp_path, "A/../B", "f1")
    (tmp_path / "A" / "f2.npz").write_bytes(b"not a numpy file")
    with pytest.raises(dd.DashError) as e:
        dd.read_flight_log(tmp_path, "A", "f2")
    assert "cannot be read" in str(e.value)


def test_channel_groups_from_the_repository_file():
    g = dd.channel_groups(ROOT)
    assert len(g) == 23 and set(g.values()) == set(dd.GROUPS)
    assert dd.channel_groups(ROOT / "nowhere") == {}


# ---------------------------------------------------------------------------------------------- the audit page
@pytest.fixture(scope="module")
def audit():
    return dd.load_audit(ROOT)  # the files of the repository (the real ones on the user's computer)


def test_the_audit_files_load_and_the_names_are_those_of_the_issue_map(audit):
    assert audit["clean"]["schema"] == dd.CLEAN_SCHEMA and audit["r81"]["schema"] == dd.R81_SCHEMA
    assert len(audit["names"]) == 19 and audit["names"][0] and dd.class_name(audit["names"], 1) == audit["names"][0]
    assert dd.class_name(audit["names"], 25) == "class 25" and dd.class_name([], 1) == "class 1"


def test_a_missing_or_wrong_results_file_is_a_readable_error(tmp_path):
    with pytest.raises(dd.ResultsError) as e:
        dd.load_audit(tmp_path)
    assert "not in" in str(e.value)
    (tmp_path / "docs" / "results").mkdir(parents=True)
    (tmp_path / dd.CLEAN).write_text("{ not json", encoding="utf-8")
    with pytest.raises(dd.ResultsError) as e:
        dd.load_audit(tmp_path)
    assert "not valid JSON" in str(e.value)
    (tmp_path / dd.CLEAN).write_text(json.dumps({"schema": "other/1"}), encoding="utf-8")
    with pytest.raises(dd.ResultsError) as e:
        dd.load_audit(tmp_path)
    assert "schema" in str(e.value)


def test_binary_task_rows_one_per_fold(audit):
    rows = dd.binary_task_rows(audit["clean"])
    folds = audit["clean"]["folds"]
    assert [r["Fold"] for r in rows] == [f["fold"] for f in folds]
    for r, f in zip(rows, folds):
        b = f["binary_task"]
        assert r["Validity status"] == b["status"] and r["Step"] == b["step"] and r["Class audit"] == b["class_audit"]
        assert r["Validity status"] in dd.STATUSES
        if b.get("audited"):
            assert r["z"] == round(b["stats"]["z"], 4) and r["Median m"] == round(b["m"]["median"], 4)


def test_the_class_table_agrees_with_the_summary_of_the_file(audit):
    clean = audit["clean"]
    cells = dd.class_cells(clean, audit["names"])
    n_folds = len(clean["folds"])
    for row in cells:
        k = str(row["Class"])
        by = clean["by_class"][k]
        assert row["Folds audited"] == by["n_folds_audited"], k  # the file's own summary
        assert sum(1 for f in range(n_folds) if not row[f"Fold {f}"].startswith("not audited") and row[f"Fold {f}"] != "absent") == by["n_folds_audited"]
        assert by["n_folds_present"] == n_folds
    assert len(cells) == len(clean["by_class"])
    stats = dd.class_stat_rows(clean, audit["names"])
    not_run = dd.not_run_rows(clean, audit["names"])
    assert len(stats) == sum(r["Folds audited"] for r in cells)
    assert len(stats) + len(not_run) == sum(len(f["classes"]) for f in clean["folds"])
    assert all(r["Reason"] for r in not_run)  # every class audit that was not run says why, in the file's words


def test_the_status_counts_of_the_flights_add_up(audit):
    rows = dd.flight_status_rows(audit["clean"])
    assert rows[0]["Group"] == "all"
    for r in rows:
        assert sum(r[s] for s in dd.STATUSES) == r["Flights"]
    assert rows[0]["Flights"] == sum(r["Flights"] for r in rows[1:])


def test_the_pooled_row_is_a_summary(audit):
    p = dd.pooled_row(audit["clean"])
    assert p is None or (p["Validity status"] in dd.STATUSES and isinstance(p["Note"], str))
    assert dd.pooled_row({}) is None


@pytest.mark.parametrize("which", ["widened", "as_written"])
def test_the_confusion_view_agrees_with_the_record(audit, which):
    r81 = audit["r81"]
    cv = dd.confusion_view(r81, which)
    b = r81[which]
    n = r81["n_instances"]
    assert sum(sum(r[s] for s in dd.STATUSES) for r in cv["matrix"]) == n - len(cv["excluded"])
    assert len(cv["instances"]) == len(b["instances"])
    cd = next(r for r in cv["matrix"] if r["Expected"] == "CONTEXT-DRIVEN")
    va = next(r for r in cv["matrix"] if r["Expected"] == "VALIDATED")
    n_cd, n_va = sum(cd[s] for s in dd.STATUSES), sum(va[s] for s in dd.STATUSES)
    assert cv["recall"] == f"{cd['CONTEXT-DRIVEN']} of {n_cd}" and cv["false_alarms"] == f"{va['CONTEXT-DRIVEN']} of {n_va}"
    assert cv["recall_abstained"] == cd["INCONCLUSIVE"] and cv["recall_missed"] == cd["VALIDATED"]
    assert cv["false_alarm_abstained"] == va["INCONCLUSIVE"] and cv["genuine_called_validated"] == va["VALIDATED"]
    assert set(cv["selected"]) == {"Z_STAR", "REFF_STAR", "LOUD_STAR", "DELTA_STAR", "TAU_STAR"}
    for i in cv["instances"]:
        assert i["Verdict"] in dd.STATUSES and i["Expected"] in ("CONTEXT-DRIVEN", "VALIDATED")


def test_the_confusion_view_of_a_made_up_record():
    rec = {"widened": {"label": "L", "calibrated": True, "selected": {"Z_STAR": 1.0}, "score": 3, "n_combinations": 10, "arbitrariness": {"n_tied": 2},
                       "confusion": {"CONTEXT-DRIVEN": {"VALIDATED": 1, "CONTEXT-DRIVEN": 2, "INCONCLUSIVE": 1}, "VALIDATED": {"VALIDATED": 3, "CONTEXT-DRIVEN": 0, "INCONCLUSIVE": 0}},
                       "instances": [{"id": "F5a", "expected": "CONTEXT-DRIVEN", "verdict": "VALIDATED", "step": 4, "z": 1.234, "r_eff": 12.345, "loudness": 0.0123, "mp_drop": 0.01234, "m": 0.7654}],
                       "shortcut": {"n": 4, "hit": 2, "abstained": 1, "called_validated": 1}, "genuine": {"n": 3, "false_alarm": 0, "abstained": 0, "called_validated": 3}, "excluded": []}}
    cv = dd.confusion_view(rec)
    assert cv["recall"] == "2 of 4" and cv["false_alarms"] == "0 of 3" and cv["recall_missed"] == 1 and cv["n_tied"] == 2
    assert cv["matrix"][0] == {"Expected": "CONTEXT-DRIVEN", "VALIDATED": 1, "CONTEXT-DRIVEN": 2, "INCONCLUSIVE": 1}
    assert cv["instances"][0] == {"Instance": "F5a", "Expected": "CONTEXT-DRIVEN", "Verdict": "VALIDATED", "Step": 4, "z": 1.2, "R_eff": 12.35, "Loudness ratio": 0.012,
                                  "Matched-pair drop": 0.0123, "m": 0.765}


def test_the_class_table_on_a_made_up_record():
    def cls(k, audited, status="INCONCLUSIVE", step=1, audit="PASS"):
        return {"class": k, "audited": audited, "status": status, "step": step, "class_audit": audit, "reason": None if audited else "too few", "n_before": 7,
                "stats": {"z": 1.0, "r_eff": 2.0, "loudness": 0.5, "mp_drop": 0.1} if audited else None, "m": {"median": 0.7} if audited else None}
    clean = {"folds": [{"fold": 0, "binary_task": {"status": "VALIDATED", "step": 6, "class_audit": "PASS", "audited": True, "n_before": 5, "n_after": 5, "reason": None,
                                                    "stats": {"z": 1.0, "r_eff": 2.0, "loudness": 0.5, "mp_drop": 0.1}, "m": {"median": 0.8}},
                        "classes": [cls(1, True, "CONTEXT-DRIVEN", 2, "FAIL"), cls(2, False)]},
                       {"fold": 1, "binary_task": {"status": "INCONCLUSIVE", "step": 1, "class_audit": "INCONCLUSIVE", "audited": False, "n_before": 1, "n_after": 1, "reason": "r"},
                        "classes": [cls(1, True, "VALIDATED", 6)]}]}
    cells = dd.class_cells(clean, ["one", "two"])
    assert cells[0] == {"Class": 1, "Name": "one", "Folds audited": 2, "Fold 0": "CONTEXT-DRIVEN (step 2, class audit FAIL)", "Fold 1": "VALIDATED (step 6, class audit PASS)"}
    assert cells[1] == {"Class": 2, "Name": "two", "Folds audited": 0, "Fold 0": "not audited (step 1)", "Fold 1": "absent"}
    assert [r["Class"] for r in dd.class_stat_rows(clean, ["one", "two"])] == [1, 1]
    assert dd.not_run_rows(clean, ["one", "two"]) == [{"Fold": 0, "Class": 2, "Name": "two", "Reason": "too few"}]
    b = dd.binary_task_rows(clean)
    assert b[0]["z"] == 1.0 and b[0]["Median m"] == 0.8 and b[1]["z"] is None and b[1]["Note"] == "r"


def test_the_audit_functions_do_not_change_their_input(audit):
    before = copy.deepcopy(audit)
    dd.binary_task_rows(audit["clean"])
    dd.class_cells(audit["clean"], audit["names"])
    dd.class_stat_rows(audit["clean"], audit["names"])
    dd.flight_status_rows(audit["clean"])
    dd.confusion_view(audit["r81"], "widened")
    assert audit == before
