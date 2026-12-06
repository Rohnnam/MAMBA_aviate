"""P10D: serve/dashboard.py (P10.9, DEC-78) run with Streamlit's own test harness (AppTest) against the real API code with the toy model.

The pages talk to the service through a client that has a `get` method and nothing else, so a page that sent any other request would fail here.
Skipped where streamlit is not installed (it is pinned in requirements.lock)."""
import io
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from fastapi.testclient import TestClient  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import p10c_toy as T  # noqa: E402
import serve.api as A  # noqa: E402
import serve.engine as E  # noqa: E402
from serve import dashdata as dd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = str(ROOT / "serve" / "dashboard.py")
NAMES, _ = T.load_channels()


class GetOnly:
    """What the dashboard may use of an HTTP client: get."""

    def __init__(self, c):
        self._c = c

    def get(self, *a, **k):
        return self._c.get(*a, **k)


def make_service(tmp_path):
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(E, "read_stats", T.fake_read_stats)
        root, model, mean, std = T.make_root(tmp_path)
        eng = E.Engine.from_files(root, db_path=tmp_path / "s.sqlite", logs_dir=tmp_path / "logs", device="cpu", build_model=T.build_toy_from_spec)
    finally:
        mp.undo()
    app = A.create_app(eng)
    return eng, TestClient(app)


def upload(tc, aircraft, seed, flight_id, t=300):
    x = T.synth_flight(seed, t=t)
    csv = pd.DataFrame(x, columns=NAMES).to_csv(index=False).encode("utf-8")
    r = tc.post(f"/v1/aircraft/{aircraft}/flights", files={"file": ("f.csv", csv)}, data={"flight_id": flight_id})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p10d")
    eng, tc = make_service(tmp)
    reports = {"fl0": upload(tc, "N1", 1, "fl0"), "fl1": upload(tc, "N1", 2, "fl1"), "fl2": upload(tc, "N2", 3, "fl2")}
    assert tc.post("/v1/aircraft/N3/maintenance", json={"event_time": "2026-01-01T00:00:00+00:00", "description": "oil change"}).status_code == 200  # an aircraft without a report
    return {"tc": tc, "logs": tmp / "logs", "reports": reports, "tmp": tmp}


@pytest.fixture
def app(world, monkeypatch):
    monkeypatch.setattr(dd, "default_client", lambda: dd.ApiClient("http://testserver", client=GetOnly(world["tc"])))
    monkeypatch.setenv(dd.LOGS_ENV, str(world["logs"]))
    monkeypatch.setenv(dd.ROOT_ENV, str(ROOT))
    return AppTest.from_file(SCRIPT, default_timeout=60)


def charts(at):
    """[(spec, rows)] of the Vega-Lite charts on the page, as the browser gets them. Streamlit moves a top-level `data` and the named `datasets` out of the spec into
    Arrow tables; they are put back here (`rows` is the top-level data, spec["datasets"] the named ones)."""
    import pyarrow as pa

    def table(msg):
        return pa.ipc.open_stream(msg.data).read_all().to_pylist()

    out = []
    for e in at.get("vega_lite_chart"):
        spec = json.loads(e.proto.spec)
        rows = (spec.get("data") or {}).get("values")
        if rows is None and e.proto.HasField("data"):
            rows = table(e.proto.data)
        if len(e.proto.datasets):
            spec["datasets"] = {d.name: table(d.data) for d in e.proto.datasets}
        out.append((spec, rows))
    return out


def specs(at):
    return [s for s, _ in charts(at)]


def frame(at, first_column):
    """The dataframe on the page whose first column has this name, as a pandas frame."""
    for d in at.dataframe:
        if len(d.value.columns) and d.value.columns[0] == first_column:
            return d.value
    raise AssertionError(f"no table starts with {first_column!r}: {[list(d.value.columns)[:2] for d in at.dataframe]}")


def go(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# ---------------------------------------------------------------------------------------------- the fleet page
def test_the_fleet_page_lists_every_aircraft_with_its_latest_report(app, world):
    at = app.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [h.value for h in at.header] == ["Fleet"]
    f = frame(at, "Aircraft")
    assert list(f["Aircraft"]) == ["N1", "N2", "N3"]
    assert list(f["Last flight"])[:2] == ["fl1", "fl2"] and f["Last flight"].iloc[2] == "\u2014"  # a column with a missing value is text; the missing value is a dash (P10G)
    assert f["Reports"].tolist() == [2, 1, 0]
    assert abs(float(f["Latest score"].iloc[0]) - world["reports"]["fl1"]["maintenance_score"]) < 1e-3
    assert f["Status"].iloc[0] == world["reports"]["fl1"]["validity_status"] and f["Status"].iloc[2] == "no report yet"
    m = {x.label: x.value for x in at.metric}
    assert m["Aircraft"] == "3" and m["no report yet"] == "1" and sum(int(m[s]) for s in dd.STATUSES) == 2
    assert any("Data: the API at http://testserver" in c.value for c in at.sidebar.caption)


def test_the_sidebar_shows_the_health_of_the_service(app, world):
    at = app.run()
    assert any(c.value.startswith("API: ok; model ") and "; 3 aircraft." in c.value for c in at.sidebar.caption)


# ---------------------------------------------------------------------------------------------- the aircraft page
def test_the_aircraft_page_draws_the_timeline_and_the_flight(app, world):
    at = go(app.run(), "Aircraft")
    assert at.selectbox[0].value == "N1" and at.selectbox[0].options == ["N1", "N2", "N3"]
    assert at.selectbox[1].options == ["fl1", "fl0"]  # the newest first
    ch = charts(at)
    sp = [c[0] for c in ch]
    timeline_rows = ch[0][1]
    assert [r["flight_id"] for r in timeline_rows] == ["fl0", "fl1"] and [r["n"] for r in timeline_rows] == [1, 2]
    rep = world["reports"]["fl1"]
    assert at.info[0].value == rep["summary"]  # the text of the report, as it is
    m = {x.label: x.value for x in at.metric}
    assert m["Reports"] == "2" and m["Last flight"] == "fl1" and m["Embeddings kept"] == "2 of 50" and m["Score"] == f"{rep['maintenance_score']:.3f}"
    assert m["Validity status"] == rep["validity_status"] and m["Flag raised"] == ("yes" if rep["binary_flag"]["value"] else "no")
    att = [rows for s, rows in ch if s.get("encoding", {}).get("y", {}).get("field") == "group"]
    assert len(att) == 1 and [r["share"] for r in att[0]] == [round(rep["validity_evidence"]["attribution"][g], 4) for g in dd.GROUPS]
    sensors = [s for s in sp if "datasets" in s]
    top = rep["validity_evidence"]["attribution"]["top_channels"]
    assert [s["layer"][1]["encoding"]["y"]["title"] for s in sensors] == top  # the top attributed channels, in the order of the report
    for s in sensors:
        assert s["datasets"]["bands"] == [{"phase": p["phase"], "start_s": float(p["start_s"]), "end_s": float(p["end_s"])} for p in rep["phases"]]
        assert len(s["datasets"]["series"]) > 0


def test_the_choice_of_flight_and_of_channels_changes_the_charts(app, world):
    at = go(app.run(), "Aircraft")
    at.selectbox[1].set_value("fl0").run()
    assert not at.exception
    assert at.info[0].value == world["reports"]["fl0"]["summary"]
    at.multiselect[0].set_value([NAMES[0], NAMES[5]]).run()
    assert not at.exception
    sensors = [s for s in specs(at) if "datasets" in s]
    assert [s["layer"][1]["encoding"]["y"]["title"] for s in sensors] == [NAMES[0], NAMES[5]]
    x_len = len(sensors[0]["datasets"]["series"])
    assert 0 < x_len <= 300


def test_the_aircraft_page_for_another_aircraft(app, world):
    at = go(app.run(), "Aircraft")
    at.selectbox[0].set_value("N2").run()
    assert not at.exception
    assert [r["flight_id"] for r in charts(at)[0][1]] == ["fl2"]
    assert at.info[0].value == world["reports"]["fl2"]["summary"]


def test_an_aircraft_without_a_report_says_so(app, world):
    at = go(app.run(), "Aircraft")
    at.selectbox[0].set_value("N3").run()
    assert not at.exception
    assert any(i.value == dd.TEXT["no_reports"] for i in at.info)
    m = {x.label: x.value for x in at.metric}
    assert m["Reports"] == "0" and m["Maintenance events"] == "1"
    assert specs(at) == []


def test_a_flight_without_a_log_file_says_so_and_still_shows_the_report(app, world, monkeypatch, tmp_path):
    monkeypatch.setenv(dd.LOGS_ENV, str(tmp_path / "empty"))
    at = go(app.run(), "Aircraft")
    assert any(i.value == dd.TEXT["no_log"].format(where=tmp_path / "empty") for i in at.info)
    assert not at.multiselect
    assert at.info[0].value == world["reports"]["fl1"]["summary"]  # the rest of the page is there
    assert len(specs(at)) >= 2  # the timeline and the attribution


def test_a_log_that_cannot_be_read_is_a_warning_not_a_crash(app, world, monkeypatch, tmp_path):
    (tmp_path / "N1").mkdir()
    (tmp_path / "N1" / "fl1.npz").write_bytes(b"junk")
    monkeypatch.setenv(dd.LOGS_ENV, str(tmp_path))
    at = go(app.run(), "Aircraft")
    assert any("cannot be read" in w.value for w in at.warning)


# ---------------------------------------------------------------------------------------------- the audit page
def test_the_audit_page_shows_the_records_as_they_are(app):
    at = go(app.run(), "Audit")
    audit = dd.load_audit(ROOT)
    r81 = audit["r81"]["widened"]
    f = frame(at, "Expected")
    for _, row in f.iterrows():
        for s in dd.STATUSES:
            assert row[s] == r81["confusion"][row["Expected"]][s]
    m = {x.label: x.value for x in at.metric}
    assert m["Shortcut instances found"] == f"{r81['shortcut']['hit']} of {r81['shortcut']['n']}"
    assert m["False alarms on genuine instances"] == f"{r81['genuine']['false_alarm']} of {r81['genuine']['n']}"
    folds = frame(at, "Fold")
    assert len(folds) == len(audit["clean"]["folds"])
    classes = next(t.value for t in at.table if t.value.columns[0] == "Class")  # a wrapping table since P10.H (DEC-82): a cell of a dataframe cut the verdicts
    assert len(classes) == len(audit["clean"]["by_class"])
    assert [h.value for h in at.subheader] == ["Induced-failure suite: confusion matrix", "Clean audit of the DEV folds: binary task",
                                              "Clean audit of the DEV folds: per issue class", "Status of the DEV flights"]
    captions = " ".join(c.value for c in at.caption)
    assert dd.TEXT["audit_in_sample"] in captions and dd.TEXT["audit_reading"] in captions and dd.TEXT["audit_fold_note"] in captions


def test_the_audit_page_says_what_is_missing(app, monkeypatch, tmp_path):
    monkeypatch.setenv(dd.ROOT_ENV, str(tmp_path))
    at = go(app.run(), "Audit")
    assert any("not in" in e.value and "docs/results/P8_clean.json" in e.value for e in at.error)


# ---------------------------------------------------------------------------------------------- the service is not there
class Down:
    base_url = "http://down:1"

    def get(self, *a, **k):
        raise ConnectionError("refused")


def test_an_api_that_is_down_is_said_on_every_page_that_needs_it_and_the_audit_page_still_works(world, monkeypatch):
    monkeypatch.setattr(dd, "default_client", lambda: dd.ApiClient("http://down:1", client=Down()))
    monkeypatch.setenv(dd.ROOT_ENV, str(ROOT))
    at = AppTest.from_file(SCRIPT, default_timeout=60).run()
    assert not at.exception
    assert any("cannot be reached" in e.value and "http://down:1" in e.value for e in at.error)
    assert any("cannot be reached" in c.value for c in at.sidebar.caption)
    go(at, "Aircraft")
    assert any("cannot be reached" in e.value for e in at.error)
    go(at, "Audit")
    assert not at.error and len(at.dataframe) >= 4


def test_an_empty_fleet_says_so(tmp_path, monkeypatch):
    eng, tc = make_service(tmp_path)
    monkeypatch.setattr(dd, "default_client", lambda: dd.ApiClient("http://testserver", client=GetOnly(tc)))
    monkeypatch.setenv(dd.LOGS_ENV, str(tmp_path / "logs"))
    at = AppTest.from_file(SCRIPT, default_timeout=60).run()
    assert not at.exception and any(i.value == dd.TEXT["no_aircraft"] for i in at.info)
    go(at, "Aircraft")
    assert any(i.value == dd.TEXT["no_aircraft"] for i in at.info)
