"""P10C: serve/api.py (P10.4 to P10.7) with FastAPI's TestClient: G10.2 (upload, stream, maintenance, fleet, health) and G10.3 over HTTP.

The model is the toy of p10c_toy.py; every other part is the real code of the repository (StreamingModel, PhaseMachine, prepare_input, conformal code, issue map,
envelope checker, report assembly, state store)."""
import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import p10c_toy as T
import serve.api as A
import serve.engine as E
from grounding import report as rp

NAMES, _ = T.load_channels()


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "read_stats", T.fake_read_stats)
    root, model, mean, std = T.make_root(tmp_path)
    eng = E.Engine.from_files(root, db_path=tmp_path / "s.sqlite", logs_dir=tmp_path / "logs", device="cpu", build_model=T.build_toy_from_spec)
    app = A.create_app(eng)

    class S:
        pass

    s = S()
    s.eng, s.app, s.client, s.tmp = eng, app, TestClient(app), tmp_path
    return s


def csv_of(x):
    return pd.DataFrame(x, columns=NAMES).to_csv(index=False).encode("utf-8")


def parquet_of(x):
    buf = io.BytesIO()
    pd.DataFrame(x, columns=NAMES).to_parquet(buf)
    return buf.getvalue()


def upload(c, aircraft, x, name="flight.csv", data=None, **form):
    data = csv_of(x) if data is None else data
    return c.post(f"/v1/aircraft/{aircraft}/flights", files={"file": (name, data)}, data=form)


def row_msg(r):
    return json.dumps([None if not np.isfinite(v) else float(v) for v in r])


def rel_err(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-8))


def drain_until(ws, kind):
    """Messages until one of this type arrives."""
    seen = []
    while True:
        m = ws.receive_json()
        seen.append(m)
        if m["type"] == kind:
            return seen


def expect_close(ws, code):
    with pytest.raises(WebSocketDisconnect) as e:
        ws.receive_json()
    assert e.value.code == code


# ---------------------------------------------------------------------------------------------- health and fleet
def test_health_says_what_is_loaded(svc):
    r = svc.client.get("/v1/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok" and h["n_aircraft"] == 0 and h["model_version"] == svc.eng.model_version and h["device"] == "cpu"
    assert h["service_constants"]["WS_SCORE_INTERVAL_S"] == 10 and h["class_audit_source"]["rule"].startswith("least favourable")
    assert h["conformal"]["alpha"] == 0.1 and len(h["class_audit_source"]["folds"]) == 4


def test_health_is_503_when_the_store_fails_its_check(svc, monkeypatch):
    monkeypatch.setattr(svc.eng.store, "integrity_ok", lambda: False)
    r = svc.client.get("/v1/health")
    assert r.status_code == 503 and r.json()["status"] == "degraded"


def test_fleet_is_empty_then_lists_the_aircraft(svc):
    assert svc.client.get("/v1/fleet").json() == {"aircraft": []}
    upload(svc.client, "N2", T.synth_flight(1, t=60))
    upload(svc.client, "N1", T.synth_flight(2, t=60))
    f = svc.client.get("/v1/fleet").json()["aircraft"]
    assert [a["aircraft_id"] for a in f] == ["N1", "N2"] and all(a["n_flights"] == 1 and a["validity_status"] in ("VALIDATED", "CONTEXT-DRIVEN", "INCONCLUSIVE") for a in f)
    assert all(a["model_version"] == svc.eng.model_version and a["live_flight_id"] is None for a in f)


# ---------------------------------------------------------------------------------------------- upload (P10.4, P10.5)
def test_upload_returns_the_flight_report(svc):
    x = T.synth_flight(3, t=200)
    r = upload(svc.client, "N1", x, name="my-flight.csv")
    assert r.status_code == 200 and r.headers["content-type"] == "application/json" and float(r.headers["X-Processing-Seconds"]) > 0
    rep = rp.FlightReport.model_validate_json(r.text)
    assert rep.flight_id == "my-flight" and rep.aircraft_id == "N1" and rep.model_version == svc.eng.model_version and rp.check_status(rep) == []
    assert svc.eng.store.get_report("N1", "my-flight") == rep
    got = svc.client.get("/v1/aircraft/N1/reports").json()
    assert got["n_reports"] == 1 and got["reports"][0] == json.loads(r.text)


def test_upload_takes_the_flight_id_from_the_form_and_parquet_too(svc):
    x = T.synth_flight(3, t=100)
    a = upload(svc.client, "N1", x, name="a.parquet", data=parquet_of(x), flight_id="given-id")
    assert a.status_code == 200 and a.json()["flight_id"] == "given-id"
    b = upload(svc.client, "N1", x, name="no suffix", data=csv_of(x))
    assert b.status_code == 200 and len(b.json()["flight_id"]) == 16
    c = upload(svc.client, "N2", x, name="renamed.bin", data=parquet_of(x))  # parquet by its magic bytes
    assert c.status_code == 200 and c.json()["flight_id"] == "renamed.bin"


def test_missing_channels_give_422_with_the_list_and_store_nothing(svc):
    df = pd.DataFrame(T.synth_flight(3, t=50), columns=NAMES).drop(columns=["IAS", "E1 OilT"])
    r = upload(svc.client, "N9", None, data=df.to_csv(index=False).encode())
    assert r.status_code == 422
    d = r.json()["detail"]
    assert d["missing_channels"] == [c for c in NAMES if c in ("IAS", "E1 OilT")] and "2 of 23" in d["message"]
    assert svc.client.get("/v1/aircraft/N9/state").status_code == 404
    assert not list(svc.eng.logs_dir.glob("**/*.npz"))


def test_other_upload_errors_are_422(svc):
    x = T.synth_flight(3, t=50)
    assert upload(svc.client, "N1", x, data=b"").status_code == 422
    bad = pd.DataFrame(x, columns=NAMES).astype(object)
    bad.loc[2, "IAS"] = "fast"
    r = upload(svc.client, "N1", None, data=bad.to_csv(index=False).encode())
    assert r.status_code == 422 and "not a number" in r.json()["detail"]["message"]
    assert upload(svc.client, "N1", x, flight_id="bad id!").status_code == 422
    assert upload(svc.client, "bad id", x).status_code == 422
    for dots in ("..", "."):  # legal ids of the store, but folder names in the logs: refused before any file is made
        assert upload(svc.client, "N1", x, flight_id=dots).status_code == 422
        assert svc.client.post(f"/v1/aircraft/{dots.replace('.', '%2E')}/flights", files={"file": ("f.csv", b"x")}).status_code == 422
    assert not any(p.name.endswith(".npz") for p in svc.eng.logs_dir.parent.iterdir() if p.is_file())  # nothing was written above the logs folder
    assert svc.client.post("/v1/aircraft/N1/flights").status_code == 422  # no file
    svc.eng.max_rows = 40
    r = upload(svc.client, "N1", x)
    assert r.status_code == 422 and "50 rows" in r.json()["detail"]["message"]
    assert svc.client.get("/v1/aircraft/N1/state").status_code == 404 and not list(svc.eng.logs_dir.glob("**/*.npz"))


def test_a_flight_with_a_report_gives_409_before_any_computation(svc, monkeypatch):
    x = T.synth_flight(3, t=80)
    assert upload(svc.client, "N1", x, flight_id="f1").status_code == 200
    calls = []
    monkeypatch.setattr(svc.eng, "process_upload", lambda *a, **k: calls.append(a))
    r = upload(svc.client, "N1", x, flight_id="f1")
    assert r.status_code == 409 and "report already" in r.json()["detail"] and calls == []
    assert svc.client.get("/v1/aircraft/N1/reports").json()["n_reports"] == 1
    monkeypatch.undo()
    assert upload(svc.client, "N2", x, flight_id="f1").status_code == 200  # the same id of another aircraft is another flight


def test_unknown_aircraft_is_404_on_the_read_endpoints(svc):
    assert svc.client.get("/v1/aircraft/NOPE/state").status_code == 404
    assert svc.client.get("/v1/aircraft/NOPE/reports").status_code == 404
    assert svc.client.get("/v1/aircraft/bad id/state").status_code == 422


def test_reports_are_paged_newest_first(svc):
    for i in range(5):
        assert upload(svc.client, "N1", T.synth_flight(i, t=40), flight_id=f"f{i}").status_code == 200
    g = svc.client.get("/v1/aircraft/N1/reports", params={"limit": 2, "offset": 1}).json()
    assert g["n_reports"] == 5 and g["limit"] == 2 and g["offset"] == 1 and [r["flight_id"] for r in g["reports"]] == ["f3", "f2"]
    g = svc.client.get("/v1/aircraft/N1/reports", params={"newest_first": "false", "limit": 3}).json()
    assert [r["flight_id"] for r in g["reports"]] == ["f0", "f1", "f2"]
    for bad in ({"limit": 0}, {"limit": 1001}, {"offset": -1}):
        assert svc.client.get("/v1/aircraft/N1/reports", params=bad).status_code == 422


def test_state_of_an_aircraft(svc):
    upload(svc.client, "N1", T.synth_flight(3, t=60), flight_id="f1")
    s = svc.client.get("/v1/aircraft/N1/state").json()
    assert s["n_flights"] == 1 and s["last_flight_id"] == "f1" and s["live"] is None and s["n_embeddings"] == 1 and s["embedding_dim"] == 8
    assert s["model_version"] == svc.eng.model_version and s["stream_active"] is False and "bundle" not in json.dumps(s)


# ---------------------------------------------------------------------------------------------- maintenance (P10.7)
def test_maintenance_stores_the_event(svc):
    upload(svc.client, "N1", T.synth_flight(3, t=60), flight_id="f1")
    r = svc.client.post("/v1/aircraft/N1/maintenance", json={"event_time": "2026-11-20T08:30:00+00:00", "description": "replaced oil filter"})
    assert r.status_code == 200
    e = r.json()
    assert e["aircraft_id"] == "N1" and e["description"] == "replaced oil filter" and e["event_time"].startswith("2026-11-20T08:30:00") and e["cleared_live_state"] is False
    s = svc.client.get("/v1/aircraft/N1/state").json()
    assert s["n_maintenance"] == 1 and s["n_flights"] == 1 and s["n_embeddings"] == 1  # reports and R stay (D2)
    r2 = svc.client.post("/v1/aircraft/N1/maintenance", json={})  # the time of the request, no text
    assert r2.status_code == 200 and r2.json()["description"] == "" and r2.json()["event_time"]
    assert svc.client.get("/v1/fleet").json()["aircraft"][0]["last_maintenance_time"] == r2.json()["event_time"]


def test_maintenance_errors(svc):
    c = svc.client
    assert c.post("/v1/aircraft/N1/maintenance", json={"description": "x" * 501}).status_code == 422
    assert c.post("/v1/aircraft/N1/maintenance", json={"event_time": "yesterday"}).status_code == 422
    assert c.post("/v1/aircraft/bad id/maintenance", json={}).status_code == 422
    assert c.post("/v1/aircraft/N1/maintenance", json={"description": 5}).status_code == 422
    assert c.post("/v1/aircraft/N1/maintenance").status_code == 422
    assert c.get("/v1/aircraft/N1/state").status_code == 404  # no refused event made an aircraft


# ---------------------------------------------------------------------------------------------- stream (P10.6)
def stream_all(client, aircraft, x, flight_id, as_object=False, end="end_of_flight"):
    with client.websocket_connect(f"/v1/aircraft/{aircraft}/stream?flight_id={flight_id}") as ws:
        ready = ws.receive_json()
        msgs = [ready]
        for r in x:
            if as_object:
                ws.send_text(json.dumps({c: (None if not np.isfinite(v) else float(v)) for c, v in zip(NAMES, r)}))
            else:
                ws.send_text(row_msg(r))
        ws.send_text(end)
        msgs += drain_until(ws, "report")
        expect_close(ws, 1000)
    return msgs


def test_the_stream_sends_ready_scores_and_the_report(svc):
    x = T.synth_flight(4, t=125)
    msgs = stream_all(svc.client, "N1", x, "s1")
    ready, scores, report = msgs[0], [m for m in msgs if m["type"] == "score"], msgs[-1]
    assert ready == {"type": "ready", "flight_id": "s1", "aircraft_id": "N1", "channels": NAMES, "score_interval_s": 10}
    assert [m["step"] for m in scores] == list(range(10, 121, 10)) and all(0.0 <= m["maintenance_score"] <= 1.0 for m in scores)
    assert report["type"] == "report" and rp.FlightReport.model_validate(report["report"]).flight_id == "s1"
    assert svc.eng.store.get_report("N1", "s1").to_dict() == report["report"]
    assert svc.eng.store.get_live("N1") is None and svc.eng.store.count_reports("N1") == 1 and not svc.eng.stream_active("N1")


def test_the_last_score_is_the_score_of_the_report_if_the_flight_ends_on_the_interval(svc):
    x = T.synth_flight(4, t=60)
    msgs = stream_all(svc.client, "N1", x, "s1")
    last = [m for m in msgs if m["type"] == "score"][-1]
    assert last["step"] == 60 and abs(last["maintenance_score"] - msgs[-1]["report"]["maintenance_score"]) < 1e-12


def test_a_row_can_be_an_object_and_the_end_can_be_json(svc):
    x = T.synth_flight(4, t=30)
    a = stream_all(svc.client, "A", x, "same", as_object=True, end='{"type": "end_of_flight"}')
    b = stream_all(svc.client, "B", x, "same")
    assert a[-1]["report"] == {**b[-1]["report"], "aircraft_id": "A"}


def test_the_stream_gives_the_same_report_as_the_upload_g10_3(svc):
    x = T.synth_flight(5, t=300)
    up = upload(svc.client, "UP", x, flight_id="same")
    st = stream_all(svc.client, "ST", x, "same")[-1]["report"]
    assert up.status_code == 200 and {**up.json(), "aircraft_id": 0} == {**st, "aircraft_id": 0}
    r_up = svc.eng.store.get_embeddings("UP")[1][0]
    r_st = svc.eng.store.get_embeddings("ST")[1][0]
    assert rel_err(r_st, r_up) <= 1.0e-3  # TOL_REL_EQUIV of the PLAN
    assert np.array_equal(r_st, r_up)


def test_the_stream_without_a_flight_id_makes_one(svc):
    with svc.client.websocket_connect("/v1/aircraft/N1/stream") as ws:
        ready = ws.receive_json()
        assert len(ready["flight_id"]) == 16 and int(ready["flight_id"], 16) >= 0
        ws.send_text(row_msg(T.synth_flight(1, t=1)[0]))
        ws.send_text("end_of_flight")
        drain_until(ws, "report")


def test_while_a_stream_runs_the_live_state_is_visible_and_maintenance_is_refused(svc):
    x = T.synth_flight(4, t=40)
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=live1") as ws:
        ws.receive_json()
        s = svc.client.get("/v1/aircraft/N1/state").json()
        assert s["live"]["flight_id"] == "live1" and s["live"]["step_count"] == 0 and s["stream_active"] is True
        for r in x[:10]:
            ws.send_text(row_msg(r))
        assert ws.receive_json()["step"] == 10
        s = svc.client.get("/v1/aircraft/N1/state").json()
        assert s["live"]["step_count"] == 10 and s["live"]["bundle_bytes"] > 0
        assert svc.client.get("/v1/fleet").json()["aircraft"][0]["live_flight_id"] == "live1"
        m = svc.client.post("/v1/aircraft/N1/maintenance", json={"description": "in flight"})
        assert m.status_code == 409 and "stream" in m.json()["detail"]
        assert svc.client.post("/v1/aircraft/N2/maintenance", json={}).status_code == 200  # another aircraft is free
        # an upload of the same aircraft is allowed while it streams
        assert upload(svc.client, "N1", T.synth_flight(1, t=40), flight_id="other").status_code == 200
        assert svc.client.get("/v1/aircraft/N1/state").json()["live"]["flight_id"] == "live1"  # the upload did not end the live flight
    assert svc.client.get("/v1/aircraft/N1/state").json()["stream_active"] is False


def test_a_second_stream_of_the_same_aircraft_is_refused_and_the_first_goes_on(svc):
    x = T.synth_flight(4, t=20)
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=first") as ws1:
        ws1.receive_json()
        with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=second") as ws2:
            m = ws2.receive_json()
            assert m["type"] == "error" and "active already" in m["detail"]
            expect_close(ws2, 1013)
        for r in x:
            ws1.send_text(row_msg(r))
        ws1.send_text("end_of_flight")
        assert drain_until(ws1, "report")[-1]["report"]["flight_id"] == "first"
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=third") as ws3:  # the lock was given back
        assert ws3.receive_json()["type"] == "ready"


def test_a_stream_of_another_aircraft_runs_at_the_same_time(svc):
    with svc.client.websocket_connect("/v1/aircraft/A/stream?flight_id=f") as a, svc.client.websocket_connect("/v1/aircraft/B/stream?flight_id=f") as b:
        assert a.receive_json()["type"] == "ready" and b.receive_json()["type"] == "ready"


def test_a_flight_with_a_report_is_refused_on_the_stream(svc):
    upload(svc.client, "N1", T.synth_flight(1, t=40), flight_id="f1")
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=f1") as ws:
        m = ws.receive_json()
        assert m["type"] == "error" and "report already" in m["detail"]
        expect_close(ws, 1008)
    assert not svc.eng.stream_active("N1") and svc.eng.store.get_live("N1") is None


def test_bad_ids_on_the_stream_are_refused(svc):
    for path in ("/v1/aircraft/N1/stream?flight_id=bad%20id", "/v1/aircraft/N1/stream?flight_id=..", "/v1/aircraft/%2E%2E/stream"):
        with svc.client.websocket_connect(path) as ws:
            assert ws.receive_json()["type"] == "error"
            expect_close(ws, 1008)
    assert not svc.eng.stream_active("N1") and not svc.eng.stream_active("..")


@pytest.mark.parametrize("bad,msg", [
    ("not json", "not JSON"),
    ('"a string"', "JSON array or a JSON object"),
    ("[1, 2, 3]", "3 values; 23 are expected"),
    (json.dumps([True] + [1.0] * 22), "not a number or null"),
    (json.dumps(["x"] + [1.0] * 22), "not a number or null"),
    (json.dumps({"IAS": 1.0}), "lacks 22 channels"),
    ("end_of_flight please", "not JSON"),
])
def test_a_bad_message_gives_an_error_and_keeps_the_flight_state(svc, bad, msg):
    x = T.synth_flight(4, t=12)
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=f1") as ws:
        ws.receive_json()
        for r in x[:11]:
            ws.send_text(row_msg(r))
        assert ws.receive_json()["type"] == "score"
        ws.send_text(bad)
        m = ws.receive_json()
        assert m["type"] == "error" and msg in m["detail"]
        expect_close(ws, 1008)
    assert svc.eng.store.count_reports("N1") == 0
    live = svc.eng.store.get_live("N1")
    assert live["step_count"] == 11 and not svc.eng.stream_active("N1")  # the 11 good rows are kept in the checkpoint


def test_a_binary_message_and_an_end_with_no_rows_are_errors(svc):
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=f1") as ws:
        ws.receive_json()
        ws.send_bytes(b"\x00\x01")
        assert "text messages only" in ws.receive_json()["detail"]
        expect_close(ws, 1008)
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=f2") as ws:
        ws.receive_json()
        ws.send_text("end_of_flight")
        assert "no rows" in ws.receive_json()["detail"]
        expect_close(ws, 1008)
    assert svc.eng.store.count_reports("N1") == 0


def count_feeds(monkeypatch):
    """A counter of the rows that the server has processed (FlightSession.feed returned), so that a test closes a connection only after they are all processed."""
    done = {"n": 0}
    real_feed = E.FlightSession.feed

    def counting_feed(self, *a, **k):
        out = real_feed(self, *a, **k)
        done["n"] += 1
        return out

    monkeypatch.setattr(E.FlightSession, "feed", counting_feed)
    return done


def wait_until(cond, seconds=10.0):
    import time

    t0 = time.time()
    while not cond():
        assert time.time() - t0 < seconds, "timeout"
        time.sleep(0.02)


def test_a_cut_stream_keeps_a_checkpoint_and_no_report(svc, monkeypatch):
    done = count_feeds(monkeypatch)
    x = T.synth_flight(4, t=30)
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=cut") as ws:
        ws.receive_json()
        for r in x[:17]:
            ws.send_text(row_msg(r))
        assert ws.receive_json()["step"] == 10
        wait_until(lambda: done["n"] == 17)  # rows that the server has not processed when the connection ends are not kept (DEC-77 (e)): wait for all 17
    live = svc.eng.store.get_live("N1")
    # the TestClient cancels the handler when its block ends: the checkpoint at the cut (17 rows, after the one at 10) is taken in a shielded scope
    assert live["flight_id"] == "cut" and live["step_count"] == 17 and live["meta"]["rows"] == 17 and live["meta"]["model_version"] == svc.eng.model_version
    assert svc.eng.store.count_reports("N1") == 0 and not svc.eng.stream_active("N1") and not list(svc.eng.logs_dir.glob("**/*.npz"))
    # the flight id can be used again (it has no report); a new stream starts from a zero state (no resume)
    with svc.client.websocket_connect("/v1/aircraft/N1/stream?flight_id=cut") as ws:
        assert ws.receive_json()["type"] == "ready"
        assert svc.client.get("/v1/aircraft/N1/state").json()["live"]["step_count"] == 0
    # a maintenance event clears the live state of the cut flight
    ev = svc.client.post("/v1/aircraft/N1/maintenance", json={"description": "after the cut"}).json()
    assert ev["cleared_live_state"] is True and svc.eng.store.get_live("N1") is None


def test_the_stream_writes_the_flight_log(svc):
    from serve import flightlog

    x = T.synth_flight(4, t=33)
    stream_all(svc.client, "N1", x, "logged")
    xl, ch, meta = flightlog.read_log(flightlog.log_path(svc.eng.logs_dir, "N1", "logged"))
    want = x.astype(np.float32)
    want[~np.isfinite(want)] = np.nan
    assert np.array_equal(xl, want, equal_nan=True) and meta["rows"] == 33


# ---------------------------------------------------------------------------------------------- G10.2 as one lifecycle
def test_g10_2_one_aircraft_through_all_the_endpoints(svc):
    c = svc.client
    xs = [T.synth_flight(20 + i, t=120) for i in range(3)]
    assert c.get("/v1/health").status_code == 200
    assert upload(c, "N172", xs[0], flight_id="u1").status_code == 200
    assert upload(c, "N172", xs[1], flight_id="u2").status_code == 200
    st = stream_all(c, "N172", xs[2], "s1")[-1]["report"]
    assert c.post("/v1/aircraft/N172/maintenance", json={"description": "annual"}).status_code == 200
    reps = c.get("/v1/aircraft/N172/reports", params={"newest_first": "false"}).json()
    assert [r["flight_id"] for r in reps["reports"]] == ["u1", "u2", "s1"] and reps["reports"][2] == st
    for r in reps["reports"]:
        assert rp.check_status(rp.FlightReport.model_validate(r)) == [] and r["model_version"] == svc.eng.model_version
    s = c.get("/v1/aircraft/N172/state").json()
    assert s["n_flights"] == 3 and s["n_maintenance"] == 1 and s["live"] is None and s["n_embeddings"] == 3
    f = c.get("/v1/fleet").json()["aircraft"]
    assert len(f) == 1 and f[0]["last_flight_id"] == "s1" and f[0]["n_flights"] == 3 and f[0]["maintenance_score"] == st["maintenance_score"]
    assert c.get("/v1/health").json()["n_aircraft"] == 1


def test_the_openapi_description_lists_the_endpoints_of_context_11_3(svc):
    paths = svc.client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/v1/aircraft/{aircraft_id}/flights", "/v1/aircraft/{aircraft_id}/maintenance", "/v1/aircraft/{aircraft_id}/state",
                          "/v1/aircraft/{aircraft_id}/reports", "/v1/fleet", "/v1/health"}  # the WebSocket route is not in OpenAPI
    routes = {getattr(r, "path", None) for r in svc.app.routes}
    assert "/v1/aircraft/{aircraft_id}/stream" in routes


def test_the_message_parser():
    ch = ["a", "b"]
    assert A.parse_message("end_of_flight", ch) == A.END and A.parse_message("  end_of_flight\n", ch) == A.END
    assert A.parse_message('{"type": "end_of_flight"}', ch) == A.END
    assert A.parse_message("[1, null]", ch) == [1.0, None] and A.parse_message('{"b": 2, "a": null, "extra": 5}', ch) == [None, 2.0]
    assert A.parse_message("[NaN, 1]", ch)[0] != A.parse_message("[NaN, 1]", ch)[0]  # a NaN stays a NaN (it is a missing value later)
    for bad in ("[1]", "[1, 2, 3]", '{"a": 1}', "3", "null", '{"type": "end_of_flight", "x": 1}', "[true, 1]", '["1", 2]', "[[1], 2]"):
        with pytest.raises(A.RowError):
            A.parse_message(bad, ch)


# ---------------------------------------------------------------------------------------------- the real server (uvicorn) and a real WebSocket client
@pytest.fixture
def live_server(svc):
    import socket
    import threading
    import time

    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(svc.app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t0 = time.time()
    while not server.started:
        assert time.time() - t0 < 20, "the server did not start"
        time.sleep(0.05)
    yield svc, port
    server.should_exit = True
    th.join(timeout=20)


def wait_for(cond, seconds=10.0):
    import time

    t0 = time.time()
    while not cond():
        assert time.time() - t0 < seconds, "timeout"
        time.sleep(0.05)


def test_real_server_a_whole_flight_over_a_websocket_and_over_http(live_server):
    import httpx
    from websockets.exceptions import ConnectionClosedOK
    from websockets.sync.client import connect

    svc, port = live_server
    x = T.synth_flight(6, t=130)
    with connect(f"ws://127.0.0.1:{port}/v1/aircraft/S1/stream?flight_id=same") as ws:
        assert json.loads(ws.recv())["type"] == "ready"
        for r in x:
            ws.send(row_msg(r))
        ws.send("end_of_flight")
        msgs = []
        with pytest.raises(ConnectionClosedOK) as closed:
            while True:
                msgs.append(json.loads(ws.recv()))
        assert closed.value.rcvd.code == 1000
    assert [m["step"] for m in msgs if m["type"] == "score"] == list(range(10, 131, 10)) and msgs[-1]["type"] == "report"
    r = httpx.post(f"http://127.0.0.1:{port}/v1/aircraft/U1/flights", files={"file": ("same.csv", csv_of(x))}, timeout=60)
    assert r.status_code == 200 and {**r.json(), "aircraft_id": 0} == {**msgs[-1]["report"], "aircraft_id": 0}
    assert np.array_equal(svc.eng.store.get_embeddings("S1")[1], svc.eng.store.get_embeddings("U1")[1])
    assert httpx.get(f"http://127.0.0.1:{port}/v1/health", timeout=10).json()["status"] == "ok"


def test_real_server_a_closed_connection_keeps_the_rows_the_server_had_processed(live_server, monkeypatch):
    from websockets.sync.client import connect

    svc, port = live_server
    done = count_feeds(monkeypatch)
    x = T.synth_flight(6, t=40)
    with connect(f"ws://127.0.0.1:{port}/v1/aircraft/S2/stream?flight_id=cut") as ws:
        ws.recv()
        for r in x[:17]:
            ws.send(row_msg(r))
        wait_until(lambda: done["n"] == 17)  # rows still waiting when the close arrives are not kept (DEC-77 (e)), so the test waits here
    wait_for(lambda: not svc.eng.stream_active("S2"))
    live = svc.eng.store.get_live("S2")
    assert live["flight_id"] == "cut" and live["step_count"] == 17 and live["meta"]["rows"] == 17 and svc.eng.store.count_reports("S2") == 0
