"""P10.11 (DEC-79). scripts/e2e.py: the flights, the checks, the comparison of G10.5 and the Docker layer, tested without Docker.

The checks run against a real uvicorn server with the toy model of tests/p10c_toy.py (the real F* and the real containers run only on the user's computer).
Docker is replaced by a fake runner that records the commands, and, for the whole flow of `run`, by a fake that starts that same toy server on the ports that the script chose.
"""
from __future__ import annotations

import copy
import json
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import e2e  # noqa: E402
import p10c_toy as T  # noqa: E402
import serve.api as A  # noqa: E402
import serve.engine as E  # noqa: E402

NAMES, _ = T.load_channels()
DEV_ROWS = {4: None, 5: 650, 6: 200, 7: 700, 8: 2500, 9: 800, 10: 900}  # 4 has no file; 6 is too short; 8 is too long
HOLD = {100: 650, 101: 700}


def write_world(tmp_path):
    """A toy repository root with splits and a flight cache. Returns (root, cache_dir)."""
    root, model, mean, std = T.make_root(tmp_path)
    (root / "data" / "splits").mkdir(parents=True, exist_ok=True)
    (root / "data" / "splits" / "ngafid_splits.json").write_text(json.dumps({"dev": sorted(DEV_ROWS), "holdout": sorted(HOLD)}), encoding="utf-8")
    cache = Path(tmp_path) / "cache"
    cache.mkdir()
    for i, n in {**DEV_ROWS, **HOLD}.items():
        if n is None:
            continue
        x = T.synth_flight(i, t=n).astype(np.float32)
        np.savez(cache / f"{i}.npz", x=x, timestep=np.arange(n, dtype=np.int64))
    return root, cache


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "read_stats", T.fake_read_stats)
    root, cache = write_world(tmp_path)
    eng = E.Engine.from_files(root, db_path=tmp_path / "s.sqlite", logs_dir=tmp_path / "logs", device="cpu", build_model=T.build_toy_from_spec)
    app = A.create_app(eng)

    class W:
        pass

    w = W()
    w.root, w.cache, w.eng, w.app, w.db, w.tmp = root, cache, eng, app, tmp_path / "s.sqlite", tmp_path
    return w


def start_server(app, port=None):
    import uvicorn

    if port is None:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t0 = time.time()
    while not server.started:
        assert time.time() - t0 < 30, "the server did not start"
        time.sleep(0.05)
    return server, th, port


@pytest.fixture
def live(world):
    server, th, port = start_server(world.app)
    world.port = port
    world.url = f"http://127.0.0.1:{port}"
    yield world
    server.should_exit = True
    th.join(timeout=20)


def r_from_db(db):
    from serve.state_store import StateStore

    def read(ids):
        s = StateStore(db)
        out = {}
        for ac in ids:
            fi, r = s.get_embeddings(ac)
            out[ac] = {"flight_ids": list(fi), "R": r.astype("float64").tolist()}
        return out

    return read


def run(w, **kw):
    flights = e2e.pick_flights(w.root, w.cache)
    args = dict(api_url=w.url, root=w.root, cache_dir=w.cache, names=NAMES, flights=flights, expect={"device": "cpu"}, tol=1.0e-3, r_source=r_from_db(w.db), echo=False)
    args.update(kw)
    return e2e.run_checks(**args)


def failed(res):
    return [c["name"] for c in res["checks"] if not c["ok"]]


# ---------------------------------------------------------------------------------------------- the flights
def test_the_first_three_dev_flights_in_the_window_are_taken(world):
    f = e2e.pick_flights(world.root, world.cache)
    assert [i for i, _ in f] == [5, 7, 9]  # 4 has no file, 6 is too short, 8 is too long
    assert all(e2e.FLIGHT_ROWS[0] <= x.shape[0] <= e2e.FLIGHT_ROWS[1] and x.dtype == np.float32 and x.shape[1] == len(NAMES) for _, x in f)


def test_a_holdout_flight_is_never_opened(world, monkeypatch):
    opened = []
    real = np.load

    def spy(path, *a, **k):
        opened.append(Path(path).name)
        return real(path, *a, **k)

    monkeypatch.setattr(np, "load", spy)
    e2e.pick_flights(world.root, world.cache)
    assert opened and not ({f"{i}.npz" for i in HOLD} & set(opened))


def test_the_run_stops_when_dev_and_holdout_overlap(world):
    p = world.root / "data" / "splits" / "ngafid_splits.json"
    p.write_text(json.dumps({"dev": [5, 7, 9, 10], "holdout": [10, 100]}), encoding="utf-8")
    with pytest.raises(e2e.Stop, match="R14"):
        e2e.pick_flights(world.root, world.cache)


def test_the_run_stops_with_too_few_flights_or_no_cache(world, tmp_path):
    with pytest.raises(e2e.Stop, match="only 2 DEV flights"):
        e2e.pick_flights(world.root, world.cache, rows=(600, 750), n=3)  # flights 5 (650 rows) and 7 (700 rows) are in this window, 9 (800 rows) is not
    with pytest.raises(e2e.Stop, match="--cache-dir"):
        e2e.pick_flights(world.root, tmp_path / "nothing")


def test_rel_err_is_the_one_of_the_plan():
    a, b = np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 5.0])
    assert e2e.rel_err(a, b) == pytest.approx(1.0 / (5.0 + 1e-8))
    assert e2e.rel_err(b, b) == 0.0
    with pytest.raises(ValueError):
        e2e.rel_err(a, b[:2])


def test_a_row_message_has_null_for_a_missing_value():
    m = json.loads(e2e.row_message(np.array([1.5, np.nan, np.inf, -2.0])))
    assert m == [1.5, None, None, -2.0]


# ---------------------------------------------------------------------------------------------- the checks against a real server
def test_all_checks_pass_against_a_real_server(live):
    res = run(live)
    assert res["passed"] and failed(res) == []
    names = [c["name"] for c in res["checks"]]
    assert sum(n.startswith("G10.1 schema") for n in names) == 4  # three uploads and one stream
    assert any(n.startswith("equivalence: R") for n in names) and any(n.startswith("stored:") for n in names) and "fleet: both aircraft, with the status of their latest report" in names
    assert [f["master_index"] for f in res["flights"]] == [5, 7, 9] and all(f["split"] == "dev" for f in res["flights"])
    assert sorted(res["r"]) == ["e2e-5", "e2e-7", "e2e-9"] and all(len(v) == live.eng.store.get_embeddings("E2E-UP")[1].shape[1] for v in res["r"].values())
    assert len(res["timings_s"]["upload_wall"]) == 3 and all(v > 0 for v in res["timings_s"]["upload_processing_header"]) and res["timings_s"]["stream_wall"] > 0
    assert res["health"]["device"] == "cpu" and res["health"]["model_version"] == live.eng.model_version
    assert res["stream_vs_upload_R_rel_err"] <= 1.0e-3


def test_g101_the_schema_check_accepts_a_real_report_and_refuses_a_damaged_one(live):
    """G10.1 can fail: a report with a field removed, a field of the wrong type, or text that is not JSON is refused by validate_schema."""
    run(live)
    good = live.eng.store.list_reports("E2E-UP")[0].model_dump_json()
    assert e2e.validate_schema(good) == ""
    d = json.loads(good)
    gone = {k: v for k, v in d.items() if k != "maintenance_score"}
    assert "maintenance_score" in e2e.validate_schema(json.dumps(gone))
    assert e2e.validate_schema(json.dumps({**d, "maintenance_score": "high"})) != ""
    assert e2e.validate_schema(json.dumps({**d, "flight_id": 7})) != ""
    assert e2e.validate_schema("not json") != "" and e2e.validate_schema("{}") != ""


def test_g101_a_report_of_the_service_that_does_not_agree_with_the_schema_fails_the_run(live, monkeypatch):
    real = e2e.validate_schema
    monkeypatch.setattr(e2e, "validate_schema", lambda text: real(json.dumps({k: v for k, v in json.loads(text).items() if k != "summary"})))
    res = run(live)
    assert not res["passed"] and sum(n.startswith("G10.1 schema") for n in failed(res)) == 4


def test_the_stored_reports_are_the_four_that_were_checked(live):
    run(live)
    store = live.eng.store
    assert store.count_reports("E2E-UP") == 3 and store.count_reports("E2E-STREAM") == 1
    assert [r.flight_id for r in store.list_reports("E2E-STREAM")] == ["e2e-5"]


def test_a_wrong_model_version_in_the_repository_fails_health_and_identity(live, tmp_path):
    import shutil

    other = tmp_path / "other_root"
    shutil.copytree(live.root, other)
    man = json.loads((other / "weights" / "MANIFEST.json").read_text(encoding="utf-8"))
    man["models"]["Fstar"]["sha256"] = "0" * 64
    (other / "weights" / "MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")
    res = run(live, root=other)
    f = failed(res)
    assert not res["passed"]
    assert any(n.startswith("health: model_version") for n in f) and any(n.startswith("identity:") for n in f)


def test_a_wrong_device_is_a_failed_check(live):
    res = run(live, expect={"device": "cuda", "backend": "fused"})
    f = failed(res)
    assert not res["passed"] and "health: device is cuda" in f and "health: backend is fused" in f


def test_an_upload_that_the_service_refuses_fails_and_does_not_crash(live, monkeypatch):
    def boom(*a, **k):
        raise E.EngineError("made-up refusal")

    monkeypatch.setattr(live.eng, "process_upload", boom)
    res = run(live)
    assert not res["passed"] and sum(n.startswith("upload e2e-") for n in failed(res)) == 3


def test_reports_that_are_not_what_was_stored_fail(live, monkeypatch):
    monkeypatch.setattr(live.eng.store, "list_reports", lambda *a, **k: [])
    res = run(live)
    assert not res["passed"] and any(n.startswith("stored:") for n in failed(res))


def test_an_R_that_differs_between_stream_and_upload_fails(live):
    good = r_from_db(live.db)

    def bad(ids):
        out = copy.deepcopy(good(ids))
        out["E2E-STREAM"]["R"][0][0] += 0.5
        return out

    res = run(live, r_source=bad)
    assert not res["passed"] and "equivalence: R, stream against upload (G10.3 through the containers)" in failed(res)


def test_an_R_that_is_missing_for_a_flight_fails(live):
    good = r_from_db(live.db)

    def short(ids):
        out = good(ids)
        out["E2E-UP"]["flight_ids"], out["E2E-UP"]["R"] = out["E2E-UP"]["flight_ids"][:2], out["E2E-UP"]["R"][:2]
        return out

    res = run(live, r_source=short)
    assert not res["passed"] and any(n.startswith("R: one stored representation") for n in failed(res))


def test_the_streamlit_dashboard_checks_still_pass_and_fail_when_asked_for(live):  # DEC-85: the images run the web UI; these are the checks of the first run
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok" if self.path.endswith("/_stcore/health") else b"<html></html>")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = run(live, dashboard_url=f"http://127.0.0.1:{srv.server_port}", dashboard_kind="streamlit")
        assert res["passed"] and any(c["name"].startswith("dashboard: /_stcore/health") and c["ok"] for c in res["checks"])
    finally:
        srv.shutdown()
    res = run(live, dashboard_url="http://127.0.0.1:1", dashboard_kind="streamlit")  # nothing listens there
    assert not res["passed"] and any(n.startswith("dashboard:") for n in failed(res))



# ---------------------------------------------------------------------------------------------- DEC-85: the web UI is the dashboard of the images
def webui_server(w, api_url=None):
    """The real web UI (serve/webui) on a free port, reading the toy service of the world. Returns (server, thread, url)."""
    from serve import dashdata as dd
    from serve.webui.app import create_app

    ui = create_app(dd.ApiClient(api_url or w.url), logs=w.tmp / "logs", root=w.root, engineering=None)
    server, th, port = start_server(ui)
    return server, th, f"http://127.0.0.1:{port}"


def stop_server(server, th):
    server.should_exit = True
    th.join(timeout=20)


def test_the_web_ui_checks_pass_against_the_real_web_ui(live):
    server, th, url = webui_server(live)
    try:
        res = run(live, dashboard_url=url)
    finally:
        stop_server(server, th)
    names = [c["name"] for c in res["checks"] if c["name"].startswith("web UI:")]
    assert res["passed"], failed(res)
    assert len(names) == 6 and not any(c["name"].startswith("dashboard:") for c in res["checks"]), names  # healthz, page, fleet, two aircraft, a 404


def test_the_web_ui_checks_fail_when_nothing_answers(live):
    res = run(live, dashboard_url="http://127.0.0.1:1")
    f = failed(res)
    assert not res["passed"] and "web UI: /healthz" in f and any(n.startswith("web UI: the fleet screen") for n in f)


def test_the_web_ui_checks_fail_when_the_ui_shows_a_state_that_the_service_did_not_report(live, monkeypatch):
    from serve.webui import viewmodel as V

    monkeypatch.setattr(V, "state_code", lambda *a, **k: "awaiting")  # a UI that shows every aircraft as waiting
    server, th, url = webui_server(live)
    try:
        res = run(live, dashboard_url=url)
    finally:
        stop_server(server, th)
    f = failed(res)
    assert not res["passed"] and any(n.startswith("web UI: the fleet screen") for n in f) and any(n.startswith("web UI: the screen of E2E-UP") for n in f)


def test_the_web_ui_checks_fail_when_the_ui_reads_another_service(live, tmp_path):
    # a web UI whose service is not the one under test: it cannot show the aircraft of this run
    server, th, url = webui_server(live, api_url="http://127.0.0.1:1")
    try:
        res = run(live, dashboard_url=url)
    finally:
        stop_server(server, th)
    assert not res["passed"] and any(n.startswith("web UI: the fleet screen") for n in failed(res))


def test_the_streamlit_checks_are_not_run_for_the_web_ui_and_the_web_ui_checks_are_not_run_without_an_address(live):
    res = run(live)  # no dashboard address: no dashboard check at all
    assert res["passed"] and not any(c["name"].startswith(("web UI:", "dashboard:")) for c in res["checks"])


# ---------------------------------------------------------------------------------------------- DEC-85: web_ui_checks against a made-up web UI (every state, every way to be wrong)
class _Resp:
    def __init__(self, status=200, body=None, text=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = text if text is not None else json.dumps(body)

    def json(self):
        return self._body


class _UI:
    """A stand-in web UI: a table from path to response. Answers 404 to a path that is not in it, and records every path that was asked (GET is the only method it has)."""

    def __init__(self, routes):
        self.routes, self.asked = routes, []

    def get(self, url, **kw):
        path = "/" + url.split("//", 1)[1].split("/", 1)[1]
        self.asked.append(path)
        return self.routes.get(path, _Resp(404, {}))


def _rep(flag, status, score):
    return {"binary_flag": {"value": flag}, "validity_status": status, "maintenance_score": score}


FLIGHTS3 = [(5, None), (7, None), (9, None)]  # only the ids are read: the latest uploaded flight is e2e-9
LATEST = {e2e.AIRCRAFT_UP: "e2e-9", e2e.AIRCRAFT_STREAM: "5"}


def _good_ui(parsed, **change):
    """The routes of a web UI that shows what the service reported; `change` replaces one route (by a key of the table below) to make it wrong."""
    code = lambda r: "no_flag" if not r["binary_flag"]["value"] else "attention" if r["validity_status"] == "VALIDATED" else "caution"  # noqa: E731  the rule of DEC-83 (d), written again here
    cards = [{"id": a, "state": {"code": code(parsed[(a, f)])}} for a, f in LATEST.items()]
    r = {"/healthz": _Resp(200, {"ok": True}),
         "/": _Resp(200, text='<html><script id="boot"></script></html>', headers={"content-security-policy": "default-src 'self'; img-src 'self'"}),
         "/api/fleet": _Resp(200, {"cards": cards})}
    for a, f in LATEST.items():
        rep = parsed[(a, f)]
        r[f"/api/aircraft/{a}"] = _Resp(200, {"selected": f, "state": {"code": code(rep)}, "sections": {"sure": {"score": rep["maintenance_score"]}}})
    r["/api/aircraft/NO-SUCH-AIRCRAFT"] = _Resp(404, {"kind": "error"})
    r.update(change)
    return r


def _ck(routes, parsed):
    ck = e2e.Checks(echo=False)
    ui = _UI(routes)
    e2e.web_ui_checks(ck, ui, "http://ui", parsed, FLIGHTS3, LATEST[e2e.AIRCRAFT_STREAM])
    return ck, ui


STATES = [(False, "VALIDATED"), (False, "INCONCLUSIVE"), (True, "VALIDATED"), (True, "CONTEXT-DRIVEN"), (True, "INCONCLUSIVE")]


@pytest.mark.parametrize("flag,status", STATES)
def test_the_web_ui_checks_pass_for_every_state_when_the_ui_shows_what_the_service_reported(flag, status):
    parsed = {(e2e.AIRCRAFT_UP, "e2e-9"): _rep(flag, status, 0.91), (e2e.AIRCRAFT_STREAM, "5"): _rep(True, "VALIDATED", 0.42)}
    ck, ui = _ck(_good_ui(parsed), parsed)
    assert ck.passed and len(ck.rows) == 6, [r for r in ck.rows if not r["ok"]]
    assert set(ui.asked) == {"/healthz", "/", "/api/fleet", f"/api/aircraft/{e2e.AIRCRAFT_UP}", f"/api/aircraft/{e2e.AIRCRAFT_STREAM}", "/api/aircraft/NO-SUCH-AIRCRAFT"}  # nothing else was asked


def _wrong(parsed, what):
    """One thing wrong in the web UI: returns the routes and the name that must fail."""
    up, st = f"/api/aircraft/{e2e.AIRCRAFT_UP}", f"/api/aircraft/{e2e.AIRCRAFT_STREAM}"
    good = _good_ui(parsed)
    fleet = good["/api/fleet"].json()
    if what == "healthz":
        return {"/healthz": _Resp(200, {"ok": False})}, "web UI: /healthz"
    if what == "page without boot data":
        return {"/": _Resp(200, text="<html></html>", headers={"content-security-policy": "default-src 'self'"})}, "web UI: the page is served"
    if what == "page without policy":
        return {"/": _Resp(200, text='<script id="boot"></script>')}, "web UI: the page is served"
    if what == "card state":
        cards = [{**c, "state": {"code": "awaiting"}} for c in fleet["cards"]]
        return {"/api/fleet": _Resp(200, {"cards": cards})}, "web UI: the fleet screen"
    if what == "one aircraft missing from the fleet":
        return {"/api/fleet": _Resp(200, {"cards": fleet["cards"][:1]})}, "web UI: the fleet screen"
    if what == "screen state":
        v = {**good[up].json(), "state": {"code": "awaiting"}}
        return {up: _Resp(200, v)}, f"web UI: the screen of {e2e.AIRCRAFT_UP}"
    if what == "screen score":
        v = good[st].json()
        return {st: _Resp(200, {**v, "sections": {"sure": {"score": v["sections"]["sure"]["score"] + 0.01}}})}, f"web UI: the screen of {e2e.AIRCRAFT_STREAM}"
    if what == "screen shows an older flight":
        return {up: _Resp(200, {**good[up].json(), "selected": "e2e-5"})}, f"web UI: the screen of {e2e.AIRCRAFT_UP}"
    if what == "screen is an error":
        return {st: _Resp(502, {"kind": "error"})}, f"web UI: the screen of {e2e.AIRCRAFT_STREAM}"
    if what == "missing aircraft is shown":
        return {"/api/aircraft/NO-SUCH-AIRCRAFT": _Resp(200, {"kind": "aircraft"})}, "web UI: an aircraft that does not exist"
    raise AssertionError(what)


@pytest.mark.parametrize("what", ["healthz", "page without boot data", "page without policy", "card state", "one aircraft missing from the fleet", "screen state", "screen score",
                                  "screen shows an older flight", "screen is an error", "missing aircraft is shown"])
def test_each_web_ui_check_fails_when_its_own_thing_is_wrong_and_the_others_do_not(what):
    parsed = {(e2e.AIRCRAFT_UP, "e2e-9"): _rep(True, "CONTEXT-DRIVEN", 0.91), (e2e.AIRCRAFT_STREAM, "5"): _rep(True, "VALIDATED", 0.42)}
    change, name = _wrong(parsed, what)
    ck, _ = _ck(_good_ui(parsed, **change), parsed)
    bad = [r["name"] for r in ck.rows if not r["ok"]]
    assert len(bad) == 1 and bad[0].startswith(name), (what, bad)  # exactly the check that looks at that thing


def test_the_wrong_state_is_caught_for_each_state_of_the_rule():
    # the rule of DEC-83 (d): a flagged VALIDATED report is attention and not caution, a flagged CONTEXT-DRIVEN or INCONCLUSIVE one is caution and not attention, an unflagged one is no flag
    for flag, status, shown in [(True, "VALIDATED", "caution"), (True, "CONTEXT-DRIVEN", "attention"), (True, "INCONCLUSIVE", "attention"), (False, "VALIDATED", "attention"), (True, "VALIDATED", "no_flag")]:
        parsed = {(e2e.AIRCRAFT_UP, "e2e-9"): _rep(flag, status, 0.5), (e2e.AIRCRAFT_STREAM, "5"): _rep(True, "VALIDATED", 0.42)}
        routes = _good_ui(parsed)
        routes["/api/fleet"] = _Resp(200, {"cards": [{"id": e2e.AIRCRAFT_UP, "state": {"code": shown}}, {"id": e2e.AIRCRAFT_STREAM, "state": {"code": "attention"}}]})
        ck, _ = _ck(routes, parsed)
        assert not ck.passed and any(r["name"].startswith("web UI: the fleet screen") and not r["ok"] for r in ck.rows), (flag, status, shown)


def test_a_report_that_did_not_arrive_makes_its_screen_check_fail_and_does_not_crash():
    parsed = {(e2e.AIRCRAFT_UP, "e2e-9"): _rep(True, "VALIDATED", 0.9)}  # the stream failed: no report of E2E-STREAM
    routes = _good_ui({**parsed, (e2e.AIRCRAFT_STREAM, "5"): _rep(True, "VALIDATED", 0.42)})
    ck, _ = _ck(routes, parsed)
    assert not ck.passed and any(r["name"].startswith(f"web UI: the screen of {e2e.AIRCRAFT_STREAM}") and not r["ok"] for r in ck.rows)

def test_the_cli_against_a_running_service_writes_the_record(live, capsys):
    out = live.tmp / "res.json"
    rc = e2e.main(["run", "--api-url", live.url, "--db", str(live.db), "--root", str(live.root), "--cache-dir", str(live.cache), "--variant", "cpu", "--out", str(out)])
    assert rc == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["schema"] == e2e.SCHEMA and d["variant"] == "cpu" and d["mode"] == "url" and d["passed"] is True and len(d["flights"]) == 3
    assert d["tol_rel_equiv"] == 1.0e-3 and sorted(d["r"]) == ["e2e-5", "e2e-7", "e2e-9"] and "R10.1" in capsys.readouterr().out
    assert set(d["git"]) == {"commit", "tracked_files_clean", "git_dir", "root"}


def test_the_cli_without_a_db_does_not_claim_an_R_check(live):
    out = live.tmp / "res2.json"
    rc = e2e.main(["run", "--api-url", live.url, "--root", str(live.root), "--cache-dir", str(live.cache), "--out", str(out)])
    d = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0 and "r" not in d and not any("R" in c["name"].split(":")[0].split() for c in d["checks"] if c["name"].startswith("R:"))


def test_the_cli_stops_without_flights(live, capsys, tmp_path):
    rc = e2e.main(["run", "--api-url", live.url, "--root", str(live.root), "--cache-dir", str(tmp_path / "none")])
    assert rc == 3 and "STOP" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------- Compose and the prechecks (no Docker)
class FakeRun:
    """Records every command; answers from a table of (substring of the command) -> (rc, out, err)."""

    def __init__(self, answers=None):
        self.calls, self.answers = [], answers or {}

    def __call__(self, cmd, cwd=None, env=None, timeout=None):
        self.calls.append({"cmd": list(cmd), "cwd": cwd, "env": env})
        line = " ".join(cmd)
        for k, v in self.answers.items():
            if k in line:
                return v
        return 0, "", ""


INFO_OK = json.dumps({"DockerRootDir": "/var/lib/docker", "Runtimes": {"runc": {}}})


def docker_answers(info=INFO_OK):
    return {"docker --version": (0, "Docker version 29", ""), "compose version": (0, "v5", ""), "docker info": (0, info, "")}


def big_disk(path):
    class U:
        free = 100e9

    return U()


def test_the_prechecks_pass_with_a_working_docker():
    r = e2e.docker_prechecks("cpu", ROOT, run=FakeRun(docker_answers()), disk_usage=big_disk)
    assert r["docker_root"] == "/var/lib/docker" and r["free_gb"] == 100.0


@pytest.mark.parametrize("key,msg", [("docker --version", "docker is not available"), ("compose version", "docker compose is not available"), ("docker info", "daemon")])
def test_the_prechecks_stop_when_docker_is_missing_or_not_usable(key, msg):
    ans = docker_answers()
    ans[key] = (127 if key != "docker info" else 1, "", "boom")
    with pytest.raises(e2e.Stop, match=msg):
        e2e.docker_prechecks("cpu", ROOT, run=FakeRun(ans), disk_usage=big_disk)


def test_the_prechecks_stop_when_the_disk_is_nearly_full():
    class U:
        free = 5e9

    with pytest.raises(e2e.Stop, match="only 5.0 GB"):
        e2e.docker_prechecks("cpu", ROOT, run=FakeRun(docker_answers()), disk_usage=lambda p: U())
    with pytest.raises(e2e.Stop, match="the gpu variant needs 20 GB"):
        class V:
            free = 15e9

        e2e.docker_prechecks("gpu", ROOT, run=FakeRun(docker_answers(json.dumps({"DockerRootDir": "/x", "Runtimes": {"nvidia": {}, "runc": {}}}))), disk_usage=lambda p: V())


def test_the_gpu_variant_stops_without_an_nvidia_runtime_and_says_how_to_record_g105():
    with pytest.raises(e2e.Stop, match="no `nvidia` runtime") as e:
        e2e.docker_prechecks("gpu", ROOT, run=FakeRun(docker_answers()), disk_usage=big_disk)
    assert "--skipped" in str(e.value)
    r = e2e.docker_prechecks("gpu", ROOT, run=FakeRun(docker_answers(json.dumps({"DockerRootDir": "/x", "Runtimes": {"nvidia": {}, "runc": {}}}))), disk_usage=big_disk)
    assert "nvidia" in r["runtimes"]


def test_the_compose_commands_use_their_own_project_ports_and_files():
    fr = FakeRun({"config --format json": (0, json.dumps({"services": {"api": {"image": "fleetstate:cpu"}, "dashboard": {"image": "fleetstate:cpu"}}}), ""), "image inspect": (0, "1234567\n", "")})
    cp = e2e.Compose("/repo", "cpu", run=fr)
    assert cp.api_port != cp.dashboard_port
    cp.down()
    c = fr.calls[-1]
    assert c["cmd"][:5] == ["docker", "compose", "-p", "fleetstate-e2e", "-f"] and "docker/compose.yaml" in c["cmd"] and "docker/compose.gpu.yaml" not in c["cmd"]
    assert c["cmd"][-3:] == ["down", "-v", "--remove-orphans"] and c["cwd"] == "/repo"
    assert c["env"]["FLEETSTATE_API_PORT"] == str(cp.api_port) and c["env"]["FLEETSTATE_DASHBOARD_PORT"] == str(cp.dashboard_port)
    assert cp.images() == {"fleetstate:cpu": 1234567}
    g = e2e.Compose("/repo", "gpu", run=fr)
    g.down()
    assert fr.calls[-1]["cmd"].count("-f") == 2 and "docker/compose.gpu.yaml" in fr.calls[-1]["cmd"]


def test_r_is_read_inside_the_api_container_and_a_failure_is_a_stop():
    payload = {"E2E-UP": {"flight_ids": ["a"], "R": [[1.0, 2.0]]}}
    fr = FakeRun({"exec -T api python -c": (0, "noise\n" + json.dumps(payload) + "\n", "")})
    cp = e2e.Compose("/repo", "cpu", run=fr)
    assert cp.r_of(["E2E-UP"]) == payload
    assert fr.calls[-1]["cmd"][-3:] == [e2e.R_SNIPPET, "E2E-UP"][:0] + [e2e.R_SNIPPET, "E2E-UP"][-0:] or fr.calls[-1]["cmd"][-2:] == [e2e.R_SNIPPET, "E2E-UP"]
    bad = e2e.Compose("/repo", "cpu", run=FakeRun({"exec -T api": (1, "", "no such container")}))
    with pytest.raises(e2e.Stop, match="could not read R"):
        bad.r_of(["E2E-UP"])


def test_the_R_snippet_runs_against_a_real_store(live, tmp_path):
    """The code that is sent into the container, run here against the store of the live service."""
    import subprocess

    live_run = run(live)
    assert live_run["passed"]
    env = {"FLEETSTATE_DB": str(live.db), "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": str(ROOT)}
    p = subprocess.run([sys.executable, "-c", e2e.R_SNIPPET, "E2E-UP", "E2E-STREAM"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout.strip().splitlines()[-1])
    assert d["E2E-UP"]["flight_ids"] == ["e2e-5", "e2e-7", "e2e-9"] and d["E2E-STREAM"]["flight_ids"] == ["e2e-5"]


# ---------------------------------------------------------------------------------------------- the whole flow of `run` with a fake Docker that starts the toy server
@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch):
    """The disk guard looks at the real disk of the machine that runs the tests; the tests that need a number pass their own."""

    class U:
        free = 100e9

    monkeypatch.setattr(e2e.shutil, "disk_usage", lambda p: U())


class FakeDocker:
    """`docker compose up` starts the toy service on the port that the script chose; `exec` reads R from its store; `down` stops it."""

    def __init__(self, w, up_rc=0, info=INFO_OK):
        self.w, self.up_rc, self.info = w, up_rc, info
        self.calls, self.server, self.th = [], None, None

    def sh(self, cmd, cwd=None, env=None, timeout=None):
        import subprocess

        self.calls.append(" ".join(cmd))
        line = " ".join(cmd)
        if cmd[:2] == ["docker", "--version"]:
            return 0, "Docker version 29", ""
        if cmd[:3] == ["docker", "compose", "version"]:
            return 0, "v5", ""
        if cmd[:2] == ["docker", "info"]:
            return 0, self.info, ""
        if " exec -T api python -c" in line:
            e = {"FLEETSTATE_DB": str(self.w.db), "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": str(ROOT)}
            p = subprocess.run([sys.executable, "-c", cmd[-3 if False else cmd.index("-c") + 1], *cmd[cmd.index("-c") + 2:]], cwd=str(ROOT), env=e, capture_output=True, text=True, timeout=120)
            return p.returncode, p.stdout, p.stderr
        if " config --format json" in line:
            return 0, json.dumps({"services": {"api": {"image": "fleetstate:cpu"}, "dashboard": {"image": "fleetstate:cpu"}}}), ""
        if cmd[:3] == ["docker", "image", "inspect"]:
            return 0, "987654321\n", ""
        if line.endswith("logs --no-color --tail 60"):
            return 0, "container log line\n", ""
        if " down -v" in line:
            if self.server:
                self.server.should_exit = True
                self.th.join(timeout=20)
                self.server = None
            return 0, "", ""
        return 0, "", ""

    def run_to_file(self, cmd, cwd, env, log_path, timeout):
        self.calls.append(" ".join(cmd))
        Path(log_path).write_text("$ " + " ".join(cmd) + "\nbuild line 1\nbuild line 2\n", encoding="utf-8")
        if self.up_rc == 0 and "up" in cmd:
            self.server, self.th, _ = start_server(self.w.app, int(env["FLEETSTATE_API_PORT"]))
        return self.up_rc


def test_the_whole_run_with_a_fake_docker_passes_and_takes_the_project_down(world, monkeypatch, tmp_path, capsys):
    fd = FakeDocker(world)
    monkeypatch.setattr(e2e, "sh", fd.sh)
    monkeypatch.setattr(e2e, "run_to_file", fd.run_to_file)
    monkeypatch.setattr(e2e, "free_port", e2e.free_port)
    # the web UI of the fake: the real web UI on the port the script will choose; the script picks its ports in Compose(), so start it when `up` is called
    srv_holder = {}
    real_up = fd.run_to_file

    def up_with_dashboard(cmd, cwd, env, log_path, timeout):
        rc = real_up(cmd, cwd, env, log_path, timeout)
        if rc == 0 and "up" in cmd:
            from serve import dashdata as dd
            from serve.webui.app import create_app

            ui = create_app(dd.ApiClient(f"http://127.0.0.1:{env['FLEETSTATE_API_PORT']}"), logs=world.tmp / "logs", root=world.root, engineering=None)
            srv_holder["srv"], srv_holder["th"], _ = start_server(ui, int(env["FLEETSTATE_DASHBOARD_PORT"]))
        return rc

    monkeypatch.setattr(e2e, "run_to_file", up_with_dashboard)
    out = tmp_path / "compose_res.json"
    try:
        rc = e2e.main(["run", "--root", str(world.root), "--cache-dir", str(world.cache), "--variant", "cpu", "--out", str(out)])
    finally:
        if "srv" in srv_holder:
            stop_server(srv_holder["srv"], srv_holder["th"])
    text = capsys.readouterr().out
    assert rc == 0, text
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["mode"] == "compose" and d["passed"] and d["images"] == {"fleetstate:cpu": 987654321} and "compose_up" in d["timings_s"] and d["host"]["docker_root"] == "/var/lib/docker"
    assert any(c["name"] == "web UI: /healthz" and c["ok"] for c in d["checks"]) and not any(c["name"].startswith("dashboard:") for c in d["checks"])
    assert any(" up -d --build --wait --wait-timeout 900" in c for c in fd.calls) and any(" down -v --remove-orphans" in c for c in fd.calls)
    assert "R10.1" in text and "image fleetstate:cpu 0.99 GB" in text


def test_a_failed_compose_up_prints_the_logs_writes_a_failed_record_and_still_takes_the_project_down(world, monkeypatch, tmp_path, capsys):
    fd = FakeDocker(world, up_rc=1)
    monkeypatch.setattr(e2e, "sh", fd.sh)
    monkeypatch.setattr(e2e, "run_to_file", fd.run_to_file)
    out = tmp_path / "failed.json"
    rc = e2e.main(["run", "--root", str(world.root), "--cache-dir", str(world.cache), "--out", str(out)])
    text = capsys.readouterr().out
    d = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 1 and d["passed"] is False and d["checks"][0]["name"] == "docker compose up"
    assert "build line 2" in text and "container log line" in text
    assert any(" down -v --remove-orphans" in c for c in fd.calls)


def test_keep_leaves_the_project_up(world, monkeypatch, tmp_path):
    fd = FakeDocker(world, up_rc=1)
    monkeypatch.setattr(e2e, "sh", fd.sh)
    monkeypatch.setattr(e2e, "run_to_file", fd.run_to_file)
    e2e.main(["run", "--root", str(world.root), "--cache-dir", str(world.cache), "--out", str(tmp_path / "k.json"), "--keep"])
    assert not any(" down " in c for c in fd.calls)


def test_the_gpu_variant_without_a_runtime_is_a_stop_not_a_failure(world, monkeypatch, capsys):
    fd = FakeDocker(world)
    monkeypatch.setattr(e2e, "sh", fd.sh)
    monkeypatch.setattr(e2e, "run_to_file", fd.run_to_file)
    rc = e2e.main(["run", "--root", str(world.root), "--cache-dir", str(world.cache), "--variant", "gpu"])
    assert rc == 3 and "no `nvidia` runtime" in capsys.readouterr().out
    assert not any(" up " in c for c in fd.calls)  # nothing was started


def test_build_only_builds_and_reports_sizes(world, monkeypatch, capsys):
    fd = FakeDocker(world)
    monkeypatch.setattr(e2e, "sh", fd.sh)
    monkeypatch.setattr(e2e, "run_to_file", fd.run_to_file)
    rc = e2e.main(["build", "--root", str(world.root), "--cache-dir", str(world.cache)])
    assert rc == 0 and any(c.endswith(" build") for c in fd.calls) and "image fleetstate:cpu: 0.99 GB" in capsys.readouterr().out
    fd2 = FakeDocker(world, up_rc=1)
    monkeypatch.setattr(e2e, "sh", fd2.sh)
    monkeypatch.setattr(e2e, "run_to_file", fd2.run_to_file)
    assert e2e.main(["build", "--root", str(world.root), "--cache-dir", str(world.cache)]) == 1


# ---------------------------------------------------------------------------------------------- G10.5
def fake_result(variant, r=None, device=None, backend=None, passed=True, version="a" * 64, flights=None):
    r = r if r is not None else {"e2e-5": [1.0, 2.0, 3.0], "e2e-7": [0.5, -1.0, 2.0], "e2e-9": [4.0, 0.0, 1.0]}
    return {"schema": e2e.SCHEMA, "variant": variant, "passed": passed, "health": {"device": device or e2e.EXPECTED[variant]["device"], "backend": backend or e2e.EXPECTED[variant]["backend"],
            "model_version": version}, "flights": flights if flights is not None else [{"master_index": 5, "rows": 650}, {"master_index": 7, "rows": 700}, {"master_index": 9, "rows": 800}], "r": r}


def test_g105_passes_when_r_agrees_within_the_tolerance():
    cpu = fake_result("cpu")
    gpu = fake_result("gpu", r={k: [v + 1e-6 for v in vec] for k, vec in cpu["r"].items()})
    rec = e2e.compare(cpu, gpu, 1.0e-3)
    assert rec["result"] == "PASS" and 0 < rec["worst_rel_err"] < 1.0e-3 and all(c["ok"] for c in rec["checks"])


def test_g105_fails_when_r_differs_more_than_the_tolerance():
    cpu = fake_result("cpu")
    r = {k: list(vec) for k, vec in cpu["r"].items()}
    r["e2e-7"][1] += 0.1
    rec = e2e.compare(cpu, fake_result("gpu", r=r), 1.0e-3)
    assert rec["result"] == "FAIL" and rec["worst_rel_err"] > 1.0e-3


@pytest.mark.parametrize("what", ["cpu_run_failed", "gpu_run_on_cpu", "gpu_wrong_backend", "other_model", "other_flights", "missing_r", "gpu_file_is_a_cpu_run"])
def test_g105_is_a_fail_for_a_run_that_is_not_what_it_says(what):
    cpu, gpu = fake_result("cpu"), fake_result("gpu")
    if what == "cpu_run_failed":
        cpu["passed"] = False
    if what == "gpu_run_on_cpu":
        gpu = fake_result("gpu", device="cpu", backend="ref")
    if what == "gpu_wrong_backend":
        gpu = fake_result("gpu", backend="ref")
    if what == "other_model":
        gpu = fake_result("gpu", version="b" * 64)
    if what == "other_flights":
        gpu = fake_result("gpu", flights=[{"master_index": 5, "rows": 650}, {"master_index": 7, "rows": 700}, {"master_index": 10, "rows": 900}])
    if what == "missing_r":
        gpu = fake_result("gpu", r={"e2e-5": [1.0, 2.0, 3.0]})
    if what == "gpu_file_is_a_cpu_run":
        gpu = fake_result("cpu")
    assert e2e.compare(cpu, gpu, 1.0e-3)["result"] == "FAIL"


def test_skipped_needs_a_reason_and_a_passed_cpu_run():
    rec = e2e.compare_skipped(fake_result("cpu"), "the NVIDIA container toolkit is not installed", 1.0e-3)
    assert rec["result"] == "skipped" and rec["reason"].startswith("the NVIDIA") and rec["worst_rel_err"] is None
    with pytest.raises(e2e.Stop):
        e2e.compare_skipped(fake_result("cpu"), "  ", 1.0e-3)
    with pytest.raises(e2e.Stop, match="did not pass"):
        e2e.compare_skipped(fake_result("cpu", passed=False), "reason", 1.0e-3)
    with pytest.raises(e2e.Stop, match="did not pass"):
        e2e.compare_skipped(fake_result("gpu"), "reason", 1.0e-3)  # a GPU run is not the CPU run


def test_the_compare_command_writes_the_record_and_its_exit_code_follows_the_result(tmp_path, capsys):
    root = tmp_path / "root"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "plan_constants.yaml").write_text("tol:\n  TOL_REL_EQUIV: 1.0e-3\n", encoding="utf-8")
    cpu, gpu = fake_result("cpu"), fake_result("gpu")
    (tmp_path / "c.json").write_text(json.dumps(cpu), encoding="utf-8")
    (tmp_path / "g.json").write_text(json.dumps(gpu), encoding="utf-8")
    out = tmp_path / "g105.json"
    assert e2e.main(["compare", "--root", str(root), "--cpu", str(tmp_path / "c.json"), "--gpu", str(tmp_path / "g.json"), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["result"] == "PASS"
    gpu["r"]["e2e-5"][0] += 1.0
    (tmp_path / "g.json").write_text(json.dumps(gpu), encoding="utf-8")
    assert e2e.main(["compare", "--root", str(root), "--cpu", str(tmp_path / "c.json"), "--gpu", str(tmp_path / "g.json"), "--out", str(out)]) == 1
    assert e2e.main(["compare", "--root", str(root), "--cpu", str(tmp_path / "c.json"), "--skipped", "no GPU in Docker", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["result"] == "skipped"
    assert e2e.main(["compare", "--root", str(root), "--cpu", str(tmp_path / "c.json")]) == 3


def test_check_reads_the_flights_and_the_compose_files(world, capsys):
    for f in ("docker/compose.yaml", "docker/compose.gpu.yaml"):
        (world.root / f).parent.mkdir(parents=True, exist_ok=True)
        (world.root / f).write_text("services: {}\n", encoding="utf-8")
    assert e2e.main(["check", "--root", str(world.root), "--cache-dir", str(world.cache)]) == 0
    assert "5 (650 rows), 7 (700 rows), 9 (800 rows)" in capsys.readouterr().out
    (world.root / "docker/compose.gpu.yaml").unlink()
    assert e2e.main(["check", "--root", str(world.root), "--cache-dir", str(world.cache)]) == 3
