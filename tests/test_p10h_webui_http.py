"""P10.H, job B (DEC-83): the routes of the web UI (serve/webui/app.py).

Two kinds of service stand behind the app: the real API code with the toy model of DEC-77 (o), reached through a client that can only GET (the `world` fixture of the dashboard
tests), and the made-up fleet of tests/webui_gallery.py (every state). Both are in memory: no port, no browser.
"""
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import webui_gallery as G  # noqa: E402
from serve import dashdata as dd  # noqa: E402
from serve.webui import app as W  # noqa: E402
from serve.webui import copy as C  # noqa: E402
from serve.webui import viewmodel as V  # noqa: E402
from test_p10d_dashboard import GetOnly, world  # noqa: E402,F401  (the toy service behind the real API code, a client that can only GET)

ROOT = Path(__file__).resolve().parents[1]
ROUTES = ["/", "/healthz", "/api/ui", "/api/fleet", "/api/assurance", "/api/aircraft/N1", "/api/aircraft/N1/fl0", "/static/app.js", "/static/app.css", "/static/index.html"]
SECURITY = {"content-security-policy": W.CSP, "x-content-type-options": "nosniff", "referrer-policy": "no-referrer"}


@pytest.fixture
def toy(world):
    client = dd.ApiClient("http://testserver", client=GetOnly(world["tc"]))
    return TestClient(W.create_app(client=client, logs=world["logs"], root=ROOT)), world


@pytest.fixture(scope="module")
def gallery(tmp_path_factory):
    logs = tmp_path_factory.mktemp("gallery")
    return TestClient(W.create_app(client=G.Gallery("all", logs), logs=logs, root=ROOT, engineering="http://127.0.0.1:8501"))


class Spy:
    """A service double that records what the app asks of it."""
    base_url = "http://spy.invalid"

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def __getattr__(self, name):
        def call(*a, **k):
            self.calls.append(name)
            return getattr(self.inner, name)(*a, **k)

        return call


def boot_of(html):
    m = re.search(r'<script type="application/json" id="boot">(.*?)</script>', html, re.S)
    assert m, "no boot block"
    return m.group(1)


# ---------------------------------------------------------------------------------------------- with the real API code and the toy model
def test_the_fleet_route_gives_a_card_for_each_aircraft_with_the_state_of_its_latest_report(toy):
    tc, w = toy
    r = tc.get("/api/fleet")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    v = r.json()
    cards = {c["id"]: c for c in v["cards"]}
    assert set(cards) == {"N1", "N2", "N3"} and v["counts"]["total"] == 3
    assert cards["N1"]["state"]["code"] == V.report_state(w["reports"]["fl1"]) and cards["N1"]["meta"].startswith("Last flight fl1 · 2 flights analysed")
    assert cards["N2"]["state"]["code"] == V.report_state(w["reports"]["fl2"])
    assert cards["N3"]["state"]["code"] == "awaiting" and cards["N3"]["maintenance"].startswith("Maintenance logged 1 Jan 2026")
    assert len(cards["N1"]["history"]) == 2 and cards["N1"]["score_text"] == f"Latest score {w['reports']['fl1']['maintenance_score']:.2f}"


def test_the_aircraft_route_gives_the_screen_of_the_newest_flight_and_the_route_with_a_flight_gives_that_flight(toy):
    tc, w = toy
    v = tc.get("/api/aircraft/N1").json()
    assert v["kind"] == "aircraft" and v["selected"] == "fl1" and [f["flight_id"] for f in v["flights"]] == ["fl1", "fl0"]
    rep = w["reports"]["fl1"]
    assert v["sections"]["sure"]["score_text"] == f"{rep['maintenance_score']:.2f}" and v["sections"]["technical"]["summary"] == rep["summary"]  # the report's own text, verbatim
    assert v["state"]["code"] == V.report_state(rep)
    old = tc.get("/api/aircraft/N1/fl0").json()
    assert old["selected"] == "fl0" and old["sections"]["technical"]["summary"] == w["reports"]["fl0"]["summary"]
    assert tc.get("/api/aircraft/N3").json()["state"]["code"] == "awaiting"
    assert tc.get("/api/aircraft/N3").json()["headline"] == "No flight of N3 has been analysed yet."


def test_the_sensor_charts_come_from_the_flight_log_and_only_for_a_flagged_flight(toy):
    tc, w = toy
    for fid in ("fl0", "fl1"):
        rep = w["reports"][fid]
        v = tc.get(f"/api/aircraft/N1/{fid}").json()
        where = v["sections"]["where"]
        if V.report_state(rep) == "no_flag":
            assert where is None  # no flag, no "where to look" and no charts
        else:
            top = rep["validity_evidence"]["attribution"]["top_channels"][:3]
            assert [s["raw"] for s in where["sensors"]] == top and all(s["chart"] and s["chart"]["points"] for s in where["sensors"])


def test_a_flagged_flight_gets_charts_from_a_real_log(world, tmp_path):
    """The toy model does not always raise a flag, so the log of a flagged report is made here (the same file format) and the real route reads it."""
    from serve import flightlog

    rep = G.report("N1", "fl9", 0.95, top=("E1 OilP", "E1 RPM", "volt1"))

    class One(G.Gallery):
        def __init__(self):
            self.a = {"N1": {"reports": [rep], "live": None, "maint": None}}

    flightlog.write_log(tmp_path, "N1", "fl9", G.flight_x(3), G.CHANNELS, {"hz": 1})
    tc = TestClient(W.create_app(client=One(), logs=tmp_path, root=ROOT))
    s = tc.get("/api/aircraft/N1").json()["sections"]["where"]["sensors"]
    assert [x["raw"] for x in s] == ["E1 OilP", "E1 RPM", "volt1"] and all(x["chart"]["points"] for x in s) and s[0]["chart"]["unit"] == "psi" and s[2]["chart"]["unit"] == "V"
    (tmp_path / "N1" / "fl9.npz").write_bytes(b"junk")  # a recording that cannot be read
    w = tc.get("/api/aircraft/N1").json()["sections"]["where"]
    assert w["log_message"] == C.COPY["sensor_unreadable"] and all(x["chart"] is None for x in w["sensors"])
    (tmp_path / "N1" / "fl9.npz").unlink()  # no recording
    assert tc.get("/api/aircraft/N1").json()["sections"]["where"]["log_message"] == C.COPY["sensor_no_log"]


def test_the_assurance_route_reads_the_real_records(toy):
    tc, _ = toy
    v = tc.get("/api/assurance").json()
    audit = dd.load_audit(ROOT)
    assert v["kind"] == "assurance" and v["hero"].startswith("Across 9,156 development flights") and v["limits"] == C.limits() and v["engineering"] is None
    assert tc.get("/api/assurance").status_code == 200


def test_the_assurance_route_says_so_when_the_records_are_not_there(world, tmp_path):
    tc = TestClient(W.create_app(client=dd.ApiClient("http://testserver", client=GetOnly(world["tc"])), logs=world["logs"], root=tmp_path))
    v = tc.get("/api/assurance").json()
    assert v["hero"] is None and v["missing"].startswith("The audit records could not be read.") and len(v["limits"]) == 10


def test_the_page_has_the_first_view_inside_it_and_every_sentence_from_the_table(toy):
    tc, _ = toy
    r = tc.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    page = r.text
    assert "{{" not in page and "<!--BOOT-->" not in page and 'lang="en"' in page
    for k in W.PLACEHOLDERS:
        assert C.COPY[k] in page or C.COPY[k].replace("&", "&amp;") in page, k
    inner = boot_of(page)
    assert "<" not in inner and ">" not in inner and "&" not in inner  # nothing in the block can close it
    boot = json.loads(inner)
    assert boot["view"] == tc.get("/api/fleet").json() and boot["ui"] == C.ui() and boot["ui"]["limits"] == C.limits()


# ---------------------------------------------------------------------------------------------- every state, with the made-up fleet
def test_the_gallery_fleet_has_every_state_and_one_card_that_cannot_be_read(gallery):
    v = gallery.get("/api/fleet").json()
    assert v["counts"] == {"attention": 4, "caution": 3, "no_flag": 2, "awaiting": 1, "broken": 1, "total": 11}
    assert v["hero"] == "4 of 11 aircraft need attention." and v["detail"] == "3 more to review with caution. 1 awaiting a first report. 1 could not be read."
    order = [c["state"]["code"] for c in v["cards"]]
    assert order == sorted(order, key=V.STATE_ORDER.index)
    assert {c["id"] for c in v["cards"] if c["state"]["code"] == "broken"} == {"GAL-BROKEN2"}


@pytest.mark.parametrize("aid", ["GAL-ATTENTION", "GAL-CAUTION-CTX", "GAL-CAUTION-INC", "GAL-NOFLAG", "GAL-AWAITING", "GAL-ONE-ISSUE", "GAL-LONG", "GAL-XSS", "GAL-NOLOG", "GAL-BROKEN"])
def test_every_aircraft_of_the_gallery_gives_a_screen_and_no_string_has_none_or_nan(gallery, aid):
    r = gallery.get(f"/api/aircraft/{aid}")
    assert r.status_code == 200
    for s in re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', r.text):
        assert not re.search(r"\bNone\b|\bnan\b|\bNaN\b", s), s


def test_one_report_that_cannot_be_read_does_not_break_the_screen_or_the_fleet(gallery):
    b = gallery.get("/api/aircraft/GAL-BROKEN").json()
    assert b["state"]["code"] == "broken" and b["broken"] == "This report could not be read." and [f["flight_id"] for f in b["flights"]] == ["b-002", "b-001"]
    assert gallery.get("/api/aircraft/GAL-BROKEN/b-001").json()["broken"] is None  # the other flight is fine
    assert gallery.get("/api/aircraft/GAL-ATTENTION").status_code == 200 and gallery.get("/api/fleet").status_code == 200


def test_the_gallery_xss_aircraft_carries_the_markup_as_data(gallery):
    r = gallery.get("/api/aircraft/GAL-XSS")
    v = r.json()
    x = '<script>alert(1)</script> "quoted" & <b>bold</b>'
    assert v["sections"]["where"]["system"]["name"] == x and v["sections"]["technical"]["summary"] == x and v["sections"]["where"]["issue"]["all"][1] == "<img src=x onerror=alert(1)>"
    assert r.headers["content-type"].startswith("application/json")  # data, never HTML


def test_json_in_a_script_block_cannot_close_it():
    hostile = {"a": "</script><script>alert(1)</script>", "b": "<!-- & -->", "c": "   \" \\ \n", "d": "café"}
    s = W.json_in_script(hostile)
    assert "<" not in s and ">" not in s and "&" not in s and " " not in s
    assert json.loads(s) == hostile
    with pytest.raises(ValueError):
        W.json_in_script({"x": float("nan")})


def test_an_empty_fleet_and_a_fleet_of_one(tmp_path):
    empty = TestClient(W.create_app(client=G.Gallery("empty", tmp_path), logs=tmp_path, root=ROOT)).get("/api/fleet").json()
    assert empty["empty"]["title"] == "No flights analysed yet." and empty["cards"] == [] and empty["hero"] is None
    one = TestClient(W.create_app(client=G.Gallery("one", tmp_path), logs=tmp_path, root=ROOT)).get("/api/fleet").json()
    assert one["counts"]["total"] == 1 and one["hero"] == "1 of 1 aircraft need attention."


# ---------------------------------------------------------------------------------------------- errors
def test_an_unknown_aircraft_or_flight_is_a_clean_404(gallery):
    for path in ("/api/aircraft/NOPE", "/api/aircraft/GAL-ATTENTION/nope", "/api/aircraft/" + "a" * 70, "/api/aircraft/a%20b", "/api/aircraft/%2E%2E", "/api/aircraft/..%2Fx", "/api/aircraft/GAL-ATTENTION/%2E%2E"):
        r = gallery.get(path)
        assert r.status_code == 404, path
        j = r.json()
        assert j["kind"] == "error" and j["error"]["code"] == "not_found" and "Traceback" not in r.text and "File \"" not in r.text, path
    assert gallery.get("/api/aircraft/NOPE").json()["error"]["text"] == "There is no aircraft NOPE in the fleet."


def test_a_service_that_is_down_gives_the_cannot_reach_screen_not_a_500():
    tc = TestClient(W.create_app(client=G.Down(), logs=Path("/nonexistent"), root=ROOT))
    for path in ("/api/fleet", "/api/aircraft/N1"):
        r = tc.get(path)
        assert r.status_code == 503 and r.json()["error"]["code"] == "unreachable"
        assert r.json()["error"]["text"] == "Cannot reach the FleetState service at http://127.0.0.1:8000. Retrying." and r.json()["error"]["retry"] is True
    page = tc.get("/")
    assert page.status_code == 200 and json.loads(boot_of(page.text))["view"]["error"]["code"] == "unreachable"  # the page itself is fine and shows the designed screen
    assert tc.get("/api/assurance").status_code == 200  # the audit records are files: they still show


def test_a_service_that_answers_with_something_unreadable_is_a_502_with_its_own_screen():
    class Bad(G.Down):
        def _x(self, *a, **k):
            raise dd.ApiError(dd.TEXT["api_bad"].format(url=self.base_url, why="GET /v1/fleet gave no JSON"))

        fleet = state = reports = health = _x

    r = TestClient(W.create_app(client=Bad(), logs=Path("/x"), root=ROOT)).get("/api/fleet")
    assert r.status_code == 502 and r.json()["error"]["code"] == "bad" and r.json()["error"]["text"].startswith("The FleetState service at http://127.0.0.1:8000 answered with")


def test_an_unexpected_error_is_a_500_without_a_trace_or_a_path():
    class Boom(G.Down):
        def _x(self, *a, **k):
            raise RuntimeError("secret /home/someone/key.pem")

        fleet = state = reports = health = _x

    r = TestClient(W.create_app(client=Boom(), logs=Path("/x"), root=ROOT), raise_server_exceptions=False).get("/api/fleet")
    assert r.status_code == 500 and r.json()["kind"] == "error" and "secret" not in r.text and "key.pem" not in r.text and r.headers["content-security-policy"] == W.CSP


# ---------------------------------------------------------------------------------------------- headers, methods, what leaves the machine
@pytest.mark.parametrize("path", ROUTES + ["/nope", "/api/aircraft/NOPE", "/static/nope.js"])
def test_every_response_carries_the_security_headers(toy, path):
    tc, _ = toy
    r = tc.get(path)
    for k, v in SECURITY.items():
        assert r.headers.get(k) == v, (path, k)
    csp = r.headers["content-security-policy"]
    for part in ("default-src 'self'", "img-src 'self' data:", "style-src 'self'", "script-src 'self'", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'"):
        assert part in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp and "http" not in csp


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
def test_a_method_other_than_get_is_refused_on_every_route(toy, method):
    tc, _ = toy
    for path in ROUTES + ["/nope", "/api/aircraft/NOPE"]:
        r = tc.request(method, path, content=b"{}")
        assert r.status_code in (404, 405), (method, path, r.status_code)
        assert r.headers.get("content-security-policy") == W.CSP  # also the refusal carries the headers


def test_the_app_only_asks_the_service_to_read(world):
    spy = Spy(dd.ApiClient("http://testserver", client=GetOnly(world["tc"])))
    tc = TestClient(W.create_app(client=spy, logs=world["logs"], root=ROOT))
    for path in ("/", "/api/fleet", "/api/aircraft/N1", "/api/aircraft/N1/fl0", "/api/aircraft/N3", "/api/aircraft/NOPE", "/api/assurance"):
        tc.get(path)
    assert set(spy.calls) <= {"fleet", "state", "reports"} and {"fleet", "state", "reports"} <= set(spy.calls)


def test_no_documentation_page_that_would_load_a_script_from_a_cdn(toy):
    tc, _ = toy
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert tc.get(path).status_code == 404


def test_the_engineering_link_is_shown_only_for_a_web_address(monkeypatch, tmp_path):
    assert W.engineering_url("http://127.0.0.1:8501") == "http://127.0.0.1:8501" and W.engineering_url(" https://example.org/x ") == "https://example.org/x"
    for bad in (None, "", "javascript:alert(1)", "javascript://x.y/%0Aalert(1)", "data:text/html,<b>", "ftp://x", "//x", "http://", "file:///etc/passwd"):  # the javascript:// form has a host: only the scheme check refuses it
        assert W.engineering_url(bad) is None, bad
    mk = lambda **kw: TestClient(W.create_app(client=G.Gallery("empty", tmp_path), logs=tmp_path, root=ROOT, **kw)).get("/api/assurance").json()["engineering"]  # noqa: E731
    assert mk() is None and mk(engineering="javascript:alert(1)") is None
    assert mk(engineering="http://dash:8501") == {"url": "http://dash:8501", "label": "Open the engineering view"}
    monkeypatch.setenv(W.ENGINEERING_ENV, "http://from-env:8501")
    assert mk()["url"] == "http://from-env:8501"


def test_the_ids_in_a_path_are_checked_before_anything_is_built_from_them(world, tmp_path):
    spy = Spy(dd.ApiClient("http://testserver", client=GetOnly(world["tc"])))
    tc = TestClient(W.create_app(client=spy, logs=tmp_path, root=ROOT))
    for bad in ("..", ".", "a%2Fb", "a%5Cb", "x" * 65, "a%00b"):
        assert tc.get(f"/api/aircraft/{bad}").status_code == 404, bad
    assert "state" not in spy.calls and "reports" not in spy.calls  # the service is not even asked
