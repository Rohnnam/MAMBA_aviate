"""P10.H (DEC-83): the web UI of FleetState for the people who use the results (a second app next to the Streamlit dashboard, which stays as the engineering view).

    FLEETSTATE_API=http://127.0.0.1:8000 FLEETSTATE_LOGS=<the flight-log folder of the service> uvicorn serve.webui.app:app --host 127.0.0.1 --port 8502

Settings from the environment, as for the dashboard: FLEETSTATE_API, FLEETSTATE_LOGS, FLEETSTATE_ROOT; and FLEETSTATE_ENGINEERING_URL (the address of the Streamlit dashboard; the link to it is
shown on the Assurance screen only when it is set).
GET only: the service is read through serve/dashdata.ApiClient (GET only), the flight logs and the two audit records are read from disk. No cookie, no session, no sign-in (the service
has none either: DEC-77 (q)), no model, no torch. Every response carries the security headers of DEC-83 (g).
Routes: GET /  (the page, with the first view model inside it), /static/..., /api/ui, /api/fleet, /api/aircraft/{id}[/{flight}], /api/assurance, /healthz.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from serve import dashdata as dd
from serve import flightlog
from serve.state_store import BadValue
from serve.webui import copy as C
from serve.webui import viewmodel as V

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
ENGINEERING_ENV = "FLEETSTATE_ENGINEERING_URL"
CHANNELS_YAML = "configs/channels_ngafid.yaml"
CSP = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
HEADERS = {"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}
PLACEHOLDERS = ("app_name", "skip_link", "nav_label", "nav_fleet", "nav_aircraft", "nav_assurance", "about_link", "loading")


def json_in_script(obj) -> str:
    """JSON for a <script type="application/json"> block. The browser does not run it; `<`, `>` and `&` are escaped so that no text of a report can close the block."""
    s = json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def engineering_url(value):
    """The address of the engineering view, or None. Only http and https are accepted (a `javascript:` address is never put in a link)."""
    if not value:
        return None
    u = urlparse(str(value).strip())
    return str(value).strip() if u.scheme in ("http", "https") and u.netloc else None


def create_app(client=None, logs=None, root=None, engineering=None) -> FastAPI:
    """`client`: an object with fleet(), state(id), reports(id) and base_url (serve.dashdata.ApiClient, or a test double); without one, ApiClient() is made at the first request."""
    app = FastAPI(title="FleetState web UI", version="1", docs_url=None, redoc_url=None, openapi_url=None)
    root_dir = Path(root) if root else dd.env_root()
    logs_dir = Path(logs) if logs else dd.env_logs(root_dir)
    eng_url = engineering_url(engineering if engineering is not None else os.environ.get(ENGINEERING_ENV))
    box = {"client": client}
    template = (STATIC / "index.html").read_text(encoding="utf-8")

    def get_client():
        if box["client"] is None:
            box["client"] = dd.default_client()
        return box["client"]

    def channel_info():
        p = root_dir / CHANNELS_YAML
        try:
            return V.load_channel_info(p.read_text(encoding="utf-8")) if p.is_file() else {}
        except Exception:  # a channel file that cannot be read only costs the units and groups; the screen is still right
            return {}

    # ------------------------------------------------------------------------------------------ headers on every response
    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        for k, v in HEADERS.items():
            resp.headers[k] = v
        return resp

    def reply(view, status=200):
        return JSONResponse(view, status_code=status)

    def service_error(e):
        url = getattr(get_client(), "base_url", None)
        unreachable = "cannot be reached" in str(e)
        return reply(V.error_view("unreachable" if unreachable else "bad", url=url), 503 if unreachable else 502)

    # ------------------------------------------------------------------------------------------ the view models
    def fleet_model():
        c = get_client()
        fleet = c.fleet()
        histories = {}
        for row in fleet:
            if not isinstance(row, dict) or not row.get("n_flights"):
                continue
            try:
                histories[row.get("aircraft_id")] = c.reports(row["aircraft_id"])
            except dd.DashError:
                pass  # no small history on that card; the card itself still shows
        return V.fleet_view(fleet, histories)

    def sensors_for(aircraft_id, report):
        try:
            log = dd.read_flight_log(logs_dir, aircraft_id, report["flight_id"])
        except dd.DashError:
            return V.no_sensors("unreadable")
        if log is None:
            return V.no_sensors("no_log")
        x, channels, meta = log
        try:
            return V.sensor_view(x, channels, meta, report, channel_info())
        except Exception:
            return V.no_sensors("unreadable")

    def aircraft_model(aircraft_id, flight_id=None):
        """(view, status). An id that the store would refuse, or an aircraft or flight that is not there, is 404 with a plain message."""
        try:
            flightlog.check_name(aircraft_id, "aircraft_id")
            if flight_id is not None:
                flightlog.check_name(flight_id, "flight_id")
        except BadValue:
            return V.error_view("not_found", aircraft=aircraft_id), 404
        c = get_client()
        if aircraft_id not in {a.get("aircraft_id") for a in c.fleet() if isinstance(a, dict)}:
            return V.error_view("not_found", aircraft=aircraft_id), 404
        state, reports = c.state(aircraft_id), c.reports(aircraft_id)
        sensors = None
        try:
            r = V.find_report(reports, flight_id)
        except V.NotFound:
            return V.error_view("not_found", aircraft=aircraft_id), 404
        if r is not None:
            try:
                if V.report_state(r) != "no_flag":
                    sensors = sensors_for(aircraft_id, r)
            except V.READ_ERRORS:
                sensors = None
        return V.aircraft_view(aircraft_id, state, reports, flight_id, sensors, channel_info()), 200

    def assurance_model():
        try:
            view = V.assurance_view(dd.load_audit(root_dir))
        except dd.DashError as e:
            view = V.assurance_view(error=str(e))
        view["engineering"] = {"url": eng_url, "label": C.COPY["engineering_link"]} if eng_url else None
        return view

    # ------------------------------------------------------------------------------------------ routes (GET only)
    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/api/ui")
    def api_ui():
        return reply(C.ui())

    @app.get("/api/fleet")
    def api_fleet():
        try:
            return reply(fleet_model())
        except dd.DashError as e:
            return service_error(e)

    @app.get("/api/aircraft/{aircraft_id}")
    def api_aircraft(aircraft_id: str):
        try:
            view, status = aircraft_model(aircraft_id)
            return reply(view, status)
        except dd.DashError as e:
            return service_error(e)

    @app.get("/api/aircraft/{aircraft_id}/{flight_id}")
    def api_flight(aircraft_id: str, flight_id: str):
        try:
            view, status = aircraft_model(aircraft_id, flight_id)
            return reply(view, status)
        except dd.DashError as e:
            return service_error(e)

    @app.get("/api/assurance")
    def api_assurance():
        return reply(assurance_model())

    @app.get("/", response_class=HTMLResponse)
    def index():
        try:
            first = fleet_model()
            status = 200
        except dd.DashError as e:
            first = json.loads(service_error(e).body)
            status = 200  # the page itself is fine; it shows the designed "cannot reach" screen
        page = template
        for k in PLACEHOLDERS:
            page = page.replace("{{" + k + "}}", html.escape(C.COPY[k]))
        boot = '<script type="application/json" id="boot">' + json_in_script({"ui": C.ui(), "view": first}) + "</script>"
        return HTMLResponse(page.replace("<!--BOOT-->", boot), status_code=status)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, e: Exception):
        # no trace and no detail on the page; the server log has it
        return JSONResponse(V.error_view("page"), status_code=500, headers=HEADERS)

    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    return app


app = create_app()
