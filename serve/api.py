"""P10.4 to P10.7 (DEC-77). The HTTP and WebSocket interface of the service (CONTEXT 11.3).

    POST /v1/aircraft/{id}/flights        upload one flight (CSV or parquet); 200 and the FlightReport; 422 with the missing channels (P10.5)
    WS   /v1/aircraft/{id}/stream         one row per message; a score every WS_SCORE_INTERVAL_S rows; `end_of_flight` makes the report (P10.6)
    POST /v1/aircraft/{id}/maintenance    store a maintenance event and clear the live state (P10.7, D1, D2)
    GET  /v1/aircraft/{id}/state          counts, the live flight, the last report and event
    GET  /v1/aircraft/{id}/reports        the reports, newest first
    GET  /v1/fleet                        the latest status of every aircraft
    GET  /v1/health                       the model, its files and their records, the device (503 if the store fails its integrity check)

Run:  uvicorn serve.api:app --host 0.0.0.0 --port 8000      Settings from the environment: FLEETSTATE_ROOT, FLEETSTATE_DB, FLEETSTATE_LOGS, FLEETSTATE_DEVICE, FLEETSTATE_BACKEND.
No authentication and no TLS: the service is for a local network (DEC-77 (q)).
"""
from __future__ import annotations

import json
import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import anyio
from fastapi import FastAPI, File, Form, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from serve import flightlog, ingest
from serve.engine import Conflict, Engine, EngineError, StartupError
from serve.state_store import BadValue, NotFound, StoreError

ROOT = Path(__file__).resolve().parents[1]
END = "end_of_flight"
MAX_DESCRIPTION = 500


class MaintenanceIn(BaseModel):
    event_time: Optional[str] = None
    description: str = Field(default="", max_length=MAX_DESCRIPTION)


class RowError(ValueError):
    pass


def parse_message(text, channels):
    """A WebSocket text message: END, or the row as a list of len(channels) floats (None = missing). RowError on anything else."""
    if text.strip() == END:
        return END
    try:
        msg = json.loads(text)
    except ValueError:
        raise RowError("the message is not JSON and is not 'end_of_flight'")
    if isinstance(msg, dict) and msg.get("type") == END and len(msg) == 1:
        return END
    if isinstance(msg, dict):
        missing = [c for c in channels if c not in msg]
        if missing:
            raise RowError(f"the row lacks {len(missing)} channels: {missing}")
        values = [msg[c] for c in channels]
    elif isinstance(msg, list):
        if len(msg) != len(channels):
            raise RowError(f"a row has {len(msg)} values; {len(channels)} are expected")
        values = msg
    else:
        raise RowError("a row is a JSON array or a JSON object")
    out = []
    for c, v in zip(channels, values):
        if v is None:
            out.append(None)
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RowError(f"channel {c!r}: {v!r} is not a number or null")
        else:
            out.append(float(v))
    return out


def _build_from_env():
    root = Path(os.environ.get("FLEETSTATE_ROOT", str(ROOT)))
    db = os.environ.get("FLEETSTATE_DB", str(root / "state" / "fleetstate.sqlite"))
    logs = os.environ.get("FLEETSTATE_LOGS", str(root / "state" / "flight_logs"))
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    return Engine.from_files(root, db_path=db, logs_dir=logs, device=os.environ.get("FLEETSTATE_DEVICE", "auto"), backend=os.environ.get("FLEETSTATE_BACKEND", "auto"))


def create_app(engine: Optional[Engine] = None) -> FastAPI:
    """The application. Without an engine, the lifespan builds one from the environment (and the service does not start if a file does not agree with its record)."""

    @asynccontextmanager
    async def lifespan(app):
        if engine is None:
            app.state.engine = _build_from_env()
        yield

    app = FastAPI(title="FleetState service", version="1", lifespan=lifespan)
    if engine is not None:
        app.state.engine = engine

    def eng() -> Engine:
        return app.state.engine

    def ids(aircraft_id, flight_id=None):
        flightlog.check_name(aircraft_id, "aircraft_id")  # the id pattern of the store, and not '.' or '..' (the id is a folder name in the logs, DEC-77 (m))
        if flight_id is not None:
            flightlog.check_name(flight_id, "flight_id")

    # ------------------------------------------------------------------------------------------ errors
    @app.exception_handler(ingest.IngestError)
    async def _ingest(request: Request, e: ingest.IngestError):
        return JSONResponse({"detail": e.detail()}, status_code=422)

    @app.exception_handler(Conflict)
    async def _conflict(request: Request, e: Conflict):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(NotFound)
    async def _notfound(request: Request, e: NotFound):
        return JSONResponse({"detail": str(e)}, status_code=404)

    @app.exception_handler(BadValue)
    async def _badvalue(request: Request, e: BadValue):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.exception_handler(StoreError)
    async def _store(request: Request, e: StoreError):
        return JSONResponse({"detail": f"the state store refused: {e}"}, status_code=500)

    @app.exception_handler(EngineError)
    async def _engine(request: Request, e: EngineError):
        return JSONResponse({"detail": str(e)}, status_code=500)

    # ------------------------------------------------------------------------------------------ health, fleet, state, reports
    @app.get("/v1/health")
    def health():
        e = eng()
        ok = e.store.integrity_ok()
        body = {"status": "ok" if ok else "degraded", "n_aircraft": len(e.store.list_aircraft()), **e.info()}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/v1/fleet")
    def fleet():
        return {"aircraft": eng().store.fleet()}

    @app.get("/v1/aircraft/{aircraft_id}/state")
    def state(aircraft_id: str):
        ids(aircraft_id)
        e = eng()
        if not e.store.aircraft_exists(aircraft_id):
            raise NotFound(f"no aircraft {aircraft_id!r}")
        return {**e.store.state_info(aircraft_id), "model_version": e.model_version, "stream_active": e.stream_active(aircraft_id)}

    @app.get("/v1/aircraft/{aircraft_id}/reports")
    def reports(aircraft_id: str, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0), newest_first: bool = True):
        ids(aircraft_id)
        e = eng()
        if not e.store.aircraft_exists(aircraft_id):
            raise NotFound(f"no aircraft {aircraft_id!r}")
        rows = e.store.list_reports(aircraft_id, limit=limit, offset=offset, newest_first=newest_first)
        return {"aircraft_id": aircraft_id, "n_reports": e.store.count_reports(aircraft_id), "limit": limit, "offset": offset, "reports": [r.to_dict() for r in rows]}

    # ------------------------------------------------------------------------------------------ upload (P10.4, P10.5)
    @app.post("/v1/aircraft/{aircraft_id}/flights")
    def upload(aircraft_id: str, file: UploadFile = File(...), flight_id: Optional[str] = Form(None)):
        e = eng()
        ids(aircraft_id, flight_id)
        data = file.file.read(ingest.MAX_UPLOAD_BYTES + 1)
        fid = flight_id if flight_id else ingest.default_flight_id(data, file.filename)
        e.check_new_flight(aircraft_id, fid)  # 409 before any computation
        raw = ingest.read_flight(data, file.filename, e.channels, max_rows=e.max_rows)  # 422 with the missing channels
        try:
            report, info = e.process_upload(aircraft_id, fid, raw)
        except ValueError as err:
            raise ingest.IngestError(str(err))
        return Response(content=report.to_json(), media_type="application/json", headers={"X-Processing-Seconds": f"{info['seconds']:.3f}"})

    # ------------------------------------------------------------------------------------------ maintenance (P10.7)
    @app.post("/v1/aircraft/{aircraft_id}/maintenance")
    def maintenance(aircraft_id: str, body: MaintenanceIn):
        ids(aircraft_id)
        when = body.event_time if body.event_time is not None else datetime.now(timezone.utc).isoformat(timespec="seconds")
        return eng().maintenance(aircraft_id, when, body.description)

    # ------------------------------------------------------------------------------------------ stream (P10.6)
    @app.websocket("/v1/aircraft/{aircraft_id}/stream")
    async def stream(ws: WebSocket, aircraft_id: str, flight_id: Optional[str] = None):
        await ws.accept()

        async def send(obj):
            try:
                await ws.send_json(obj)
                return True
            except Exception:
                return False

        async def refuse(detail, code):
            await send({"type": "error", "detail": detail})
            try:
                await ws.close(code=code)
            except Exception:
                pass

        e = eng()
        fid = flight_id if flight_id else secrets.token_hex(8)
        try:
            ids(aircraft_id, fid)
        except BadValue as err:
            await refuse(str(err), 1008)
            return
        if not e.acquire_stream(aircraft_id):
            await refuse(f"a stream of aircraft {aircraft_id!r} is active already", 1013)
            return
        session = None
        reported = False
        try:
            try:
                session = await run_in_threadpool(e.new_session, aircraft_id, fid)
            except Conflict as err:
                await refuse(str(err), 1008)
                return
            await run_in_threadpool(session.checkpoint)
            interval = e.constants["WS_SCORE_INTERVAL_S"]
            if not await send({"type": "ready", "flight_id": fid, "aircraft_id": aircraft_id, "channels": e.channels, "score_interval_s": interval}):
                return
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                text = msg.get("text")
                if text is None:
                    await refuse("text messages only", 1008)
                    return
                try:
                    parsed = parse_message(text, e.channels)
                except RowError as err:
                    await refuse(str(err), 1008)
                    return
                if parsed == END:
                    if session.n < 1:
                        await refuse("end_of_flight with no rows", 1008)
                        return
                    try:
                        report = await run_in_threadpool(e.finish, session)
                    except Conflict as err:
                        await refuse(str(err), 1008)
                        return
                    reported = True
                    await send({"type": "report", "report": report.to_dict()})
                    try:
                        await ws.close(code=1000)
                    except Exception:
                        pass
                    return
                try:
                    n = await run_in_threadpool(session.feed, parsed)
                except ValueError as err:
                    await refuse(str(err), 1008)
                    return
                if n % interval == 0:
                    p = await run_in_threadpool(session.score)
                    await run_in_threadpool(session.checkpoint)
                    if not await send({"type": "score", "step": n, "maintenance_score": p}):
                        return
        except WebSocketDisconnect:
            return
        except EngineError as err:
            await refuse(str(err), 1011)
        except Exception as err:  # the connection must be closed and the state kept, whatever happened
            await refuse(f"internal error: {type(err).__name__}", 1011)
        finally:
            try:
                if session is not None and not reported and not session.closed and session.n > 0:
                    # shielded: the last checkpoint is taken also if the task is cancelled (a shutdown of the server)
                    with anyio.CancelScope(shield=True):
                        await run_in_threadpool(session.checkpoint)
            except Exception:
                pass
            finally:
                e.release_stream(aircraft_id)

    return app


app = create_app()
