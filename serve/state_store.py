"""P10.3. The state store of the service: one SQLite file. Tables aircraft, flights (the report JSON), live_state (StateBundle bytes), embeddings (a FIFO of EMBED_FIFO
flight representations R per aircraft) and maintenance.  (PLAN P10.3, D1, D2, D16; DEC-76 (g).)

  - Every connection lives for one call (a transaction); SQLite takes the locks (WAL, 30 s busy timeout), so threads and processes can share the file.
  - A report is written once for each (aircraft_id, flight_id). It is stored as the JSON of the FlightReport and is validated again when it is read (G10.1 at the boundary).
  - finish_flight is the end of a flight in ONE transaction: the report, the representation R (the FIFO drops the oldest beyond EMBED_FIFO) and the end of the live state of
    that flight. record_maintenance stores the event and clears the live state of the aircraft in ONE transaction (D1, D2).
  - Nothing here reads a StateBundle: it is bytes. What else the service keeps with it (the carried forward-fill values, DEC-36) goes into `meta` (JSON); P10C decides.
  - Aircraft are made by the first write for them. Reads of an unknown aircraft raise NotFound.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import math
import re
import sqlite3
from pathlib import Path

import numpy as np

from grounding.report import FlightReport
from serve.constants import service_constants

SCHEMA_VERSION = 1
ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
MAX_BUNDLE_BYTES = 16 * 1024 * 1024
MAX_DESCRIPTION = 500
MAX_EMBED_DIM = 4096
MAX_PAGE = 1000
TABLES = ("aircraft", "flights", "live_state", "embeddings", "maintenance")
DDL = """
CREATE TABLE aircraft (aircraft_id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
CREATE TABLE flights (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  aircraft_id TEXT NOT NULL REFERENCES aircraft(aircraft_id),
  flight_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  model_version TEXT NOT NULL,
  maintenance_score REAL NOT NULL,
  validity_status TEXT NOT NULL,
  binary_flag INTEGER NOT NULL,
  report_json TEXT NOT NULL,
  UNIQUE (aircraft_id, flight_id));
CREATE TABLE live_state (
  aircraft_id TEXT PRIMARY KEY REFERENCES aircraft(aircraft_id),
  flight_id TEXT NOT NULL,
  bundle BLOB NOT NULL,
  step_count INTEGER NOT NULL,
  meta_json TEXT NOT NULL,
  updated_at TEXT NOT NULL);
CREATE TABLE embeddings (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  aircraft_id TEXT NOT NULL REFERENCES aircraft(aircraft_id),
  flight_id TEXT NOT NULL,
  dim INTEGER NOT NULL,
  r BLOB NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (aircraft_id, flight_id));
CREATE TABLE maintenance (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  aircraft_id TEXT NOT NULL REFERENCES aircraft(aircraft_id),
  event_time TEXT NOT NULL,
  description TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  cleared_live_state INTEGER NOT NULL);
CREATE INDEX flights_by_aircraft ON flights(aircraft_id, seq);
CREATE INDEX embeddings_by_aircraft ON embeddings(aircraft_id, seq);
CREATE INDEX maintenance_by_aircraft ON maintenance(aircraft_id, id);
"""


class StoreError(Exception):
    """Base class of the errors of the store."""


class NotFound(StoreError):
    """The aircraft, the flight or the report does not exist."""


class Duplicate(StoreError):
    """The report (aircraft_id, flight_id) or the representation of that flight exists already."""


class BadValue(StoreError):
    """An argument is not acceptable (an id, a number that is not finite, a time that is not ISO 8601, a size)."""


def _now():
    return dt.datetime.now(dt.timezone.utc)


def _is_int(x):
    """A whole number; True and False are not numbers here."""
    return isinstance(x, int) and not isinstance(x, bool)


def check_id(value, what="id"):
    if not isinstance(value, str) or not ID_RE.match(value):
        raise BadValue(f"{what} must be 1 to 64 characters of A-Z a-z 0-9 . _ - ; got {value!r}")
    return value


def check_iso_time(value, what="event_time"):
    """An ISO 8601 date or date-time (the string is kept as given, without surrounding spaces). Python 3.11 or later: datetime.fromisoformat takes a date alone."""
    if not isinstance(value, str) or not value.strip():
        raise BadValue(f"{what} must be an ISO 8601 date or date-time string")
    v = value.strip()
    try:
        dt.datetime.fromisoformat(v)
    except ValueError:
        raise BadValue(f"{what} {value!r} is not an ISO 8601 date or date-time")
    return v


class StateStore:
    def __init__(self, path, embed_fifo=None, clock=None):
        if str(path) == ":memory:" or not str(path):
            raise BadValue("the store is a file (connections are made for each call); ':memory:' is not supported")
        self.path = Path(path)
        self.embed_fifo = int(service_constants()["EMBED_FIFO"] if embed_fifo is None else embed_fifo)
        if self.embed_fifo < 1:
            raise BadValue("embed_fifo must be 1 or more")
        self._clock = clock or _now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------------------------------ plumbing
    def _now_text(self):
        return self._clock().astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _connect(self):
        try:
            con = sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
            con.execute("PRAGMA busy_timeout=30000")
            con.execute("PRAGMA foreign_keys=ON")
        except sqlite3.DatabaseError as e:
            raise StoreError(f"{self.path} cannot be opened as a SQLite file: {e}")
        return con

    @contextlib.contextmanager
    def _tx(self, write=False):
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield con
            con.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def _init_schema(self):
        try:
            with self._tx(write=True) as con:
                version = con.execute("PRAGMA user_version").fetchone()[0]
                have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
                if version == 0 and not have:
                    for stmt in [s.strip() for s in DDL.split(";") if s.strip()]:
                        con.execute(stmt)
                    con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                elif version != SCHEMA_VERSION or not set(TABLES) <= have:
                    raise StoreError(f"{self.path} is not a FleetState store of schema {SCHEMA_VERSION} (user_version {version}, tables {sorted(have)})")
            con = self._connect()
            try:
                con.execute("PRAGMA journal_mode=WAL")
            finally:
                con.close()
        except sqlite3.DatabaseError as e:
            raise StoreError(f"{self.path} is not usable as a store: {e}")

    def _ensure(self, con, aircraft_id):
        cur = con.execute("INSERT OR IGNORE INTO aircraft(aircraft_id, created_at) VALUES (?, ?)", (aircraft_id, self._now_text()))
        return cur.rowcount == 1

    def _require(self, con, aircraft_id):
        check_id(aircraft_id, "aircraft_id")
        if con.execute("SELECT 1 FROM aircraft WHERE aircraft_id=?", (aircraft_id,)).fetchone() is None:
            raise NotFound(f"aircraft {aircraft_id!r} is not known")

    # ------------------------------------------------------------------------------------------ aircraft
    def ensure_aircraft(self, aircraft_id):
        """Make the aircraft if it is new. True if it was made."""
        check_id(aircraft_id, "aircraft_id")
        with self._tx(write=True) as con:
            return self._ensure(con, aircraft_id)

    def aircraft_exists(self, aircraft_id):
        check_id(aircraft_id, "aircraft_id")
        with self._tx() as con:
            return con.execute("SELECT 1 FROM aircraft WHERE aircraft_id=?", (aircraft_id,)).fetchone() is not None

    def list_aircraft(self):
        with self._tx() as con:
            return [r[0] for r in con.execute("SELECT aircraft_id FROM aircraft ORDER BY aircraft_id")]

    # ------------------------------------------------------------------------------------------ reports
    def _insert_report(self, con, report):
        if not isinstance(report, FlightReport):
            raise BadValue("a FlightReport is expected")
        self._ensure(con, report.aircraft_id)
        try:
            cur = con.execute(
                "INSERT INTO flights(aircraft_id, flight_id, created_at, model_version, maintenance_score, validity_status, binary_flag, report_json) VALUES (?,?,?,?,?,?,?,?)",
                (report.aircraft_id, report.flight_id, self._now_text(), report.model_version, report.maintenance_score, report.validity_status,
                 int(report.binary_flag.value), report.to_json()))
        except sqlite3.IntegrityError:
            raise Duplicate(f"a report of flight {report.flight_id!r} of aircraft {report.aircraft_id!r} exists already (reports are written once)")
        return cur.lastrowid

    def add_report(self, report):
        """Store a report (the aircraft is made if it is new). Returns its sequence number. Duplicate if the flight has a report already."""
        with self._tx(write=True) as con:
            return self._insert_report(con, report)

    @staticmethod
    def _load(row):
        try:
            return FlightReport.model_validate_json(row[0])
        except Exception as e:
            raise StoreError(f"a stored report does not agree with the FlightReport schema: {str(e)[:200]}")

    def get_report(self, aircraft_id, flight_id):
        check_id(flight_id, "flight_id")
        with self._tx() as con:
            self._require(con, aircraft_id)
            row = con.execute("SELECT report_json FROM flights WHERE aircraft_id=? AND flight_id=?", (aircraft_id, flight_id)).fetchone()
        if row is None:
            raise NotFound(f"no report of flight {flight_id!r} of aircraft {aircraft_id!r}")
        return self._load(row)

    def list_reports(self, aircraft_id, limit=100, offset=0, newest_first=True):
        if not (_is_int(limit) and 1 <= limit <= MAX_PAGE and _is_int(offset) and offset >= 0):
            raise BadValue(f"limit must be 1 to {MAX_PAGE} and offset 0 or more")
        with self._tx() as con:
            self._require(con, aircraft_id)
            rows = con.execute(f"SELECT report_json FROM flights WHERE aircraft_id=? ORDER BY seq {'DESC' if newest_first else 'ASC'} LIMIT ? OFFSET ?",
                               (aircraft_id, limit, offset)).fetchall()
        return [self._load(r) for r in rows]

    def count_reports(self, aircraft_id):
        with self._tx() as con:
            self._require(con, aircraft_id)
            return con.execute("SELECT COUNT(*) FROM flights WHERE aircraft_id=?", (aircraft_id,)).fetchone()[0]

    # ------------------------------------------------------------------------------------------ live state
    def put_live(self, aircraft_id, flight_id, bundle, step_count, meta=None):
        """Keep the live in-flight state of the aircraft (one row; it replaces the earlier one). bundle: the bytes of a serialized StateBundle."""
        check_id(aircraft_id, "aircraft_id")
        check_id(flight_id, "flight_id")
        if not isinstance(bundle, (bytes, bytearray)) or not 0 < len(bundle) <= MAX_BUNDLE_BYTES:
            raise BadValue(f"bundle must be 1 to {MAX_BUNDLE_BYTES} bytes")
        if not _is_int(step_count) or step_count < 0:
            raise BadValue("step_count must be a whole number of 0 or more")
        try:
            meta_json = json.dumps({} if meta is None else meta, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as e:
            raise BadValue(f"meta must be JSON (finite numbers): {e}")
        with self._tx(write=True) as con:
            self._ensure(con, aircraft_id)
            con.execute(
                "INSERT INTO live_state(aircraft_id, flight_id, bundle, step_count, meta_json, updated_at) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(aircraft_id) DO UPDATE SET flight_id=excluded.flight_id, bundle=excluded.bundle, step_count=excluded.step_count, "
                "meta_json=excluded.meta_json, updated_at=excluded.updated_at",
                (aircraft_id, flight_id, bytes(bundle), step_count, meta_json, self._now_text()))

    def get_live(self, aircraft_id):
        """{flight_id, bundle (bytes), step_count, meta, updated_at} or None."""
        with self._tx() as con:
            self._require(con, aircraft_id)
            row = con.execute("SELECT flight_id, bundle, step_count, meta_json, updated_at FROM live_state WHERE aircraft_id=?", (aircraft_id,)).fetchone()
        if row is None:
            return None
        return {"flight_id": row[0], "bundle": bytes(row[1]), "step_count": row[2], "meta": json.loads(row[3]), "updated_at": row[4]}

    def clear_live(self, aircraft_id):
        """Remove the live state of the aircraft. True if there was one."""
        with self._tx(write=True) as con:
            self._require(con, aircraft_id)
            return con.execute("DELETE FROM live_state WHERE aircraft_id=?", (aircraft_id,)).rowcount > 0

    # ------------------------------------------------------------------------------------------ embeddings
    @staticmethod
    def _vector(r):
        v = np.asarray(r)
        if v.ndim != 1 or not 1 <= v.size <= MAX_EMBED_DIM or v.dtype.kind not in "fiu":
            raise BadValue(f"R must be a 1-D array of 1 to {MAX_EMBED_DIM} numbers")
        v = v.astype("<f4")
        if not np.isfinite(v).all():
            raise BadValue("R has a value that is not finite")
        return v

    def _push(self, con, aircraft_id, flight_id, r):
        v = self._vector(r)
        row = con.execute("SELECT dim FROM embeddings WHERE aircraft_id=? ORDER BY seq DESC LIMIT 1", (aircraft_id,)).fetchone()
        if row is not None and row[0] != v.size:
            raise BadValue(f"R has {v.size} values; the representations of this aircraft have {row[0]}")
        try:
            con.execute("INSERT INTO embeddings(aircraft_id, flight_id, dim, r, created_at) VALUES (?,?,?,?,?)", (aircraft_id, flight_id, v.size, v.tobytes(), self._now_text()))
        except sqlite3.IntegrityError:
            raise Duplicate(f"a representation of flight {flight_id!r} of aircraft {aircraft_id!r} exists already")
        con.execute(
            "DELETE FROM embeddings WHERE aircraft_id=? AND seq NOT IN (SELECT seq FROM embeddings WHERE aircraft_id=? ORDER BY seq DESC LIMIT ?)",
            (aircraft_id, aircraft_id, self.embed_fifo))
        return con.execute("SELECT COUNT(*) FROM embeddings WHERE aircraft_id=?", (aircraft_id,)).fetchone()[0]

    def push_embedding(self, aircraft_id, flight_id, r):
        """Add the representation R of a flight to the FIFO of the aircraft. Returns how many are kept (at most EMBED_FIFO)."""
        check_id(aircraft_id, "aircraft_id")
        check_id(flight_id, "flight_id")
        with self._tx(write=True) as con:
            self._ensure(con, aircraft_id)
            return self._push(con, aircraft_id, flight_id, r)

    def get_embeddings(self, aircraft_id):
        """(flight_ids, array of shape (n, dim) float32), oldest first. ([], empty (0, 0) array) if there is none."""
        with self._tx() as con:
            self._require(con, aircraft_id)
            rows = con.execute("SELECT flight_id, dim, r FROM embeddings WHERE aircraft_id=? ORDER BY seq", (aircraft_id,)).fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        return [r[0] for r in rows], np.stack([np.frombuffer(r[2], dtype="<f4", count=r[1]) for r in rows]).astype(np.float32)

    # ------------------------------------------------------------------------------------------ the end of a flight
    def finish_flight(self, report, r):
        """The end of a flight, all or nothing: store the report, add R to the FIFO, end the live state of THIS flight (a live state of another flight stays).
        Duplicate (and nothing is changed) if the flight has a report or a representation already."""
        with self._tx(write=True) as con:
            seq = self._insert_report(con, report)
            kept = self._push(con, report.aircraft_id, report.flight_id, r)
            ended = con.execute("DELETE FROM live_state WHERE aircraft_id=? AND flight_id=?", (report.aircraft_id, report.flight_id)).rowcount > 0
        return {"seq": seq, "n_embeddings": kept, "ended_live_state": ended}

    # ------------------------------------------------------------------------------------------ maintenance
    def record_maintenance(self, aircraft_id, event_time, description=""):
        """Store a maintenance event and clear the live state of the aircraft, in one transaction (P10.7, D1, D2). The FIFO and the reports stay."""
        check_id(aircraft_id, "aircraft_id")
        event_time = check_iso_time(event_time)
        if not isinstance(description, str) or len(description) > MAX_DESCRIPTION or any(ord(c) < 32 and c not in "\t\n" for c in description):
            raise BadValue(f"description must be text of at most {MAX_DESCRIPTION} characters")
        with self._tx(write=True) as con:
            self._ensure(con, aircraft_id)
            cleared = con.execute("DELETE FROM live_state WHERE aircraft_id=?", (aircraft_id,)).rowcount > 0
            recorded = self._now_text()
            cur = con.execute("INSERT INTO maintenance(aircraft_id, event_time, description, recorded_at, cleared_live_state) VALUES (?,?,?,?,?)",
                              (aircraft_id, event_time, description.strip(), recorded, int(cleared)))
        return {"id": cur.lastrowid, "aircraft_id": aircraft_id, "event_time": event_time, "description": description.strip(), "recorded_at": recorded, "cleared_live_state": cleared}

    def list_maintenance(self, aircraft_id):
        with self._tx() as con:
            self._require(con, aircraft_id)
            rows = con.execute("SELECT id, event_time, description, recorded_at, cleared_live_state FROM maintenance WHERE aircraft_id=? ORDER BY id", (aircraft_id,)).fetchall()
        return [{"id": r[0], "aircraft_id": aircraft_id, "event_time": r[1], "description": r[2], "recorded_at": r[3], "cleared_live_state": bool(r[4])} for r in rows]

    # ------------------------------------------------------------------------------------------ views (no raw tensors)
    def state_info(self, aircraft_id):
        """Metadata for GET .../state (CONTEXT 5.8, 11.3): counts, the live flight, the last report and the last maintenance event. No bundle bytes, no R."""
        with self._tx() as con:
            self._require(con, aircraft_id)
            created = con.execute("SELECT created_at FROM aircraft WHERE aircraft_id=?", (aircraft_id,)).fetchone()[0]
            n_flights = con.execute("SELECT COUNT(*) FROM flights WHERE aircraft_id=?", (aircraft_id,)).fetchone()[0]
            last = con.execute("SELECT flight_id, created_at, model_version FROM flights WHERE aircraft_id=? ORDER BY seq DESC LIMIT 1", (aircraft_id,)).fetchone()
            live = con.execute("SELECT flight_id, step_count, updated_at, length(bundle) FROM live_state WHERE aircraft_id=?", (aircraft_id,)).fetchone()
            emb = con.execute("SELECT COUNT(*), MAX(dim) FROM embeddings WHERE aircraft_id=?", (aircraft_id,)).fetchone()
            n_maint = con.execute("SELECT COUNT(*) FROM maintenance WHERE aircraft_id=?", (aircraft_id,)).fetchone()[0]
            lastm = con.execute("SELECT event_time FROM maintenance WHERE aircraft_id=? ORDER BY id DESC LIMIT 1", (aircraft_id,)).fetchone()
        return {
            "aircraft_id": aircraft_id, "created_at": created, "n_flights": n_flights,
            "last_flight_id": None if last is None else last[0], "last_report_at": None if last is None else last[1], "last_model_version": None if last is None else last[2],
            "live": None if live is None else {"flight_id": live[0], "step_count": live[1], "updated_at": live[2], "bundle_bytes": live[3]},
            "n_embeddings": emb[0], "embedding_dim": emb[1], "embed_fifo": self.embed_fifo,
            "n_maintenance": n_maint, "last_maintenance_time": None if lastm is None else lastm[0],
        }

    def fleet(self):
        """GET /v1/fleet: the latest status of every aircraft, ordered by aircraft_id. An aircraft without a report has null score, status and flight."""
        with self._tx() as con:
            ac = [r[0] for r in con.execute("SELECT aircraft_id FROM aircraft ORDER BY aircraft_id")]
            counts = dict(con.execute("SELECT aircraft_id, COUNT(*) FROM flights GROUP BY aircraft_id").fetchall())
            latest = {r[0]: r for r in con.execute(
                "SELECT aircraft_id, flight_id, created_at, maintenance_score, validity_status, binary_flag, model_version FROM flights "
                "WHERE seq IN (SELECT MAX(seq) FROM flights GROUP BY aircraft_id)")}
            live = {r[0]: r[1] for r in con.execute("SELECT aircraft_id, flight_id FROM live_state")}
            lastm = {r[0]: r[1] for r in con.execute("SELECT aircraft_id, event_time FROM maintenance WHERE id IN (SELECT MAX(id) FROM maintenance GROUP BY aircraft_id)")}
        out = []
        for a in ac:
            r = latest.get(a)
            out.append({
                "aircraft_id": a, "n_flights": counts.get(a, 0),
                "last_flight_id": None if r is None else r[1], "last_report_at": None if r is None else r[2],
                "maintenance_score": None if r is None else r[3], "validity_status": None if r is None else r[4],
                "flag_raised": None if r is None else bool(r[5]), "model_version": None if r is None else r[6],
                "live_flight_id": live.get(a), "last_maintenance_time": lastm.get(a),
            })
        return out

    def integrity_ok(self):
        """SQLite's own integrity check."""
        with self._tx() as con:
            return [r[0] for r in con.execute("PRAGMA integrity_check")] == ["ok"]
