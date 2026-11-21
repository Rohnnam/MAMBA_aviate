"""P10.4 to P10.6 (DEC-77 (m)). The flight logs: the raw rows of a finished flight, kept for replay and for the dashboard (CONTEXT 11.1).

One file per flight: <logs>/<aircraft_id>/<flight_id>.npz with x float32 (T, C) (raw values, non-finite values as NaN), the channel names and a meta JSON.
Written to a temporary name and renamed; never overwritten. The ids are checked with the id pattern of the store and are not made only of dots, so a path cannot leave the folder.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from serve.state_store import BadValue, check_id

SCHEMA = "p10_flightlog/1"


def check_name(value, what="id"):
    """The id pattern of the store, and not '.' or '..' (legal ids of the store, but folder names: '..' would put the file outside the logs folder)."""
    check_id(value, what)
    if set(value) <= {"."}:
        raise BadValue(f"{what} {value!r} cannot be used: an id made only of dots is a folder name")
    return value


def log_path(logs_dir, aircraft_id, flight_id) -> Path:
    check_name(aircraft_id, "aircraft_id")
    check_name(flight_id, "flight_id")
    return Path(logs_dir) / aircraft_id / f"{flight_id}.npz"


def log_exists(logs_dir, aircraft_id, flight_id) -> bool:
    return log_path(logs_dir, aircraft_id, flight_id).exists()


def write_log(logs_dir, aircraft_id, flight_id, x, channels, meta) -> Path:
    """Write the log of one flight. FileExistsError if there is one already (a log is never overwritten)."""
    final = log_path(logs_dir, aircraft_id, flight_id)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != len(channels):
        raise ValueError(f"x must have shape (rows >= 1, {len(channels)}), not {x.shape}")
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise FileExistsError(str(final))
    doc = json.dumps({"schema": SCHEMA, "flight_id": flight_id, "aircraft_id": aircraft_id, "rows": int(x.shape[0]), **meta}, sort_keys=True, allow_nan=False)
    tmp = final.with_name(f".{final.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, x=x, channels=np.array(list(channels)), meta=np.array(doc))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    finally:
        if tmp.exists():
            tmp.unlink()
    return final


def read_log(path):
    """(x float32 (T, C), channels list, meta dict)."""
    with np.load(Path(path), allow_pickle=False) as d:
        x = np.array(d["x"], dtype=np.float32)
        channels = [str(c) for c in d["channels"]]
        meta = json.loads(str(d["meta"]))
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file")
    return x, channels, meta


def remove_log(logs_dir, aircraft_id, flight_id) -> bool:
    p = log_path(logs_dir, aircraft_id, flight_id)
    if p.exists():
        p.unlink()
        return True
    return False
