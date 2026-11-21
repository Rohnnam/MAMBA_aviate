"""P10.5 (DEC-77 (d)). Read an uploaded flight (CSV or parquet) and check its channels against configs/channels_ngafid.yaml.

The result is a float32 array (rows, channels) in the order of the channel file, raw values in the unit of the file, every value that is not finite set to NaN
(a missing value; +-inf is missing everywhere in the pipeline). No normalisation is done here: the locked `data.ngafid.prepare_input` does that.

An error is an IngestError (HTTP 422). If channels are missing it carries the list (`missing_channels`, in the order of the channel file).
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path

import numpy as np

MAX_FLIGHT_ROWS = 50000  # 13.9 hours at 1 Hz. A guard of the service, not a PLAN value (DEC-77 (d)).
MAX_UPLOAD_BYTES = 64 * 1024 * 1024  # a guard of the service, not a PLAN value
MISSING_TOKENS = frozenset({"", "nan", "na", "n/a", "null", "none"})
TIMESTEP = "timestep"
_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SUFFIXES = (".csv", ".parquet", ".pq")


class IngestError(ValueError):
    def __init__(self, message, missing_channels=None):
        super().__init__(message)
        self.message = message
        self.missing_channels = missing_channels

    def detail(self):
        d = {"message": self.message}
        if self.missing_channels is not None:
            d["missing_channels"] = list(self.missing_channels)
        return d


def detect_format(data: bytes, filename):
    """'csv' or 'parquet': by the suffix .csv or .parquet/.pq, else by the magic bytes PAR1 at the start, else csv."""
    name = (filename or "").lower()
    if name.endswith(".csv"):
        return "csv"
    if name.endswith((".parquet", ".pq")):
        return "parquet"
    return "parquet" if data[:4] == b"PAR1" else "csv"


def default_flight_id(data: bytes, filename):
    """The file name without its suffix if that is a legal id, else the first 16 hex characters of the sha256 of the bytes (DEC-77 (d))."""
    if filename:
        stem = Path(str(filename).replace("\\", "/")).name
        for s in _SUFFIXES:
            if stem.lower().endswith(s):
                stem = stem[: -len(s)]
                break
        if _ID_RE.match(stem):
            return stem
    return hashlib.sha256(data).hexdigest()[:16]


def _to_float64_csv(col, name):
    """A text column to float64. Missing tokens become NaN; any other text that is not a number is an error."""
    import pandas as pd

    s = col.astype(str).str.strip()
    missing = s.str.lower().isin(MISSING_TOKENS)
    vals = pd.to_numeric(s.where(~missing), errors="coerce")
    bad = (~missing) & vals.isna()
    if bool(bad.any()):
        first = int(np.flatnonzero(bad.to_numpy())[0])
        raise IngestError(f"column {name!r}, row {first + 1}: {s.iloc[first][:40]!r} is not a number (a missing value is an empty cell, nan, NA, N/A, null or None)")
    return vals.to_numpy(dtype=np.float64, na_value=np.nan)


def _read_csv(data: bytes):
    import pandas as pd

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise IngestError("the file is not UTF-8 text (a CSV file is expected)")
    try:
        header = next(csv.reader(io.StringIO(text)))
    except StopIteration:
        raise IngestError("the file is empty")
    except csv.Error as e:
        raise IngestError(f"the CSV header cannot be read: {e}")
    header = [h.strip() for h in header]
    dup = sorted({h for h in header if header.count(h) > 1})
    if dup:
        raise IngestError(f"duplicate column names: {dup}")
    try:
        df = pd.read_csv(io.StringIO(text), header=None, skiprows=1, names=header, dtype=str, keep_default_na=False, na_filter=False, skipinitialspace=True)
    except (pd.errors.ParserError, ValueError) as e:
        raise IngestError(f"the CSV rows cannot be read: {str(e)[:200]}")
    return df, True


def _read_parquet(data: bytes):
    try:
        import pyarrow.parquet as pq
    except ImportError:  # pragma: no cover - pyarrow is a dependency of data/ngafid.py
        raise IngestError("parquet files cannot be read here: pyarrow is not installed")
    try:
        table = pq.read_table(io.BytesIO(data))
    except Exception as e:  # pyarrow raises several error types
        raise IngestError(f"the parquet file cannot be read: {str(e)[:200]}")
    names = list(table.column_names)
    dup = sorted({h for h in names if names.count(h) > 1})
    if dup:
        raise IngestError(f"duplicate column names: {dup}")
    return table.to_pandas(), False


def _numeric(df, name, is_text):
    import pandas as pd

    col = df[name]
    if is_text:
        return _to_float64_csv(col, name)
    if pd.api.types.is_bool_dtype(col) or not pd.api.types.is_numeric_dtype(col):
        raise IngestError(f"column {name!r} is not numeric (type {col.dtype})")
    return col.to_numpy(dtype=np.float64, na_value=np.nan)


def read_flight(data: bytes, filename, channel_names, max_rows=MAX_FLIGHT_ROWS, max_bytes=MAX_UPLOAD_BYTES):
    """The raw rows of an uploaded flight: float32 (T, len(channel_names)), NaN for every missing or non-finite value. Raises IngestError."""
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise IngestError("the file is empty")
    if len(data) > max_bytes:
        raise IngestError(f"the file is {len(data)} bytes; the limit is {max_bytes}")
    data = bytes(data)
    kind = detect_format(data, filename)
    df, is_text = _read_csv(data) if kind == "csv" else _read_parquet(data)
    cols = [str(c) for c in df.columns]
    if len(set(cols)) != len(cols):
        raise IngestError("duplicate column names")
    missing = [c for c in channel_names if c not in cols]
    if missing:
        raise IngestError(f"{len(missing)} of {len(channel_names)} channels are missing: {missing}", missing_channels=missing)
    n = int(len(df))
    if n < 1:
        raise IngestError("the file has no rows")
    if n > max_rows:
        raise IngestError(f"the file has {n} rows; the limit is {max_rows}")
    order = None
    if TIMESTEP in cols:
        ts = _numeric(df, TIMESTEP, is_text)
        if not np.isfinite(ts).all():
            raise IngestError(f"column {TIMESTEP!r} has a value that is not a finite number")
        order = np.argsort(ts, kind="stable")
    x = np.empty((n, len(channel_names)), dtype=np.float64)
    for j, name in enumerate(channel_names):
        x[:, j] = _numeric(df, name, is_text)
    if order is not None:
        x = x[order]
    with np.errstate(over="ignore"):
        out = x.astype(np.float32)
    out[~np.isfinite(out)] = np.nan  # +-inf (and a float64 value beyond float32) is a missing value
    return out
