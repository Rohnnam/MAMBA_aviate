"""P9.5 / G9.3: the envelope checker. Schema in grounding/envelopes_c172s.yaml. It holds no limit values (the user enters them, P9.4).  (DEC-68 (b).)

check_flight(cfg, flight) -> "not configured" | list of {channel, value, limit, source}   (CONTEXT 11.4 envelope_violations)
validate(cfg, channels)   -> list of problems with the file
gate_g93(cfg, channels)   -> list of problems; empty = G9.3 PASS (every limit has a POH section and page, or FB9.1 disabled the envelopes)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ENVELOPES = ROOT / "grounding" / "envelopes_c172s.yaml"
CHANNELS = ROOT / "configs" / "channels_ngafid.yaml"
SCHEMA = "envelopes_c172s/1"
NOT_CONFIGURED = "not configured"
ALLOWED_GROUPS = ("monitoring", "mixed")
KINDS = ("max", "min")
FILE_KEYS = ("schema", "enabled", "source_document", "limits")
LIMIT_REQUIRED = ("channel", "kind", "value", "unit", "poh_section", "poh_page")
LIMIT_OPTIONAL = ("min_duration_s", "note")
DEFAULT_MIN_DURATION_S = 1.0


def load(path=ENVELOPES):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def channel_info(path=CHANNELS):
    """{channel name: {"group": ..., "unit": ...}} from configs/channels_ngafid.yaml."""
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {c["name"]: {"group": c["group"], "unit": c["unit"]} for c in d["channels"]}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(cfg, channels):
    """Problems with the shape of the file and of each limit (empty list = fine). `channels` = channel_info()."""
    if not isinstance(cfg, dict):
        return ["the file is not a mapping"]
    p = []
    if sorted(cfg) != sorted(FILE_KEYS):
        p.append(f"the keys of the file are {sorted(cfg)}, expected {sorted(FILE_KEYS)}")
        return p
    if cfg["schema"] != SCHEMA:
        p.append(f"schema is {cfg['schema']!r}, expected {SCHEMA!r}")
    if not isinstance(cfg["enabled"], bool):
        p.append("enabled must be true or false")
    if not isinstance(cfg["source_document"], str):
        p.append("source_document must be a string")
    if not isinstance(cfg["limits"], list):
        p.append("limits must be a list")
        return p
    if cfg["limits"] and isinstance(cfg["source_document"], str) and not cfg["source_document"].strip():
        p.append("source_document is empty but limits are entered: write the title and revision of the POH you read")
    seen = set()
    for i, lim in enumerate(cfg["limits"], start=1):
        tag = f"limit {i}"
        if not isinstance(lim, dict):
            p.append(f"{tag}: not a mapping")
            continue
        keys = set(lim)
        missing = [k for k in LIMIT_REQUIRED if k not in keys]
        extra = sorted(keys - set(LIMIT_REQUIRED) - set(LIMIT_OPTIONAL))
        if missing:
            p.append(f"{tag}: missing field(s) {missing}")
        if extra:
            p.append(f"{tag}: unknown field(s) {extra}")
        if missing:
            continue
        ch = lim["channel"]
        if ch not in channels:
            p.append(f"{tag}: channel {ch!r} is not a channel of configs/channels_ngafid.yaml")
        elif channels[ch]["group"] not in ALLOWED_GROUPS:
            p.append(f"{tag}: channel {ch!r} is in group {channels[ch]['group']!r}; envelope limits are for monitoring and mixed channels only")
        elif lim["unit"] != channels[ch]["unit"]:
            p.append(f"{tag}: unit {lim['unit']!r} differs from the unit of {ch!r} in configs/channels_ngafid.yaml ({channels[ch]['unit']!r}); convert the number and say so in note")
        if lim["kind"] not in KINDS:
            p.append(f"{tag}: kind is {lim['kind']!r}, expected 'max' or 'min'")
        if not _is_number(lim["value"]):
            p.append(f"{tag}: value must be a finite number")
        for k in ("poh_section", "poh_page"):
            if not isinstance(lim[k], str):
                p.append(f"{tag}: {k} must be a string (write the number in quotes)")
        if "min_duration_s" in lim and not (_is_number(lim["min_duration_s"]) and lim["min_duration_s"] >= 0):
            p.append(f"{tag}: min_duration_s must be a number >= 0")
        if "note" in lim and not isinstance(lim["note"], str):
            p.append(f"{tag}: note must be a string")
        key = (lim["channel"], lim["kind"], lim["value"])
        if key in seen:
            p.append(f"{tag}: the same channel, kind and value appear twice")
        seen.add(key)
    return p


def gate_g93(cfg, channels):
    """G9.3: each limit has a POH section and page, or the envelopes are disabled by FB9.1. Returns problems (empty = PASS)."""
    p = validate(cfg, channels)
    if p:
        return p
    if cfg["enabled"] is False:
        return []
    if not cfg["limits"]:
        return ["enabled is true but no limit is entered: enter the limits (P9.4) or set enabled: false (FB9.1)"]
    out = []
    for i, lim in enumerate(cfg["limits"], start=1):
        for k in ("poh_section", "poh_page"):
            if not lim[k].strip():
                out.append(f"limit {i} ({lim['channel']}): {k} is empty")
    return out


def source_string(lim):
    """The `source` of a violation, as in CONTEXT 11.4: 'POH 172S §2 p.14'."""
    return f"POH 172S §{lim['poh_section'].strip()} p.{lim['poh_page'].strip()}"


def limit_string(lim):
    """The `limit` of a violation (a string in CONTEXT 11.4), for example 'max 245 degF'."""
    return f"{lim['kind']} {lim['value']:g} {lim['unit']}"


def _longest_runs(bad):
    """(start, length) of each maximal run of True in a boolean array."""
    if not bad.any():
        return []
    b = np.concatenate(([False], bad, [False]))
    d = np.diff(b.astype(np.int8))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), (ends - starts).tolist()))


def check_flight(cfg, flight, dt_s=1.0):
    """Check one flight against the limits.

    flight: {channel name: 1-D sequence of raw values in the unit of configs/channels_ngafid.yaml} (NaN = missing).
    dt_s:   seconds between samples (the caller's duty; NGAFID rows are 1 Hz in the P2 pipeline).
    Returns "not configured" if the envelopes are disabled (FB9.1) or no limit is entered; otherwise a list (maybe empty) of
    {"channel", "value", "limit", "source"}, one per limit that was violated, in the order of the file. `value` is the most extreme value in the
    stretches that last at least min_duration_s.
    """
    if not isinstance(cfg, dict) or cfg.get("enabled") is not True or not cfg.get("limits"):
        return NOT_CONFIGURED
    if not (_is_number(dt_s) and dt_s > 0):
        raise ValueError("dt_s must be a positive number")
    out = []
    for lim in cfg["limits"]:
        ch = lim["channel"]
        if ch not in flight:
            raise ValueError(f"the flight has no channel {ch!r}")
        x = np.asarray(flight[ch], dtype=float)
        if x.ndim != 1:
            raise ValueError(f"channel {ch!r} is not one-dimensional")
        with np.errstate(invalid="ignore"):
            bad = x > lim["value"] if lim["kind"] == "max" else x < lim["value"]
        need = max(1, int(math.ceil(float(lim.get("min_duration_s", DEFAULT_MIN_DURATION_S)) / dt_s - 1e-9)))
        worst = None
        for s, n in _longest_runs(bad):
            if n >= need:
                seg = x[s:s + n]
                v = float(seg.max() if lim["kind"] == "max" else seg.min())
                if worst is None or (v > worst if lim["kind"] == "max" else v < worst):
                    worst = v
        if worst is not None:
            out.append({"channel": ch, "value": worst, "limit": limit_string(lim), "source": source_string(lim)})
    return out
