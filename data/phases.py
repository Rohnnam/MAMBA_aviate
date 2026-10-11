"""P2.10. Flight-phase state machine. PLAN Table P2-A and decision D6. CONTEXT 5.4.

The machine reads three raw columns only: AltMSL, IAS, VSpd. It never reads RPM or any health channel.
It is causal: the phase at second t uses the values of seconds 0 to t and nothing later.
The same rule is written twice, and the two must give the same answer (check G2.6):

    PhaseMachine.step(alt, ias, vspd) -> phase id      one row at a time. This is the serving path.
                                                       Its state can be saved and loaded (P4E StateBundle).
    segment_phases(alt, ias, vspd)    -> int8 array    a whole flight at once. This is the training path.

Units are those of the NGAFID columns as assumed in configs/channels_ngafid.yaml (ft, kt, ft/min).
One row is one second. CONFIRM_S counts rows.

The rules of Table P2-A, in the words of this file
  h = AltMSL - field elevation. Field elevation = median of the non-missing AltMSL values of the first
  FIELD_WINDOW_S seconds. At second t < FIELD_WINDOW_S the window holds the seconds 0 to t (the current second included).
  From second FIELD_WINDOW_S on, the value does not change.

  Phase conditions (a condition that needs a missing value is false):
    TAXI              IAS <  IAS_TAXI_MAX_KT and h <  H_TAXI_MAX_FT
    TAKEOFF           IAS >= IAS_TAXI_MAX_KT and h <  H_TAKEOFF_MAX_FT
    CLIMB             VSpd >  VSPD_LEVEL_FPM and h >= H_TAKEOFF_MAX_FT
    CRUISE            |VSpd| <= VSPD_LEVEL_FPM and h >= H_CRUISE_MIN_FT
    DESCENT           VSpd < -VSPD_LEVEL_FPM and h >= H_CRUISE_MIN_FT
    APPROACH_LANDING  h <  H_CRUISE_MIN_FT and VSpd < -VSPD_LEVEL_FPM

  A phase becomes active when its condition has been true for CONFIRM_S consecutive seconds
  and the active phase is one of its permitted previous phases (PERMIT below). Otherwise the active phase stays.
  The start phase is TAXI.

Choices that Table P2-A does not state. Each one is the simplest reading:
  1. Missing values. The machine carries the last non-missing AltMSL, IAS, and VSpd forward. Before the first
     non-missing value of a column, that column is missing and every condition that needs it is false.
     The field-elevation window skips missing AltMSL values. It does not repeat the carried value.
  2. A phase is active from the second in which it is confirmed. There is no look-back. This is what makes the machine causal.
  3. At most one change per second. If two phases are confirmed in the same second and both permit the active
     phase, the one that comes first in Table P2-A order (PHASES below) wins.
  4. A counter keeps counting while the phase is not permitted. If the active phase changes later and the
     counter is already at CONFIRM_S or more, the change happens at once, in the second after the active phase changed.
  5. Touch-and-go. TAKEOFF can follow TAXI only (Table P2-A). After a touch-and-go the roll is labelled
     APPROACH_LANDING until CLIMB is confirmed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "phases.yaml"

PHASES = ("TAXI", "TAKEOFF", "CLIMB", "CRUISE", "DESCENT", "APPROACH_LANDING")
PHASE_ID = {name: i for i, name in enumerate(PHASES)}
N_PHASES = len(PHASES)
TAXI, TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH_LANDING = range(N_PHASES)

# PERMIT[p] = the phases from which p may become active (Table P2-A, third column; "start" is TAXI itself).
PERMIT = {
    TAXI: frozenset({TAKEOFF, APPROACH_LANDING}),
    TAKEOFF: frozenset({TAXI}),
    CLIMB: frozenset({TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH_LANDING}),
    CRUISE: frozenset({CLIMB, DESCENT}),
    DESCENT: frozenset({CLIMB, CRUISE}),
    APPROACH_LANDING: frozenset({CLIMB, CRUISE, DESCENT}),
}

THRESHOLD_KEYS = (
    "FIELD_WINDOW_S",
    "IAS_TAXI_MAX_KT",
    "H_TAXI_MAX_FT",
    "H_TAKEOFF_MAX_FT",
    "H_CRUISE_MIN_FT",
    "VSPD_LEVEL_FPM",
    "CONFIRM_S",
)
COLUMNS = ("AltMSL", "IAS", "VSpd")  # the only columns the machine reads


@dataclass(frozen=True)
class PhaseConfig:
    field_window_s: int
    ias_taxi_max_kt: float
    h_taxi_max_ft: float
    h_takeoff_max_ft: float
    h_cruise_min_ft: float
    vspd_level_fpm: float
    confirm_s: int

    @classmethod
    def from_thresholds(cls, d: dict) -> "PhaseConfig":
        missing = [k for k in THRESHOLD_KEYS if k not in d]
        extra = [k for k in d if k not in THRESHOLD_KEYS]
        if missing or extra:
            raise ValueError(f"phase thresholds: missing {missing}, unknown {extra}")
        for k in THRESHOLD_KEYS:
            v = d[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ValueError(f"phase threshold {k} is not a finite number: {v!r}")
        if d["FIELD_WINDOW_S"] < 1 or d["CONFIRM_S"] < 1:
            raise ValueError("FIELD_WINDOW_S and CONFIRM_S must be at least 1")
        return cls(
            field_window_s=int(d["FIELD_WINDOW_S"]),
            ias_taxi_max_kt=float(d["IAS_TAXI_MAX_KT"]),
            h_taxi_max_ft=float(d["H_TAXI_MAX_FT"]),
            h_takeoff_max_ft=float(d["H_TAKEOFF_MAX_FT"]),
            h_cruise_min_ft=float(d["H_CRUISE_MIN_FT"]),
            vspd_level_fpm=float(d["VSPD_LEVEL_FPM"]),
            confirm_s=int(d["CONFIRM_S"]),
        )


def load_phase_config(path=None) -> PhaseConfig:
    doc = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    return PhaseConfig.from_thresholds(doc["thresholds"])


def _f(x) -> float:
    return float(x)


# ----------------------------------------------------------------------------- one row at a time
def _conditions_scalar(h, ias, vs, c: PhaseConfig):
    """The six conditions for one second. A comparison with NaN is false, so a missing value gives false."""
    return (
        (ias < c.ias_taxi_max_kt) and (h < c.h_taxi_max_ft),
        (ias >= c.ias_taxi_max_kt) and (h < c.h_takeoff_max_ft),
        (vs > c.vspd_level_fpm) and (h >= c.h_takeoff_max_ft),
        (abs(vs) <= c.vspd_level_fpm) and (h >= c.h_cruise_min_ft),
        (vs < -c.vspd_level_fpm) and (h >= c.h_cruise_min_ft),
        (h < c.h_cruise_min_ft) and (vs < -c.vspd_level_fpm),
    )


class PhaseMachine:
    """The causal state machine, one row at a time. Use it in serving. State: state_dict() and load_state_dict()."""

    def __init__(self, config: PhaseConfig | None = None):
        self.cfg = config or load_phase_config()
        self.reset()

    def reset(self) -> None:
        self.t = 0  # number of rows seen
        self.active = TAXI
        self.run = [0] * N_PHASES  # consecutive seconds each condition has been true
        self.last = [float("nan")] * 3  # last non-missing AltMSL, IAS, VSpd
        self.window: list[float] = []  # non-missing AltMSL values of the first FIELD_WINDOW_S seconds
        self.field_elev = float("nan")

    def step(self, alt, ias, vspd) -> int:
        c = self.cfg
        alt, ias, vspd = _f(alt), _f(ias), _f(vspd)
        # carry the last non-missing value (a missing value is NaN)
        for i, v in enumerate((alt, ias, vspd)):
            if v == v:
                self.last[i] = v
        if self.t < c.field_window_s and alt == alt:
            self.window.append(alt)
            self.field_elev = float(np.median(np.asarray(self.window, dtype=np.float64)))
        h = self.last[0] - self.field_elev
        cond = _conditions_scalar(h, self.last[1], self.last[2], c)
        for p in range(N_PHASES):
            self.run[p] = self.run[p] + 1 if cond[p] else 0
        for p in range(N_PHASES):  # Table P2-A order. The first confirmed phase that permits the active phase wins.
            if p != self.active and self.run[p] >= c.confirm_s and self.active in PERMIT[p]:
                self.active = p
                break
        self.t += 1
        return self.active

    def state_dict(self) -> dict:
        """Plain Python values. NaN stays NaN. PLAN P4E.1 puts this in the StateBundle."""
        return {
            "t": self.t,
            "active": self.active,
            "run": list(self.run),
            "last": list(self.last),
            "window": list(self.window),
            "field_elev": self.field_elev,
        }

    def load_state_dict(self, s: dict) -> None:
        self.t = int(s["t"])
        self.active = int(s["active"])
        self.run = [int(x) for x in s["run"]]
        self.last = [float(x) for x in s["last"]]
        self.window = [float(x) for x in s["window"]]
        self.field_elev = float(s["field_elev"])


# ----------------------------------------------------------------------------- a whole flight at once
def _conditions_vector(h, ias, vs, c: PhaseConfig):
    """The six conditions for every second. The same rules as _conditions_scalar."""
    with np.errstate(invalid="ignore"):
        return (
            (ias < c.ias_taxi_max_kt) & (h < c.h_taxi_max_ft),
            (ias >= c.ias_taxi_max_kt) & (h < c.h_takeoff_max_ft),
            (vs > c.vspd_level_fpm) & (h >= c.h_takeoff_max_ft),
            (np.abs(vs) <= c.vspd_level_fpm) & (h >= c.h_cruise_min_ft),
            (vs < -c.vspd_level_fpm) & (h >= c.h_cruise_min_ft),
            (h < c.h_cruise_min_ft) & (vs < -c.vspd_level_fpm),
        )


def _ffill1d(a: np.ndarray) -> np.ndarray:
    """Causal forward fill of one column. Leading NaN stays NaN."""
    n = a.shape[0]
    if n == 0:
        return a.copy()
    idx = np.where(np.isnan(a), -1, np.arange(n))
    idx = np.maximum.accumulate(idx)
    out = a[np.clip(idx, 0, None)]
    out[idx < 0] = np.nan
    return out


def _run_length(b: np.ndarray) -> np.ndarray:
    """For each t: the number of consecutive True values that end at t."""
    n = b.shape[0]
    pos = np.arange(n)
    last_false = np.maximum.accumulate(np.where(b, -1, pos))
    return np.where(b, pos - last_false, 0)


def _field_elevation(alt: np.ndarray, window: int) -> np.ndarray:
    n = alt.shape[0]
    fe = np.full(n, np.nan)
    last = np.nan
    for t in range(min(n, window)):
        vals = alt[: t + 1]
        vals = vals[~np.isnan(vals)]
        if vals.size:
            last = float(np.median(vals))
        fe[t] = last
    if n > window:
        fe[window:] = fe[window - 1]
    return fe


def segment_phases(alt, ias, vspd, config: PhaseConfig | None = None) -> np.ndarray:
    """Phase id (0..5) of every second of one flight. Same answer as PhaseMachine, one row at a time (check G2.6)."""
    c = config or load_phase_config()
    alt = np.asarray(alt, dtype=np.float64)
    ias = np.asarray(ias, dtype=np.float64)
    vs = np.asarray(vspd, dtype=np.float64)
    if not (alt.ndim == ias.ndim == vs.ndim == 1 and alt.shape == ias.shape == vs.shape):
        raise ValueError("alt, ias, vspd must be 1-D arrays of the same length")
    n = alt.shape[0]
    out = np.zeros(n, dtype=np.int8)
    if n == 0:
        return out

    fe = _field_elevation(alt, c.field_window_s)
    h = _ffill1d(alt) - fe
    ias_f, vs_f = _ffill1d(ias), _ffill1d(vs)
    cond = _conditions_vector(h, ias_f, vs_f, c)
    confirmed = [np.flatnonzero(_run_length(b) >= c.confirm_s) for b in cond]

    active, start = TAXI, 0
    while start < n:
        best_t, best_p = n, -1
        for p in range(N_PHASES):
            if p == active or active not in PERMIT[p]:
                continue
            k = np.searchsorted(confirmed[p], start)
            if k < confirmed[p].size and confirmed[p][k] < best_t:
                best_t, best_p = int(confirmed[p][k]), p
        if best_p < 0:
            out[start:] = active
            break
        out[start:best_t] = active
        active = best_p
        out[best_t] = active
        start = best_t + 1
    return out


def phase_segments(phases) -> list[tuple[int, int, int]]:
    """Runs of equal phase: (phase id, first second, one past the last second)."""
    phases = np.asarray(phases)
    if phases.size == 0:
        return []
    cut = np.flatnonzero(np.diff(phases) != 0) + 1
    starts = np.concatenate(([0], cut))
    ends = np.concatenate((cut, [phases.size]))
    return [(int(phases[s]), int(s), int(e)) for s, e in zip(starts, ends)]
