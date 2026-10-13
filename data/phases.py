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

Logic revision 2 (LOGIC_REV 2 in configs/phases.yaml). Without the key the machine is revision 1, exactly as above.
Revision 2 changes three things. Each one answers a defect that the review of 20 flights showed (docs/decisions.md):
  a. Ground. The aircraft is on the ground when it is slow and does not climb or descend: IAS < IAS_TAXI_MAX_KT and |V| <= VSPD_LEVEL_FPM.
     Height is not used. (Height is measured from the field of the first 60 s. After a landing at another field it is wrong.)
     TAXI may follow any phase. From a phase other than TAKEOFF and APPROACH_LANDING it needs GROUND_CONFIRM_S seconds, not CONFIRM_S.
  b. Exit from TAXI. A flight phase (CLIMB, CRUISE, DESCENT, APPROACH_LANDING) may follow TAXI when its condition and IAS >= IAS_TAXI_MAX_KT
     have been true for CONFIRM_S seconds. A TAXI label in the air, caused by a dropout of IAS, cannot trap the rest of the flight.
  c. Vertical speed. V is the exponential average of VSpd with the time constant TREND_S seconds: V = V + (VSpd - V) / TREND_S, starting
     with the first non-missing VSpd. TREND_S 1 gives V = VSpd. V replaces VSpd in every condition. A gentle glide that stays under
     VSPD_LEVEL_FPM in each second, but not on average, is then a descent.
  All three changes keep the machine causal. The state is a few numbers (V and the run counters), so its size does not depend on the flight length.

Logic revision 3 (LOGIC_REV 3 in configs/phases.yaml, with the same two extra keys as revision 2). Revision 3 is revision 2 with two more changes. They answer the
diagnosis of revision 2 on 600 fresh DEV flights (docs/decisions.md DEC-22 and DEC-23): slow, level flight high above the field was called TAXI (cap), and a landing at
another field was measured from the first field (reference).
  d. Cap. Slow and level is the ground only close to the reference elevation: TAXI = IAS < IAS_TAXI_MAX_KT and |V| <= VSPD_LEVEL_FPM and h < H_CRUISE_MIN_FT.
     The cap is H_CRUISE_MIN_FT, the same number that starts CRUISE, so a slow level second is TAXI below it and CRUISE at or above it. A missing h is not below the cap.
  e. Reference. h = AltMSL - reference. The reference is the field elevation of the first FIELD_WINDOW_S seconds until the first landing. A landing is a TAXI that
     becomes active right after DESCENT or APPROACH_LANDING. From the second in which such a TAXI has held its condition for GROUND_CONFIRM_S seconds in a row,
     and for as long as it holds it, the reference is the last non-missing AltMSL. After that stop the reference stays where it was. Not before the second FIELD_WINDOW_S.
     So after a landing at another field, h is measured from that field: the next take-off can be TAKEOFF, and the cap is measured from the last field.
     Any other TAXI (at the start, after CRUISE or CLIMB, after TAKEOFF) never moves the reference, so a dropout of IAS in the air cannot move it.
  The state gets one flag (landed: the active TAXI followed DESCENT or APPROACH_LANDING). The reference is field_elev, as before. The size stays constant.
  The training path of revision 3 is a loop over the seconds (the reference depends on the phase), written apart from PhaseMachine.step; check G2.6 compares the two.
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

# Logic revision 2: TAXI may follow any phase. A flight phase may follow TAXI (with IAS >= IAS_TAXI_MAX_KT, see the header).
PERMIT_REV2 = {
    TAXI: frozenset({TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH_LANDING}),
    TAKEOFF: frozenset({TAXI}),
    CLIMB: frozenset({TAXI, TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH_LANDING}),
    CRUISE: frozenset({TAXI, CLIMB, DESCENT}),
    DESCENT: frozenset({TAXI, CLIMB, CRUISE}),
    APPROACH_LANDING: frozenset({TAXI, CLIMB, CRUISE, DESCENT}),
}
FLIGHT_PHASES = (CLIMB, CRUISE, DESCENT, APPROACH_LANDING)  # the phases that need IAS >= IAS_TAXI_MAX_KT when they follow TAXI (revision 2)
FAST_EXIT = frozenset({TAKEOFF, APPROACH_LANDING})  # TAXI after these needs CONFIRM_S, after any other phase GROUND_CONFIRM_S (revision 2)
LANDING_PHASES = frozenset({DESCENT, APPROACH_LANDING})  # a TAXI that follows one of these is a landing; it moves the reference elevation (revision 3)

THRESHOLD_KEYS = (
    "FIELD_WINDOW_S",
    "IAS_TAXI_MAX_KT",
    "H_TAXI_MAX_FT",
    "H_TAKEOFF_MAX_FT",
    "H_CRUISE_MIN_FT",
    "VSPD_LEVEL_FPM",
    "CONFIRM_S",
)
OPTIONAL_KEYS = ("LOGIC_REV", "GROUND_CONFIRM_S", "TREND_S")  # LOGIC_REV 2 and 3 need the other two. LOGIC_REV 1 (or no key) allows none of them.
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
    logic_rev: int = 1
    ground_confirm_s: int = 0  # revisions 2 and 3
    trend_s: int = 1  # revisions 2 and 3

    @classmethod
    def from_thresholds(cls, d: dict) -> "PhaseConfig":
        missing = [k for k in THRESHOLD_KEYS if k not in d]
        extra = [k for k in d if k not in THRESHOLD_KEYS and k not in OPTIONAL_KEYS]
        if missing or extra:
            raise ValueError(f"phase thresholds: missing {missing}, unknown {extra}")
        for k in (*THRESHOLD_KEYS, *[k for k in OPTIONAL_KEYS if k in d]):
            v = d[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ValueError(f"phase threshold {k} is not a finite number: {v!r}")
        if d["FIELD_WINDOW_S"] < 1 or d["CONFIRM_S"] < 1:
            raise ValueError("FIELD_WINDOW_S and CONFIRM_S must be at least 1")
        rev = d.get("LOGIC_REV", 1)
        if rev not in (1, 2, 3):
            raise ValueError(f"LOGIC_REV must be 1, 2 or 3, not {rev!r}")
        ground_confirm_s, trend_s = 0, 1
        if rev == 1:
            stray = [k for k in ("GROUND_CONFIRM_S", "TREND_S") if k in d]
            if stray:
                raise ValueError(f"{stray} are used only with LOGIC_REV 2 or 3")
        else:
            absent = [k for k in ("GROUND_CONFIRM_S", "TREND_S") if k not in d]
            if absent:
                raise ValueError(f"LOGIC_REV {rev} needs {absent}")
            for k in ("GROUND_CONFIRM_S", "TREND_S"):
                if d[k] != int(d[k]):
                    raise ValueError(f"{k} must be a whole number of seconds: {d[k]!r}")
            ground_confirm_s, trend_s = int(d["GROUND_CONFIRM_S"]), int(d["TREND_S"])
            if trend_s < 1:
                raise ValueError("TREND_S must be at least 1")
            if ground_confirm_s < int(d["CONFIRM_S"]):
                raise ValueError("GROUND_CONFIRM_S must not be smaller than CONFIRM_S")
        return cls(
            field_window_s=int(d["FIELD_WINDOW_S"]),
            ias_taxi_max_kt=float(d["IAS_TAXI_MAX_KT"]),
            h_taxi_max_ft=float(d["H_TAXI_MAX_FT"]),
            h_takeoff_max_ft=float(d["H_TAKEOFF_MAX_FT"]),
            h_cruise_min_ft=float(d["H_CRUISE_MIN_FT"]),
            vspd_level_fpm=float(d["VSPD_LEVEL_FPM"]),
            confirm_s=int(d["CONFIRM_S"]),
            logic_rev=int(rev),
            ground_confirm_s=ground_confirm_s,
            trend_s=trend_s,
        )


def load_phase_config(path=None) -> PhaseConfig:
    doc = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    return PhaseConfig.from_thresholds(doc["thresholds"])


def _f(x) -> float:
    return float(x)


# ----------------------------------------------------------------------------- one row at a time
def _conditions_scalar(h, ias, vs, c: PhaseConfig):
    """The six conditions for one second. A comparison with NaN is false, so a missing value gives false.
    vs is VSpd (revision 1) or V (revisions 2 and 3). Revision 3 adds the cap h < H_CRUISE_MIN_FT to TAXI."""
    if c.logic_rev == 1:
        taxi = (ias < c.ias_taxi_max_kt) and (h < c.h_taxi_max_ft)
    else:
        taxi = (ias < c.ias_taxi_max_kt) and (abs(vs) <= c.vspd_level_fpm)
        if c.logic_rev == 3:
            taxi = taxi and (h < c.h_cruise_min_ft)
    return (
        taxi,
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
        self.run_air = [0] * N_PHASES  # revision 2: consecutive seconds each condition and IAS >= IAS_TAXI_MAX_KT have been true
        self.last = [float("nan")] * 3  # last non-missing AltMSL, IAS, VSpd
        self.v = float("nan")  # revision 2: the average V of VSpd
        self.window: list[float] = []  # non-missing AltMSL values of the first FIELD_WINDOW_S seconds
        self.field_elev = float("nan")  # the reference elevation: the field of the first FIELD_WINDOW_S seconds; revision 3 moves it after a landing
        self.landed = False  # revision 3: the active TAXI followed DESCENT or APPROACH_LANDING

    def step(self, alt, ias, vspd) -> int:
        c = self.cfg
        rev2 = c.logic_rev >= 2
        rev3 = c.logic_rev == 3
        alt, ias, vspd = _f(alt), _f(ias), _f(vspd)
        # carry the last non-missing value (a missing value is NaN)
        for i, v in enumerate((alt, ias, vspd)):
            if v == v:
                self.last[i] = v
        if self.t < c.field_window_s and alt == alt:
            self.window.append(alt)
            self.field_elev = float(np.median(np.asarray(self.window, dtype=np.float64)))
        h = self.last[0] - self.field_elev
        vs = self.last[2]
        if rev2:
            if vs == vs:  # the first non-missing VSpd starts the average, the next ones move it
                self.v = vs if (self.v != self.v or c.trend_s == 1) else self.v + (vs - self.v) / c.trend_s
            vs = self.v
        cond = _conditions_scalar(h, self.last[1], vs, c)
        for p in range(N_PHASES):
            self.run[p] = self.run[p] + 1 if cond[p] else 0
        if rev2:
            fast = self.last[1] >= c.ias_taxi_max_kt  # False when IAS is missing
            for p in FLIGHT_PHASES:
                self.run_air[p] = self.run_air[p] + 1 if (cond[p] and fast) else 0
        permit = PERMIT_REV2 if rev2 else PERMIT
        for p in range(N_PHASES):  # Table P2-A order. The first confirmed phase that permits the active phase wins.
            if p == self.active or self.active not in permit[p]:
                continue
            need, seen = c.confirm_s, self.run[p]
            if rev2:
                if p == TAXI and self.active not in FAST_EXIT:
                    need = c.ground_confirm_s
                elif p in FLIGHT_PHASES and self.active == TAXI:
                    seen = self.run_air[p]
            if seen >= need:
                if rev3:
                    self.landed = p == TAXI and self.active in LANDING_PHASES
                self.active = p
                break
        if rev3 and self.t >= c.field_window_s and self.active == TAXI and self.landed and self.run[TAXI] >= c.ground_confirm_s:
            self.field_elev = self.last[0]  # a landing stop: the reference is this field (the stop holds its condition, so AltMSL is known)
        self.t += 1
        return self.active

    def state_dict(self) -> dict:
        """Plain Python values. NaN stays NaN. PLAN P4E.1 puts this in the StateBundle."""
        return {
            "t": self.t,
            "active": self.active,
            "run": list(self.run),
            "run_air": list(self.run_air),
            "last": list(self.last),
            "v": self.v,
            "window": list(self.window),
            "field_elev": self.field_elev,
            "landed": bool(self.landed),
        }

    def load_state_dict(self, s: dict) -> None:
        self.t = int(s["t"])
        self.active = int(s["active"])
        self.run = [int(x) for x in s["run"]]
        self.run_air = [int(x) for x in s.get("run_air", [0] * N_PHASES)]
        self.last = [float(x) for x in s["last"]]
        self.v = float(s.get("v", float("nan")))
        self.window = [float(x) for x in s["window"]]
        self.field_elev = float(s["field_elev"])
        self.landed = bool(s.get("landed", False))


# ----------------------------------------------------------------------------- a whole flight at once
def _conditions_vector(h, ias, vs, c: PhaseConfig):
    """The six conditions for every second. The same rules as _conditions_scalar."""
    with np.errstate(invalid="ignore"):
        if c.logic_rev == 1:
            taxi = (ias < c.ias_taxi_max_kt) & (h < c.h_taxi_max_ft)
        else:
            taxi = (ias < c.ias_taxi_max_kt) & (np.abs(vs) <= c.vspd_level_fpm)
            if c.logic_rev == 3:
                taxi = taxi & (h < c.h_cruise_min_ft)
        return (
            taxi,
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


def _smooth_vspd(vs_f: np.ndarray, tau: int) -> np.ndarray:
    """Revision 2: V = V + (VSpd - V) / tau, from the first non-missing value on. vs_f is forward-filled. Plain Python floats, one row at a time,
    so that the numbers are the same as in PhaseMachine.step (check G2.6 is an exact comparison)."""
    if tau == 1:
        return vs_f.copy()
    out = np.full(vs_f.shape[0], np.nan)
    v = float("nan")
    for t in range(vs_f.shape[0]):
        x = float(vs_f[t])
        if x == x:
            v = x if v != v else v + (x - v) / tau
        out[t] = v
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


def _arrays(alt, ias, vspd):
    alt = np.asarray(alt, dtype=np.float64)
    ias = np.asarray(ias, dtype=np.float64)
    vs = np.asarray(vspd, dtype=np.float64)
    if not (alt.ndim == ias.ndim == vs.ndim == 1 and alt.shape == ias.shape == vs.shape):
        raise ValueError("alt, ias, vspd must be 1-D arrays of the same length")
    return alt, ias, vs


def _segment_rev3(alt, ias, vs, c: PhaseConfig):
    """Revision 3, a whole flight: (phase of every second, reference elevation used for h in every second). A loop over the seconds, because the reference
    depends on the phase. It does not call PhaseMachine: the carried values, V and the window are computed first, the loop holds the counters (check G2.6)."""
    n = alt.shape[0]
    out = np.zeros(n, dtype=np.int8)
    ref_out = np.full(n, np.nan)
    if n == 0:
        return out, ref_out
    alt_l = _ffill1d(alt).tolist()
    ias_l = _ffill1d(ias).tolist()
    v_l = _smooth_vspd(_ffill1d(vs), c.trend_s).tolist()
    fe_l = _field_elevation(alt, c.field_window_s).tolist()
    win, ias_max, conf, gconf = c.field_window_s, c.ias_taxi_max_kt, c.confirm_s, c.ground_confirm_s
    run, run_air = [0] * N_PHASES, [0] * N_PHASES
    active, landed, ref = TAXI, False, float("nan")
    for t in range(n):
        if t < win:
            ref = fe_l[t]
        ref_out[t] = ref
        i = ias_l[t]
        cond = _conditions_scalar(alt_l[t] - ref, i, v_l[t], c)
        for p in range(N_PHASES):
            run[p] = run[p] + 1 if cond[p] else 0
        fast = i >= ias_max
        for p in FLIGHT_PHASES:
            run_air[p] = run_air[p] + 1 if (cond[p] and fast) else 0
        for p in range(N_PHASES):
            if p == active or active not in PERMIT_REV2[p]:
                continue
            need, seen = conf, run[p]
            if p == TAXI and active not in FAST_EXIT:
                need = gconf
            elif p in FLIGHT_PHASES and active == TAXI:
                seen = run_air[p]
            if seen >= need:
                landed = p == TAXI and active in LANDING_PHASES
                active = p
                break
        out[t] = active
        if t >= win and active == TAXI and landed and run[TAXI] >= gconf:
            ref = alt_l[t]
    return out, ref_out


def segment_phases_with_reference(alt, ias, vspd, config: PhaseConfig | None = None):
    """(phase of every second, reference elevation of every second). The reference is the field elevation that h = AltMSL - reference uses in that second.
    For revisions 1 and 2 it is the field of the first FIELD_WINDOW_S seconds. For revision 3 it moves after a landing."""
    c = config or load_phase_config()
    alt, ias, vs = _arrays(alt, ias, vspd)
    if c.logic_rev == 3:
        return _segment_rev3(alt, ias, vs, c)
    return segment_phases(alt, ias, vs, c), _field_elevation(alt, c.field_window_s) if alt.shape[0] else np.empty(0)


def segment_phases(alt, ias, vspd, config: PhaseConfig | None = None) -> np.ndarray:
    """Phase id (0..5) of every second of one flight. Same answer as PhaseMachine, one row at a time (check G2.6)."""
    c = config or load_phase_config()
    alt, ias, vs = _arrays(alt, ias, vspd)
    n = alt.shape[0]
    out = np.zeros(n, dtype=np.int8)
    if n == 0:
        return out
    if c.logic_rev == 3:
        return _segment_rev3(alt, ias, vs, c)[0]

    fe = _field_elevation(alt, c.field_window_s)
    h = _ffill1d(alt) - fe
    ias_f, vs_f = _ffill1d(ias), _ffill1d(vs)
    rev2 = c.logic_rev == 2
    if rev2:
        vs_f = _smooth_vspd(vs_f, c.trend_s)
    cond = _conditions_vector(h, ias_f, vs_f, c)
    confirmed = [np.flatnonzero(_run_length(b) >= c.confirm_s) for b in cond]
    permit = PERMIT_REV2 if rev2 else PERMIT
    if rev2:
        taxi_slow = np.flatnonzero(_run_length(cond[TAXI]) >= c.ground_confirm_s)  # TAXI after a phase that is not in FAST_EXIT
        with np.errstate(invalid="ignore"):
            fast = ias_f >= c.ias_taxi_max_kt  # False where IAS is missing
        air = {p: np.flatnonzero(_run_length(cond[p] & fast) >= c.confirm_s) for p in FLIGHT_PHASES}  # a phase that follows TAXI

    active, start = TAXI, 0
    while start < n:
        best_t, best_p = n, -1
        for p in range(N_PHASES):
            if p == active or active not in permit[p]:
                continue
            arr = confirmed[p]
            if rev2:
                if p == TAXI and active not in FAST_EXIT:
                    arr = taxi_slow
                elif p in FLIGHT_PHASES and active == TAXI:
                    arr = air[p]
            k = np.searchsorted(arr, start)
            if k < arr.size and arr[k] < best_t:
                best_t, best_p = int(arr[k]), p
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
