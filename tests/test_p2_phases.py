"""P2.10, G2.4 and G2.6. Tests of data/phases.py on synthetic profiles. No real data is read.

G2.4  Three synthetic profiles (local flight, pattern circuit, taxi only) give the expected phase sequences.
G2.6  The whole-flight function gives the same output as the machine one row at a time.
      This is tested on the three profiles and on 300 random profiles with missing values and random thresholds.

Also tested: the machine is causal (a change in later seconds does not change earlier phases), every phase change
is a permitted change of Table P2-A, the state can be saved and loaded, and the thresholds come from the config.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml

from data import phases as ph
from data.phases import (
    APPROACH_LANDING,
    CLIMB,
    CRUISE,
    DESCENT,
    PERMIT,
    PHASES,
    TAKEOFF,
    TAXI,
    PhaseConfig,
    PhaseMachine,
    load_phase_config,
    phase_segments,
    segment_phases,
)

FE = 850.0  # field elevation of the synthetic airfield, ft


# ---------------------------------------------------------------------------------------------- profiles
def build_profile(segments, seed=0, noise=True):
    """segments: (seconds, h0, h1, ias0, ias1, vspd). h is the height above the field. Returns alt, ias, vspd."""
    alt, ias, vs = [], [], []
    for dur, h0, h1, i0, i1, v in segments:
        alt.append(FE + np.linspace(h0, h1, dur, endpoint=False))
        ias.append(np.linspace(i0, i1, dur, endpoint=False))
        vs.append(np.full(dur, float(v)))
    alt, ias, vs = (np.concatenate(x) for x in (alt, ias, vs))
    if noise:
        rng = np.random.default_rng(seed)
        alt = alt + rng.normal(0, 1.5, alt.shape)
        ias = ias + rng.normal(0, 0.5, ias.shape)
        vs = vs + rng.normal(0, 15, vs.shape)
    return alt, ias, vs


LOCAL_FLIGHT = [
    (120, 0, 0, 12, 12, 0),  # taxi out
    (30, 0, 0, 12, 60, 0),  # take-off roll
    (257, 0, 3000, 70, 70, 700),  # climb to 3000 ft above the field
    (600, 3000, 3000, 105, 105, 0),  # cruise
    (240, 3000, 1000, 95, 95, -500),  # descent to 1000 ft above the field
    (120, 1000, 0, 75, 65, -500),  # approach to touch-down
    (30, 0, 0, 65, 30, 0),  # roll-out
    (120, 0, 0, 12, 12, 0),  # taxi in
]
LOCAL_EXPECTED = [TAXI, TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH_LANDING, TAXI]

def pattern_segments(pattern_alt):
    """The pattern circuit of G2.4. pattern_alt is the height of the level leg above the field."""
    a = pattern_alt
    return [
        (90, 0, 0, 12, 12, 0),
        (25, 0, 0, 12, 60, 0),
        (100, 0, a, 80, 80, 600),  # climb to pattern altitude
        (120, a, a, 90, 90, 0),  # level at pattern altitude
        (121, a, 0, 70, 65, -500),  # descent and landing
        (5, 0, 0, 65, 70, 0),  # touch-and-go roll
        (100, 0, a, 80, 80, 600),
        (120, a, a, 90, 90, 0),
        (121, a, 0, 70, 65, -500),
        (30, 0, 0, 65, 30, 0),  # full stop
        (90, 0, 0, 12, 12, 0),
    ]


def pattern_altitude(cfg):
    """The level leg of the pattern is 10 ft above the cruise floor (1010 ft at the round 1 values). FB2.1 can move the floor, and the
    profile moves with it, so that G2.4 tests the values that are locked. The floor must leave room for a climb above H_TAKEOFF_MAX_FT."""
    assert cfg.h_cruise_min_ft >= cfg.h_takeoff_max_ft + 200, "the pattern profile of G2.4 needs H_CRUISE_MIN_FT >= H_TAKEOFF_MAX_FT + 200"
    return cfg.h_cruise_min_ft + 10.0


PATTERN = pattern_segments(1010)  # the round 1 geometry; also used by the G2.6 tests, which do not depend on the values
PATTERN_EXPECTED = [TAXI, TAKEOFF, CLIMB, CRUISE, APPROACH_LANDING, CLIMB, CRUISE, APPROACH_LANDING, TAXI]


def taxi_only():
    t = np.arange(600)
    alt = FE + np.random.default_rng(1).normal(0, 1.5, 600)
    ias = 12 + 12 * np.sin(t / 40.0) ** 2  # between 12 and 24 kt
    vs = np.random.default_rng(2).normal(0, 15, 600)
    return alt, ias, vs


def sequence(phases):
    return [p for p, _, _ in phase_segments(phases)]


def step_all(alt, ias, vs, cfg):
    m = PhaseMachine(cfg)
    return np.array([m.step(a, i, v) for a, i, v in zip(alt, ias, vs)], dtype=np.int8)


@pytest.fixture(scope="module")
def cfg():
    return load_phase_config()


# ---------------------------------------------------------------------------------------------- config
def test_config_round1_equals_plan_constants(constants):
    doc = yaml.safe_load(ph.DEFAULT_CONFIG.read_text())
    assert doc["schema"] == "phases/1"
    if doc["round"] == 1:
        for k in ph.THRESHOLD_KEYS:
            assert doc["thresholds"][k] == constants[k], k
    else:
        assert doc["round"] == 2 and doc["source"] != "PLAN 4.4"  # FB2.1 names its decision record in `source`


def test_config_rejects_missing_unknown_and_non_numbers():
    good = yaml.safe_load(ph.DEFAULT_CONFIG.read_text())["thresholds"]
    for bad in (
        {k: v for k, v in good.items() if k != "CONFIRM_S"},
        {**good, "EXTRA": 1},
        {**good, "CONFIRM_S": "ten"},
        {**good, "CONFIRM_S": 0},
        {**good, "IAS_TAXI_MAX_KT": float("nan")},
        {**good, "CONFIRM_S": True},
    ):
        with pytest.raises(ValueError):
            PhaseConfig.from_thresholds(bad)


def test_thresholds_are_read_from_the_config(cfg):
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    base = segment_phases(alt, ias, vs, cfg)
    fast = PhaseConfig.from_thresholds({**yaml.safe_load(ph.DEFAULT_CONFIG.read_text())["thresholds"], "CONFIRM_S": 3})
    quick = segment_phases(alt, ias, vs, fast)
    first_takeoff = lambda p: int(np.flatnonzero(p == TAKEOFF)[0])  # noqa: E731
    assert first_takeoff(base) - first_takeoff(quick) == cfg.confirm_s - 3  # CONFIRM_S of the config against 3 s


def test_the_machine_reads_only_three_columns():
    assert ph.COLUMNS == ("AltMSL", "IAS", "VSpd")
    import inspect

    assert list(inspect.signature(PhaseMachine.step).parameters)[1:] == ["alt", "ias", "vspd"]
    assert list(inspect.signature(segment_phases).parameters)[:3] == ["alt", "ias", "vspd"]


# ---------------------------------------------------------------------------------------------- G2.4
def onset(cond):
    """The first second in which a condition is true."""
    idx = np.flatnonzero(cond)
    assert idx.size, "the condition is never true in this profile"
    return int(idx[0])


def test_g24_local_flight(cfg):
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    p = segment_phases(alt, ias, vs, cfg)
    assert sequence(p) == LOCAL_EXPECTED
    seg = {(phase): (s, e) for phase, s, e in phase_segments(p) if phase != TAXI}
    # A phase starts CONFIRM_S seconds after its condition becomes true. The seconds come from the profile without noise and the thresholds
    # of the config (at the round 1 values: take-off 138 + 10, climb 176 + 10, cruise 407 + 10, descent 1007 + 10, approach 1247 + 10).
    ca, ci, cv = build_profile(LOCAL_FLIGHT, noise=False)
    h = ca - FE
    c = cfg.confirm_s
    assert seg[TAKEOFF][0] == pytest.approx(onset((ci >= cfg.ias_taxi_max_kt) & (h < cfg.h_takeoff_max_ft)) + c, abs=5)
    assert seg[CLIMB][0] == pytest.approx(onset((cv > cfg.vspd_level_fpm) & (h >= cfg.h_takeoff_max_ft)) + c, abs=5)
    assert seg[CRUISE][0] == pytest.approx(onset((np.abs(cv) <= cfg.vspd_level_fpm) & (h >= cfg.h_cruise_min_ft)) + c, abs=5)
    assert seg[DESCENT][0] == pytest.approx(onset((cv < -cfg.vspd_level_fpm) & (h >= cfg.h_cruise_min_ft)) + c, abs=5)
    assert seg[APPROACH_LANDING][0] == pytest.approx(onset((h < cfg.h_cruise_min_ft) & (cv < -cfg.vspd_level_fpm)) + c, abs=6)


def test_g24_pattern_circuit(cfg):
    segments = pattern_segments(pattern_altitude(cfg))
    alt, ias, vs = build_profile(segments)
    p = segment_phases(alt, ias, vs, cfg)
    assert sequence(p) == PATTERN_EXPECTED
    # after the touch-and-go the roll is APPROACH_LANDING until CLIMB is confirmed (choice 5 of the module text)
    t_go = 90 + 25 + 100 + 120 + 121  # first second of the touch-and-go roll
    assert p[t_go + 2] == APPROACH_LANDING and p[t_go + 5 + 99] == CLIMB  # the last second of the second climb


def test_g24_taxi_only(cfg):
    p = segment_phases(*taxi_only(), cfg)
    assert sequence(p) == [TAXI]
    assert (p == TAXI).all()


def test_g24_flight_that_never_takes_off_stays_taxi_even_with_fast_taxi(cfg):
    # IAS 45 kt on the ground for CONFIRM_S - 1 seconds is shorter than CONFIRM_S: no TAKEOFF
    c = cfg.confirm_s
    assert c >= 2
    alt, ias, vs = build_profile([(100, 0, 0, 12, 12, 0), (c - 1, 0, 0, 45, 45, 0), (100, 0, 0, 12, 12, 0)])
    assert sequence(segment_phases(alt, ias, vs, cfg)) == [TAXI]
    # CONFIRM_S + 2 seconds is longer: TAKEOFF, then back to TAXI (TAKEOFF -> TAXI is permitted: aborted take-off)
    alt, ias, vs = build_profile([(100, 0, 0, 12, 12, 0), (c + 2, 0, 0, 45, 45, 0), (100, 0, 0, 12, 12, 0)])
    assert sequence(segment_phases(alt, ias, vs, cfg)) == [TAXI, TAKEOFF, TAXI]


# ---------------------------------------------------------------------------------------------- G2.6
@pytest.mark.parametrize("name,segments", [("local", LOCAL_FLIGHT), ("pattern", PATTERN)])
def test_g26_profiles_whole_flight_equals_step_by_step(cfg, name, segments):
    alt, ias, vs = build_profile(segments)
    assert np.array_equal(segment_phases(alt, ias, vs, cfg), step_all(alt, ias, vs, cfg))


def test_g26_taxi_only(cfg):
    alt, ias, vs = taxi_only()
    assert np.array_equal(segment_phases(alt, ias, vs, cfg), step_all(alt, ias, vs, cfg))


def random_profile(rng, n):
    """A random profile that visits many conditions. Missing values come in bursts and singly."""
    alt, ias, vs = np.empty(n), np.empty(n), np.empty(n)
    t = 0
    while t < n:
        d = int(rng.integers(3, 60))
        a0 = rng.uniform(-100, 5500)
        a1 = a0 + rng.uniform(-1500, 1500)
        alt[t : t + d] = np.linspace(a0, a1, d, endpoint=False)[: n - t]
        ias[t : t + d] = rng.uniform(0, 130)
        vs[t : t + d] = rng.uniform(-900, 900) if rng.random() < 0.7 else 0.0
        t += d
    for col in (alt, ias, vs):
        for _ in range(int(rng.integers(0, 4))):
            s = int(rng.integers(0, n))
            col[s : s + int(rng.integers(1, 40))] = np.nan
        if rng.random() < 0.1:
            col[: int(rng.integers(1, 80))] = np.nan  # a leading gap
        if rng.random() < 0.03:
            col[:] = np.nan  # a column that is missing for the whole flight
    return alt, ias, vs


def random_config(rng):
    d = yaml.safe_load(ph.DEFAULT_CONFIG.read_text())["thresholds"]
    d = dict(d)
    d["CONFIRM_S"] = int(rng.integers(1, 16))
    d["FIELD_WINDOW_S"] = int(rng.integers(1, 100))
    d["IAS_TAXI_MAX_KT"] = float(rng.uniform(20, 60))
    d["VSPD_LEVEL_FPM"] = float(rng.uniform(100, 500))
    d["H_TAXI_MAX_FT"] = float(rng.uniform(50, 200))
    d["H_TAKEOFF_MAX_FT"] = float(rng.uniform(200, 500))
    d["H_CRUISE_MIN_FT"] = float(rng.uniform(600, 1500))
    return PhaseConfig.from_thresholds(d)


def test_g26_random_profiles_with_random_thresholds():
    rng = np.random.default_rng(12345)
    lengths = [0, 1, 2, 5, 9, 10, 11, 59, 60, 61, 120] + [int(x) for x in rng.integers(100, 2500, size=289)]
    n_changes = 0
    for n in lengths:
        cfg = random_config(rng)
        alt, ias, vs = random_profile(rng, n) if n else (np.empty(0),) * 3
        got = segment_phases(alt, ias, vs, cfg)
        want = step_all(alt, ias, vs, cfg)
        assert np.array_equal(got, want), f"length {n}"
        n_changes += len(phase_segments(got)) - 1 if n else 0
    assert n_changes > 300  # the random profiles do move through phases (the test is not trivial)


def wild_config(rng):
    """Thresholds in any order. The conditions of different phases can then be true together."""
    d = dict(yaml.safe_load(ph.DEFAULT_CONFIG.read_text())["thresholds"])
    d["CONFIRM_S"] = int(rng.integers(1, 8))
    d["FIELD_WINDOW_S"] = int(rng.integers(1, 80))
    d["IAS_TAXI_MAX_KT"] = float(rng.uniform(5, 100))
    d["VSPD_LEVEL_FPM"] = float(rng.uniform(50, 800))
    d["H_TAXI_MAX_FT"] = float(rng.uniform(0, 2500))
    d["H_TAKEOFF_MAX_FT"] = float(rng.uniform(0, 2500))
    d["H_CRUISE_MIN_FT"] = float(rng.uniform(0, 3000))
    return PhaseConfig.from_thresholds(d)


def test_g26_whole_flight_equals_step_by_step_for_thresholds_in_any_order():
    rng = np.random.default_rng(777)
    n_changes = 0
    for _ in range(300):
        n = int(rng.integers(20, 1500))
        cfg = wild_config(rng)
        alt, ias, vs = random_profile(rng, n)
        got = segment_phases(alt, ias, vs, cfg)
        assert np.array_equal(got, step_all(alt, ias, vs, cfg)), cfg
        n_changes += len(phase_segments(got)) - 1
    assert n_changes > 500


def test_tie_between_two_permitted_phases_goes_to_the_lower_table_position():
    # Thresholds out of order on purpose: TAXI (ias < 40, h < 600) and CLIMB (vs > 300, h >= 300) are both true at h = 400.
    # The active phase is TAKEOFF, which permits both. TAXI comes first in Table P2-A order and wins.
    th = {**yaml.safe_load(ph.DEFAULT_CONFIG.read_text())["thresholds"], "CONFIRM_S": 2, "H_TAXI_MAX_FT": 600.0, "H_TAKEOFF_MAX_FT": 300.0}
    cfg = PhaseConfig.from_thresholds(th)
    alt = np.concatenate([np.full(30, FE), np.full(30, FE + 400.0)])
    ias = np.concatenate([np.full(30, 60.0), np.full(30, 20.0)])
    vs = np.concatenate([np.full(30, -500.0), np.full(30, 500.0)])
    got = segment_phases(alt, ias, vs, cfg)
    assert got[29] == TAKEOFF
    assert got[30] == TAKEOFF and got[31] == TAXI  # both conditions are confirmed at second 31
    assert np.array_equal(got, step_all(alt, ias, vs, cfg))


def test_every_change_is_a_permitted_change():
    rng = np.random.default_rng(7)
    for _ in range(100):
        cfg = random_config(rng)
        alt, ias, vs = random_profile(rng, int(rng.integers(100, 1500)))
        seq = [TAXI] + sequence(segment_phases(alt, ias, vs, cfg))  # the machine starts in TAXI before second 0
        for a, b in zip(seq, seq[1:]):
            assert a == b or a in PERMIT[b], (PHASES[a], PHASES[b])


def test_causal_later_seconds_do_not_change_earlier_phases(cfg):
    rng = np.random.default_rng(99)
    for _ in range(60):
        n = int(rng.integers(200, 1500))
        alt, ias, vs = random_profile(rng, n)
        k = int(rng.integers(0, n - 1))
        base = segment_phases(alt, ias, vs, cfg)
        alt2, ias2, vs2 = alt.copy(), ias.copy(), vs.copy()
        alt2[k + 1 :] = rng.uniform(-100, 6000, n - k - 1)
        ias2[k + 1 :] = rng.uniform(0, 130, n - k - 1)
        vs2[k + 1 :] = rng.uniform(-900, 900, n - k - 1)
        again = segment_phases(alt2, ias2, vs2, cfg)
        assert np.array_equal(base[: k + 1], again[: k + 1])
    # a prefix of a flight gets the same phases as the same seconds inside the whole flight
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    whole = segment_phases(alt, ias, vs, cfg)
    for k in (1, 10, 59, 60, 61, 500, 1000):
        assert np.array_equal(segment_phases(alt[:k], ias[:k], vs[:k], cfg), whole[:k])


# ---------------------------------------------------------------------------------------------- missing values
def test_missing_values_carry_the_last_value_forward(cfg):
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    clean = segment_phases(alt, ias, vs, cfg)
    alt2, ias2, vs2 = alt.copy(), ias.copy(), vs.copy()
    for lo, hi in ((300, 306), (700, 715), (1300, 1306)):  # short drop-outs in the middle of a phase
        alt2[lo:hi] = ias2[lo:hi] = vs2[lo:hi] = np.nan
    assert np.array_equal(segment_phases(alt2, ias2, vs2, cfg), clean) or (
        sequence(segment_phases(alt2, ias2, vs2, cfg)) == LOCAL_EXPECTED
    )


def test_all_missing_and_leading_missing(cfg):
    n = 200
    nan = np.full(n, np.nan)
    assert (segment_phases(nan, nan, nan, cfg) == TAXI).all()
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    alt, ias, vs = alt.copy(), ias.copy(), vs.copy()
    alt[:30] = np.nan  # the first valid AltMSL is at second 30
    got = segment_phases(alt, ias, vs, cfg)
    assert np.array_equal(got, step_all(alt, ias, vs, cfg))
    assert sequence(got) == LOCAL_EXPECTED


def test_field_elevation_uses_the_first_window_only(cfg):
    # A flight that starts at 850 ft and cruises at 3850 ft: h must be about 3000 ft in cruise, so CRUISE is reached.
    # If the field elevation moved with later values, h would be about 0 and CRUISE would never be confirmed.
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    assert CRUISE in set(segment_phases(alt, ias, vs, cfg).tolist())
    m = PhaseMachine(cfg)
    for a, i, v in zip(alt[:100], ias[:100], vs[:100]):
        m.step(a, i, v)
    assert m.field_elev == pytest.approx(FE, abs=2.0)
    fixed = m.field_elev
    for a, i, v in zip(alt[100:400], ias[100:400], vs[100:400]):
        m.step(a, i, v)
    assert m.field_elev == fixed and len(m.window) == cfg.field_window_s


# ---------------------------------------------------------------------------------------------- state save and load
def test_state_roundtrip_continues_like_an_uninterrupted_machine(cfg):
    alt, ias, vs = build_profile(PATTERN)
    want = step_all(alt, ias, vs, cfg)
    for k in (0, 1, 59, 60, 61, 500, 700):
        m = PhaseMachine(cfg)
        head = [m.step(a, i, v) for a, i, v in zip(alt[:k], ias[:k], vs[:k])]
        state = copy.deepcopy(m.state_dict())
        m2 = PhaseMachine(cfg)
        m2.load_state_dict(state)
        tail = [m2.step(a, i, v) for a, i, v in zip(alt[k:], ias[k:], vs[k:])]
        assert np.array_equal(np.array(head + tail, dtype=np.int8), want), k


def test_reset_returns_to_the_start_state(cfg):
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    m = PhaseMachine(cfg)
    first = [m.step(a, i, v) for a, i, v in zip(alt[:600], ias[:600], vs[:600])]
    m.reset()
    second = [m.step(a, i, v) for a, i, v in zip(alt[:600], ias[:600], vs[:600])]
    assert first == second


# ---------------------------------------------------------------------------------------------- tie and helper rules
def test_tie_goes_to_the_phase_that_comes_first_in_table_order():
    # TAXI and APPROACH_LANDING are both true: IAS 20 kt, 30 ft above the field, VSpd -400. The active phase is APPROACH_LANDING
    # after a normal approach. Build the case from the start of a flight instead: active TAXI. Then TAKEOFF and
    # APPROACH_LANDING cannot be chosen from TAXI except TAKEOFF. Only TAKEOFF is permitted: it wins.
    cfg = PhaseConfig.from_thresholds({**yaml.safe_load(ph.DEFAULT_CONFIG.read_text())["thresholds"], "CONFIRM_S": 3})
    alt = np.full(60, FE)
    ias = np.concatenate([np.full(20, 10.0), np.full(40, 60.0)])
    vs = np.concatenate([np.zeros(20), np.full(40, -400.0)])  # TAKEOFF and APPROACH_LANDING true together from second 20
    p = segment_phases(alt, ias, vs, cfg)
    assert p[19] == TAXI and p[22] == TAKEOFF and (p[22:] == TAKEOFF).all()  # APPROACH_LANDING is not permitted from TAXI


def test_helpers_match_naive_versions():
    rng = np.random.default_rng(3)
    for _ in range(50):
        a = rng.normal(size=int(rng.integers(0, 80)))
        a[rng.random(a.shape) < 0.3] = np.nan
        naive, last = a.copy(), np.nan
        for i, v in enumerate(a):
            if v == v:
                last = v
            naive[i] = last
        got = ph._ffill1d(a)
        assert np.array_equal(got, naive, equal_nan=True)
        b = rng.random(a.shape) < 0.6
        run, c = np.zeros(a.shape, dtype=int), 0
        for i, v in enumerate(b):
            c = c + 1 if v else 0
            run[i] = c
        assert np.array_equal(ph._run_length(b), run)


def test_phase_segments_helper():
    assert phase_segments([]) == []
    assert phase_segments([0, 0, 1, 1, 1, 0]) == [(0, 0, 2), (1, 2, 5), (0, 5, 6)]


def test_input_checks_and_output_type(cfg):
    with pytest.raises(ValueError):
        segment_phases(np.zeros(5), np.zeros(4), np.zeros(5), cfg)
    out = segment_phases(np.zeros(5, dtype=np.float32), np.zeros(5, dtype=np.float32), np.zeros(5, dtype=np.float32), cfg)
    assert out.dtype == np.int8 and out.shape == (5,)
    assert segment_phases([], [], [], cfg).shape == (0,)


# ---------------------------------------------------------------------------------------------- Table P2-A, literally
def test_permit_table_is_table_p2a():
    # PLAN Table P2-A, third column. "start" is TAXI itself.
    table = {
        "TAXI": {"TAKEOFF", "APPROACH_LANDING"},
        "TAKEOFF": {"TAXI"},
        "CLIMB": {"TAKEOFF", "CLIMB", "CRUISE", "DESCENT", "APPROACH_LANDING"},
        "CRUISE": {"CLIMB", "DESCENT"},
        "DESCENT": {"CLIMB", "CRUISE"},
        "APPROACH_LANDING": {"CLIMB", "CRUISE", "DESCENT"},
    }
    assert PHASES == ("TAXI", "TAKEOFF", "CLIMB", "CRUISE", "DESCENT", "APPROACH_LANDING")
    assert {PHASES[p]: {PHASES[q] for q in qs} for p, qs in PERMIT.items()} == table


def test_conditions_at_the_exact_thresholds(tmp_path):
    """Table P2-A uses < and >= in fixed places. Test each one at the value of the threshold itself.
    These hand-written cases use the PLAN 4.4 values (pinned), because they rely on H_TAXI < H_TAKEOFF < H_CRUISE_MIN.
    The next test checks the same edges at the values in configs/phases.yaml, whatever they are."""
    try:
        from tests.p2_round1 import round1_config
    except ImportError:  # pragma: no cover
        from p2_round1 import round1_config

    cfg = load_phase_config(round1_config(tmp_path))
    nan = float("nan")
    conds = ph._conditions_scalar
    A, B = cfg.ias_taxi_max_kt, cfg.h_taxi_max_ft
    # (h, ias, vs) -> (TAXI, TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH_LANDING)
    cases = [
        ((B - 0.01, A - 0.01, 0), (1, 0, 0, 0, 0, 0)),  # TAXI: IAS < 40 and h < 100
        ((B, A - 0.01, 0), (0, 0, 0, 0, 0, 0)),  # h = 100 is not below 100
        ((B - 0.01, A, 0), (0, 1, 0, 0, 0, 0)),  # IAS = 40 is TAKEOFF
        ((cfg.h_takeoff_max_ft - 0.01, A, 0), (0, 1, 0, 0, 0, 0)),
        ((cfg.h_takeoff_max_ft, A, cfg.vspd_level_fpm + 0.01), (0, 0, 1, 0, 0, 0)),  # h = 300 is CLIMB, not TAKEOFF
        ((cfg.h_takeoff_max_ft, A, cfg.vspd_level_fpm), (0, 0, 0, 0, 0, 0)),  # VSpd = 300 is not above 300; h < 1000
        ((cfg.h_cruise_min_ft, A, cfg.vspd_level_fpm), (0, 0, 0, 1, 0, 0)),  # |VSpd| = 300 and h = 1000 is CRUISE
        ((cfg.h_cruise_min_ft, A, -cfg.vspd_level_fpm), (0, 0, 0, 1, 0, 0)),
        ((cfg.h_cruise_min_ft, A, -cfg.vspd_level_fpm - 0.01), (0, 0, 0, 0, 1, 0)),  # h = 1000 and VSpd < -300 is DESCENT
        ((cfg.h_cruise_min_ft - 0.01, A, -cfg.vspd_level_fpm - 0.01), (0, 0, 0, 0, 0, 1)),  # just below 1000 is APPROACH_LANDING
        ((cfg.h_cruise_min_ft - 0.01, A, -cfg.vspd_level_fpm), (0, 0, 0, 0, 0, 0)),  # VSpd = -300 is not below -300
        ((nan, A, 0), (0, 0, 0, 0, 0, 0)),  # a missing value makes the condition false
        ((B - 0.01, nan, 0), (0, 0, 0, 0, 0, 0)),
        ((cfg.h_cruise_min_ft, A, nan), (0, 0, 0, 0, 0, 0)),
    ]
    for (h, i, v), want in cases:
        got = tuple(int(x) for x in conds(h, i, v, cfg))
        assert got == want, ((h, i, v), got, want)
        vec = ph._conditions_vector(np.array([h]), np.array([i]), np.array([v]), cfg)
        assert tuple(int(x[0]) for x in vec) == want, ((h, i, v), "vector")


def _table_p2a(h, i, v, cfg):
    """Table P2-A written out literally, as plain comparisons. An independent restatement, used as an oracle."""
    a, b, t, c, lv = cfg.ias_taxi_max_kt, cfg.h_taxi_max_ft, cfg.h_takeoff_max_ft, cfg.h_cruise_min_ft, cfg.vspd_level_fpm
    nan_h, nan_i, nan_v = (not np.isfinite(x) for x in (h, i, v))
    taxi = (not nan_h) and (not nan_i) and i < a and h < b
    takeoff = (not nan_h) and (not nan_i) and i >= a and h < t
    climb = (not nan_h) and (not nan_v) and v > lv and h >= t
    cruise = (not nan_h) and (not nan_v) and abs(v) <= lv and h >= c
    descent = (not nan_h) and (not nan_v) and v < -lv and h >= c
    appr = (not nan_h) and (not nan_v) and h < c and v < -lv
    return tuple(int(x) for x in (taxi, takeoff, climb, cruise, descent, appr))


def test_conditions_at_every_threshold_edge_for_the_values_in_the_config(cfg):
    """Every threshold, just below, at, and just above, crossed with the edges of the other two signals."""
    nan = float("nan")
    hs = {nan, -50.0, 5000.0}
    for t in (cfg.h_taxi_max_ft, cfg.h_takeoff_max_ft, cfg.h_cruise_min_ft):
        hs |= {t - 0.01, t, t + 0.01}
    iass = {nan, 0.0, 200.0, cfg.ias_taxi_max_kt - 0.01, cfg.ias_taxi_max_kt, cfg.ias_taxi_max_kt + 0.01}
    lv = cfg.vspd_level_fpm
    vss = {nan, 0.0, 2500.0, -2500.0, lv - 0.01, lv, lv + 0.01, -lv + 0.01, -lv, -lv - 0.01}
    n = 0
    for h in sorted(hs, key=lambda x: (np.isnan(x), x)):
        for i in sorted(iass, key=lambda x: (np.isnan(x), x)):
            for v in sorted(vss, key=lambda x: (np.isnan(x), x)):
                want = _table_p2a(h, i, v, cfg)
                got = tuple(int(x) for x in ph._conditions_scalar(h, i, v, cfg))
                assert got == want, ((h, i, v), got, want)
                vec = ph._conditions_vector(np.array([h]), np.array([i]), np.array([v]), cfg)
                assert tuple(int(x[0]) for x in vec) == want, ((h, i, v), "vector")
                n += 1
    assert n == len(hs) * len(iass) * len(vss) and n >= 500
