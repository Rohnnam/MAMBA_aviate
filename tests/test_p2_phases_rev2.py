"""P2.14 (DEC-21 and later). Tests of logic revision 2 of data/phases.py on synthetic profiles. No real data is read.

Revision 2 changes three things (see the header of data/phases.py): the ground rule (IAS and vertical speed, no height; TAXI may follow any phase),
the exit from TAXI (a flight phase may follow TAXI when IAS is at least IAS_TAXI_MAX_KT) and the vertical speed V (an exponential average of VSpd).
Without the key LOGIC_REV the machine is revision 1. Its tests are in tests/test_p2_phases.py and do not change.

Tested here: the config rules; the permit table; the conditions at every edge; the same bands as revision 1 on the three G2.4 profiles (when TREND_S is 1);
a stop after a flight that shows no approach; a landing at a higher field; an IAS dropout in the air (no trap); a second take-off from a higher field;
a gentle glide; the delay after a level-off; check G2.6 (whole flight = one row at a time, exactly) on random profiles; causality; the saved state.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from data import phases as ph
from data.phases import (
    APPROACH_LANDING,
    CLIMB,
    CRUISE,
    DESCENT,
    PERMIT_REV2,
    PHASES,
    TAKEOFF,
    TAXI,
    PhaseConfig,
    PhaseMachine,
    phase_segments,
    segment_phases,
)

try:
    from test_p2_phases import FE, LOCAL_FLIGHT, PATTERN, build_profile, random_profile, step_all, taxi_only
except ImportError:  # pragma: no cover
    from tests.test_p2_phases import FE, LOCAL_FLIGHT, PATTERN, build_profile, random_profile, step_all, taxi_only

BASE = dict(
    FIELD_WINDOW_S=60, IAS_TAXI_MAX_KT=40, H_TAXI_MAX_FT=100, H_TAKEOFF_MAX_FT=300, H_CRUISE_MIN_FT=700, VSPD_LEVEL_FPM=300, CONFIRM_S=15,
)


def rev1(**kw):
    return PhaseConfig.from_thresholds({**BASE, **kw})


def rev2(**kw):
    d = {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 30, "TREND_S": 30, "VSPD_LEVEL_FPM": 150}
    d.update(kw)
    return PhaseConfig.from_thresholds(d)


def bands(p):
    return [(PHASES[a], s, e) for a, s, e in phase_segments(p)]


def names(p):
    return [PHASES[a] for a, _, _ in phase_segments(p)]


def first(p, phase, after=0):
    k = np.flatnonzero(p[after:] == phase)
    return int(k[0]) + after if k.size else None


# ------------------------------------------------------------------------------------------ config
def test_default_is_revision_1_and_the_keys_are_checked():
    c = rev1()
    assert (c.logic_rev, c.ground_confirm_s, c.trend_s) == (1, 0, 1)
    assert PhaseConfig.from_thresholds({**BASE, "LOGIC_REV": 1}) == c  # the key with the value 1 is the same as no key
    c2 = rev2()
    assert (c2.logic_rev, c2.ground_confirm_s, c2.trend_s, c2.vspd_level_fpm) == (2, 30, 30, 150.0)
    bad = [
        {**BASE, "LOGIC_REV": 1, "GROUND_CONFIRM_S": 30},  # revision 1 allows no revision 2 key
        {**BASE, "LOGIC_REV": 1, "TREND_S": 30},
        {**BASE, "GROUND_CONFIRM_S": 30, "TREND_S": 30},  # no LOGIC_REV key means revision 1
        {**BASE, "LOGIC_REV": 4, "GROUND_CONFIRM_S": 30, "TREND_S": 30},  # revision 3 exists since DEC-23
        {**BASE, "LOGIC_REV": 2, "TREND_S": 30},  # revision 2 needs both
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 30},
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 14, "TREND_S": 30},  # below CONFIRM_S
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 30, "TREND_S": 0},
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 30, "TREND_S": 2.5},
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 30.5, "TREND_S": 30},
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": "30", "TREND_S": 30},
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 30, "TREND_S": True},
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": float("nan"), "TREND_S": 30},
        {**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 30, "TREND_S": 30, "EXTRA": 1},
    ]
    for d in bad:
        with pytest.raises(ValueError):
            PhaseConfig.from_thresholds(d)
    PhaseConfig.from_thresholds({**BASE, "LOGIC_REV": 2, "GROUND_CONFIRM_S": 15, "TREND_S": 1})  # the smallest values are allowed


def test_permit_table_of_revision_2():
    table = {
        "TAXI": {"TAKEOFF", "CLIMB", "CRUISE", "DESCENT", "APPROACH_LANDING"},
        "TAKEOFF": {"TAXI"},
        "CLIMB": {"TAXI", "TAKEOFF", "CLIMB", "CRUISE", "DESCENT", "APPROACH_LANDING"},
        "CRUISE": {"TAXI", "CLIMB", "DESCENT"},
        "DESCENT": {"TAXI", "CLIMB", "CRUISE"},
        "APPROACH_LANDING": {"TAXI", "CLIMB", "CRUISE", "DESCENT"},
    }
    assert {PHASES[p]: {PHASES[q] for q in qs} for p, qs in PERMIT_REV2.items()} == table
    # revision 1 is not touched
    assert {PHASES[p]: {PHASES[q] for q in qs} for p, qs in ph.PERMIT.items()}["TAXI"] == {"TAKEOFF", "APPROACH_LANDING"}


def _table_rev2(h, i, v, cfg):
    """The conditions of revision 2 written out as plain comparisons (an oracle)."""
    a, t, c, lv = cfg.ias_taxi_max_kt, cfg.h_takeoff_max_ft, cfg.h_cruise_min_ft, cfg.vspd_level_fpm
    nh, ni, nv = (not np.isfinite(x) for x in (h, i, v))
    taxi = (not ni) and (not nv) and i < a and abs(v) <= lv
    takeoff = (not nh) and (not ni) and i >= a and h < t
    climb = (not nh) and (not nv) and v > lv and h >= t
    cruise = (not nh) and (not nv) and abs(v) <= lv and h >= c
    descent = (not nh) and (not nv) and v < -lv and h >= c
    appr = (not nh) and (not nv) and h < c and v < -lv
    return tuple(int(x) for x in (taxi, takeoff, climb, cruise, descent, appr))


def test_conditions_of_revision_2_at_every_edge():
    cfg = rev2(VSPD_LEVEL_FPM=150)
    nan = float("nan")
    hs = {nan, -2000.0, 5000.0}
    for t in (cfg.h_takeoff_max_ft, cfg.h_cruise_min_ft):
        hs |= {t - 0.01, t, t + 0.01}
    hs |= {cfg.h_taxi_max_ft - 0.01, cfg.h_taxi_max_ft, cfg.h_taxi_max_ft + 0.01}  # H_TAXI_MAX_FT does not matter any more
    iass = {nan, 0.0, 200.0, cfg.ias_taxi_max_kt - 0.01, cfg.ias_taxi_max_kt, cfg.ias_taxi_max_kt + 0.01}
    lv = cfg.vspd_level_fpm
    vss = {nan, 0.0, 2500.0, -2500.0, lv - 0.01, lv, lv + 0.01, -lv + 0.01, -lv, -lv - 0.01}
    n = 0
    for h in sorted(hs, key=lambda x: (np.isnan(x), x)):
        for i in sorted(iass, key=lambda x: (np.isnan(x), x)):
            for v in sorted(vss, key=lambda x: (np.isnan(x), x)):
                want = _table_rev2(h, i, v, cfg)
                assert tuple(int(x) for x in ph._conditions_scalar(h, i, v, cfg)) == want, (h, i, v)
                vec = ph._conditions_vector(np.array([h]), np.array([i]), np.array([v]), cfg)
                assert tuple(int(x[0]) for x in vec) == want, (h, i, v, "vector")
                n += 1
    assert n >= 500
    # the ground rule does not look at the height at all: 5000 ft above the field and 20 kt, level, is TAXI
    assert ph._conditions_scalar(5000.0, 20.0, 0.0, cfg)[TAXI]
    assert not ph._conditions_scalar(0.0, 20.0, -cfg.vspd_level_fpm - 1, cfg)[TAXI]  # slow but sinking: not on the ground
    # and revision 1 still does: same inputs, revision 1
    assert not ph._conditions_scalar(5000.0, 20.0, 0.0, rev1())[TAXI]


# ------------------------------------------------------------------------------------------ the same bands as revision 1
@pytest.mark.parametrize("name,segments", [("local", LOCAL_FLIGHT), ("pattern", PATTERN)])
def test_with_trend_1_and_the_level_of_revision_1_the_g24_profiles_keep_their_bands(name, segments):
    alt, ias, vs = build_profile(segments)
    old = segment_phases(alt, ias, vs, rev1())
    new = segment_phases(alt, ias, vs, rev2(TREND_S=1, VSPD_LEVEL_FPM=300))
    assert bands(new) == bands(old), name


def test_taxi_only_stays_taxi():
    alt, ias, vs = taxi_only()
    for c in (rev2(), rev2(TREND_S=1, VSPD_LEVEL_FPM=300)):
        assert (segment_phases(alt, ias, vs, c) == TAXI).all()


# ------------------------------------------------------------------------------------------ the ground rule
def gentle_landing(stop_h=0.0):
    """Take-off, climb to 3000 ft above the field, cruise, a long gentle descent of -200 ft/min (never below -300) to stop_h above the field,
    a roll-out and 10 minutes at rest. Noise free, so the seconds are exact."""
    descent_s = int(round((3000 - stop_h) / 200.0 * 60))
    segs = [
        (120, 0, 0, 12, 12, 0),
        (30, 0, 0, 12, 60, 0),
        (257, 0, 3000, 70, 70, 700),
        (300, 3000, 3000, 105, 105, 0),
        (descent_s, 3000, stop_h, 90, 90, -200),
        (30, stop_h, stop_h, 65, 30, 0),  # roll-out: IAS 65 -> 30 kt over 30 s; it is below 40 kt from the 23rd second (k = 22)
        (600, stop_h, stop_h, 0, 0, 0),
    ]
    return build_profile(segs, noise=False), 120 + 30 + 257 + 300 + descent_s


def test_a_flight_with_no_approach_label_ends_in_taxi_after_ground_confirm_s():
    (alt, ias, vs), t_roll = gentle_landing()
    # revision 1: the descent never goes below -300 ft/min, so no APPROACH_LANDING and no TAXI. The aircraft stands still labelled CRUISE.
    p1 = segment_phases(alt, ias, vs, rev1())
    assert PHASES[int(p1[-1])] == "CRUISE" and TAXI not in p1[400:]
    # revision 2, level 300 and no average: the glide is still CRUISE, but the stop is TAXI
    c = rev2(TREND_S=1, VSPD_LEVEL_FPM=300, GROUND_CONFIRM_S=30)
    p2 = segment_phases(alt, ias, vs, c)
    assert names(p2) == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE", "TAXI"]
    ias_below_40 = t_roll + 22  # IAS = 65 - 35 k / 30 is below 40 from k = 22
    assert ias[ias_below_40 - 1] >= 40 > ias[ias_below_40]
    assert first(p2, TAXI, 400) == ias_below_40 + c.ground_confirm_s - 1  # the 30th second of the condition
    # the same, one row at a time
    assert np.array_equal(p2, step_all(alt, ias, vs, c))


def test_taxi_after_an_approach_needs_only_confirm_s():
    alt, ias, vs = build_profile(LOCAL_FLIGHT, noise=False)
    c = rev2(TREND_S=1, VSPD_LEVEL_FPM=300, GROUND_CONFIRM_S=60)
    p = segment_phases(alt, ias, vs, c)
    assert PHASES[int(p[-1])] == "TAXI" and names(p)[-2] == "APPROACH_LANDING"
    k_taxi = first(p, TAXI, 400)
    ias_below_40 = int(np.flatnonzero(ias[400:] < 40)[0]) + 400
    assert k_taxi == ias_below_40 + c.confirm_s - 1  # CONFIRM_S (15), not GROUND_CONFIRM_S (60)


def test_a_landing_at_a_field_900_ft_above_the_departure_field_ends_in_taxi():
    (alt, ias, vs), _ = gentle_landing(stop_h=900.0)
    p1 = segment_phases(alt, ias, vs, rev1())
    assert PHASES[int(p1[-1])] != "TAXI"  # revision 1 measures height from the departure field: 900 ft is not below 100 ft
    p2 = segment_phases(alt, ias, vs, rev2())
    assert PHASES[int(p2[-1])] == "TAXI" and (p2[-300:] == TAXI).all()
    assert np.array_equal(p2, step_all(alt, ias, vs, rev2()))


def test_a_landing_at_a_lower_field_ends_in_taxi_too():
    (alt, ias, vs), _ = gentle_landing(stop_h=-2300.0)
    p2 = segment_phases(alt, ias, vs, rev2())
    assert PHASES[int(p2[-1])] == "TAXI"


def test_a_slow_aircraft_that_is_still_sinking_is_not_on_the_ground():
    # IAS 25 kt, descending at -500 ft/min for 120 s: a stall or a sensor fault, not a parked aircraft. No TAXI.
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0), (120, 3000, 2000, 25, 25, -500), (300, 2000, 2000, 105, 105, 0)]
    alt, ias, vs = build_profile(segs, noise=False)
    p = segment_phases(alt, ias, vs, rev2(TREND_S=1, VSPD_LEVEL_FPM=300))
    assert TAXI not in p[500:]


def test_an_ias_dropout_in_level_cruise_gives_a_short_taxi_band_that_does_not_trap():
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (600, 3000, 3000, 105, 105, 0)]
    alt, ias, vs = build_profile(segs, noise=False)
    d0, d1 = 700, 790  # IAS reads 0 for 90 s in level cruise
    ias = ias.copy()
    ias[d0:d1] = 0.0
    c = rev2(TREND_S=1, VSPD_LEVEL_FPM=300, GROUND_CONFIRM_S=30)
    p = segment_phases(alt, ias, vs, c)
    assert names(p) == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE", "TAXI", "CRUISE"]
    assert first(p, TAXI, 400) == d0 + 30 - 1  # after 30 s of the condition
    back = first(p, CRUISE, first(p, TAXI, 400))
    assert back == d1 + c.confirm_s - 1  # IAS is back at d1; CRUISE and IAS >= 40 for CONFIRM_S seconds
    assert (p[back:] == CRUISE).all()
    assert np.array_equal(p, step_all(alt, ias, vs, c))
    # a dropout shorter than GROUND_CONFIRM_S changes nothing
    ias2 = ias.copy()
    ias2[d0:d1] = 105.0
    ias2[d0 : d0 + 29] = 0.0
    assert names(segment_phases(alt, ias2, vs, c)) == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE"]


def test_a_second_takeoff_from_a_field_900_ft_above_the_first_climbs_out_of_taxi():
    segs = [
        (120, 0, 0, 12, 12, 0),
        (30, 0, 0, 12, 60, 0),
        (257, 0, 3000, 70, 70, 700),
        (300, 3000, 3000, 105, 105, 0),
        (330, 3000, 900, 90, 90, -382),  # 2100 ft in 330 s
        (30, 900, 900, 65, 30, 0),
        (300, 900, 900, 0, 0, 0),  # stopped at the second field
        (30, 900, 900, 12, 60, 0),  # take-off roll
        (200, 900, 2500, 75, 75, 480),  # climb
    ]
    alt, ias, vs = build_profile(segs, noise=False)
    p = segment_phases(alt, ias, vs, rev2())
    seq = names(p)
    # Height is still measured from the first field, so at the second field h = 900 ft: no TAKEOFF is possible. The aircraft leaves TAXI as soon as a flight
    # phase holds with IAS >= 40 kt for CONFIRM_S seconds. That is CRUISE (level, h >= 700) for the 23 s of the roll and the first seconds of the climb, then CLIMB.
    # It is a known limit (open idea: measure height from the field of the last stop). The point of the test: the aircraft is not trapped in TAXI.
    assert seq[-3:] == ["TAXI", "CRUISE", "CLIMB"], seq
    last_cruise = [b for b in bands(p) if b[0] == "CRUISE"][-1]
    assert last_cruise[2] - last_cruise[1] < 30
    assert np.array_equal(p, step_all(alt, ias, vs, rev2()))


# ------------------------------------------------------------------------------------------ the average V
def glide_profile(fpm, secs=600, h0=3000.0):
    segs = [
        (120, 0, 0, 12, 12, 0),
        (30, 0, 0, 12, 60, 0),
        (257, 0, h0, 70, 70, 700),
        (300, h0, h0, 105, 105, 0),
        (secs, h0, h0 + fpm * secs / 60.0, 95, 95, fpm),
    ]
    return build_profile(segs, noise=False), 120 + 30 + 257 + 300


def test_a_gentle_glide_is_a_descent_with_the_average_and_cruise_without_it():
    (alt, ias, vs), t0 = glide_profile(-200)
    p_old = segment_phases(alt, ias, vs, rev1())
    assert "DESCENT" not in names(p_old)  # -200 ft/min never passes -300
    c = rev2(TREND_S=30, VSPD_LEVEL_FPM=150)
    p = segment_phases(alt, ias, vs, c)
    # V = -200 (1 - (29/30)^k) is below -150 from k = 41 after the start of the glide (k counts rows from the first row of the glide)
    k = 0
    v = 0.0
    while True:
        v = v + (-200.0 - v) / 30  # the value of V after the k-th row (the first row of the glide has k = 0)
        if v < -150:
            break
        k += 1
    assert k == 40
    assert first(p, DESCENT) == t0 + k + c.confirm_s - 1
    assert np.array_equal(p, step_all(alt, ias, vs, c))


def test_noise_in_cruise_does_not_flicker_with_the_average_but_would_without_it():
    rng = np.random.default_rng(5)
    n = 3600
    alt = np.concatenate([FE + np.linspace(0, 3000, 400), np.full(n, FE + 3000.0)]) + rng.normal(0, 3, 400 + n)
    ias = np.concatenate([np.linspace(12, 70, 400), np.full(n, 105.0)])
    vs = np.concatenate([np.full(400, 450.0), rng.normal(0, 100, n)])  # turbulence: sd 100 ft/min, mean 0
    smooth = segment_phases(alt, ias, vs, rev2(TREND_S=30, VSPD_LEVEL_FPM=150))
    assert [b for b in names(smooth)][-1] == "CRUISE" and len(bands(smooth)[-1:]) == 1
    cruise_start = first(smooth, CRUISE)
    assert (smooth[cruise_start:] == CRUISE).all()
    # without the average, the same level (150) is crossed by single seconds; 15 in a row are rare but not impossible, so only the smooth run is asserted exactly.
    # What is asserted for the raw signal: it does cross +-150 often (so a level of 150 needs the average).
    assert (np.abs(vs[400:]) > 150).mean() > 0.10


def test_the_delay_after_a_level_off():
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0), (300, 3000, 1500, 95, 95, -300 * 1.0),
            (600, 1500, 1500, 105, 105, 0)]
    # a descent of -300 ft/min is a descent for level 150 (it is not for level 300), then level
    alt, ias, vs = build_profile(segs, noise=False)
    c = rev2(TREND_S=30, VSPD_LEVEL_FPM=150)
    p = segment_phases(alt, ias, vs, c)
    t_level = 120 + 30 + 257 + 300 + 300
    assert names(p)[-2:] == ["DESCENT", "CRUISE"]
    # V decays from -300 (at the end of 300 s, V is within 1e-4 of -300): |V| <= 150 when (29/30)^k <= 0.5, k = 21; plus CONFIRM_S - 1
    v, k = -300.0, 0
    while True:
        v = v + (0.0 - v) / 30
        if abs(v) <= 150:
            break
        k += 1
    assert first(p, CRUISE, t_level - 5) - t_level == k + c.confirm_s - 1 + 0  # a fixed delay of about 35 s
    assert np.array_equal(p, step_all(alt, ias, vs, c))


# ------------------------------------------------------------------------------------------ G2.6 and the rest
def random_config2(rng):
    d = {**BASE}
    d["CONFIRM_S"] = int(rng.integers(1, 16))
    d["FIELD_WINDOW_S"] = int(rng.integers(1, 100))
    d["IAS_TAXI_MAX_KT"] = float(rng.uniform(20, 60))
    d["VSPD_LEVEL_FPM"] = float(rng.uniform(80, 500))
    d["H_TAXI_MAX_FT"] = float(rng.uniform(50, 200))
    d["H_TAKEOFF_MAX_FT"] = float(rng.uniform(200, 500))
    d["H_CRUISE_MIN_FT"] = float(rng.uniform(600, 1500))
    d["LOGIC_REV"] = 2
    d["GROUND_CONFIRM_S"] = d["CONFIRM_S"] + int(rng.integers(0, 80))
    d["TREND_S"] = int(rng.choice([1, 1, 2, 5, 15, 30, 60, 90]))
    return PhaseConfig.from_thresholds(d)


def test_g26_whole_flight_equals_one_row_at_a_time_for_revision_2():
    rng = np.random.default_rng(2024)
    lengths = [0, 1, 2, 5, 9, 10, 11, 59, 60, 61, 120] + [int(x) for x in rng.integers(100, 2500, size=289)]
    n_changes = 0
    n_taxi_after_flight = 0
    for n in lengths:
        cfg = random_config2(rng)
        alt, ias, vs = random_profile(rng, n) if n else (np.empty(0),) * 3
        got = segment_phases(alt, ias, vs, cfg)
        want = step_all(alt, ias, vs, cfg)
        assert np.array_equal(got, want), f"length {n}"
        runs = phase_segments(got) if n else []
        n_changes += max(len(runs) - 1, 0)
        n_taxi_after_flight += sum(1 for a, b in zip(runs, runs[1:]) if b[0] == TAXI and a[0] not in (TAKEOFF, APPROACH_LANDING))
    assert n_changes > 300
    assert n_taxi_after_flight > 20  # the random profiles do use the new edges (the test is not trivial)


def test_g26_for_the_three_profiles_with_revision_2():
    for segs in (LOCAL_FLIGHT, PATTERN):
        alt, ias, vs = build_profile(segs)
        for c in (rev2(), rev2(TREND_S=1), rev2(TREND_S=60, GROUND_CONFIRM_S=90)):
            assert np.array_equal(segment_phases(alt, ias, vs, c), step_all(alt, ias, vs, c))
    alt, ias, vs = taxi_only()
    assert np.array_equal(segment_phases(alt, ias, vs, rev2()), step_all(alt, ias, vs, rev2()))


def test_every_change_is_a_permitted_change_of_revision_2():
    rng = np.random.default_rng(99)
    for _ in range(120):
        cfg = random_config2(rng)
        alt, ias, vs = random_profile(rng, int(rng.integers(50, 1500)))
        for a, b in zip(*(lambda r: (r[:-1], r[1:]))([x[0] for x in phase_segments(segment_phases(alt, ias, vs, cfg))])):
            assert a in PERMIT_REV2[b], (PHASES[a], PHASES[b])


def test_revision_2_is_causal():
    rng = np.random.default_rng(7)
    for _ in range(40):
        cfg = random_config2(rng)
        n = int(rng.integers(80, 1200))
        alt, ias, vs = random_profile(rng, n)
        full = segment_phases(alt, ias, vs, cfg)
        k = int(rng.integers(1, n))
        assert np.array_equal(segment_phases(alt[:k], ias[:k], vs[:k], cfg), full[:k])
        # changing later seconds does not change earlier phases
        alt2, ias2, vs2 = alt.copy(), ias.copy(), vs.copy()
        alt2[k:], ias2[k:], vs2[k:] = rng.uniform(0, 5000), rng.uniform(0, 120), rng.uniform(-900, 900)
        assert np.array_equal(segment_phases(alt2, ias2, vs2, cfg)[:k], full[:k])


def test_state_roundtrip_and_a_state_of_revision_1_still_loads():
    cfg = rev2()
    alt, ias, vs = build_profile(PATTERN)
    want = step_all(alt, ias, vs, cfg)
    for k in (0, 1, 59, 60, 61, 500, 700):
        m = PhaseMachine(cfg)
        head = [m.step(a, i, v) for a, i, v in zip(alt[:k], ias[:k], vs[:k])]
        state = copy.deepcopy(m.state_dict())
        m2 = PhaseMachine(cfg)
        m2.load_state_dict(json.loads(json.dumps(state, allow_nan=True)))  # as plain JSON values (NaN stays NaN)
        tail = [m2.step(a, i, v) for a, i, v in zip(alt[k:], ias[k:], vs[k:])]
        assert np.array_equal(np.array(head + tail, dtype=np.int8), want), k
    # a saved state of revision 1 (no run_air, no v) loads, and a revision 1 machine continues as before
    c1 = rev1()
    m = PhaseMachine(c1)
    for a, i, v in zip(alt[:300], ias[:300], vs[:300]):
        m.step(a, i, v)
    old_state = {k: v for k, v in m.state_dict().items() if k not in ("run_air", "v")}
    m2 = PhaseMachine(c1)
    m2.load_state_dict(old_state)
    assert [m2.step(a, i, v) for a, i, v in zip(alt[300:], ias[300:], vs[300:])] == list(step_all(alt, ias, vs, c1)[300:])


def test_the_state_does_not_grow_with_the_flight():
    cfg = rev2()
    rng = np.random.default_rng(1)
    m = PhaseMachine(cfg)
    sizes = []
    for t in range(1, 6001):
        m.step(FE + 3000 + rng.normal(0, 3), 105.0, rng.normal(0, 100))
        if t in (500, 6000):
            s = m.state_dict()
            sizes.append(sum(len(v) if isinstance(v, list) else 1 for v in s.values()))
    assert sizes[0] == sizes[1]
    assert len(m.window) <= cfg.field_window_s


def test_missing_values_in_revision_2():
    cfg = rev2()
    # all missing: stays TAXI. Missing IAS alone: no TAXI exit and no entry (a condition that needs a missing value is false)
    n = 400
    nan = np.full(n, np.nan)
    assert (segment_phases(nan, nan, nan, cfg) == TAXI).all()
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    ias_missing = ias.copy()
    ias_missing[:] = np.nan
    p = segment_phases(alt, ias_missing, vs, cfg)
    assert TAKEOFF not in p and not np.isin(p, [CLIMB, CRUISE, DESCENT, APPROACH_LANDING]).any()  # no IAS, so TAXI never leaves (leaving needs IAS)
    assert np.array_equal(p, step_all(alt, ias_missing, vs, cfg))


# ------------------------------------------------------------------------------------------ added after the mutation run
def test_taxi_after_an_aborted_takeoff_needs_only_confirm_s():
    segs = [(120, 0, 0, 12, 12, 0), (40, 0, 0, 50, 50, 0), (200, 0, 0, 20, 20, 0)]  # a roll at 50 kt for 40 s, then the aircraft slows down and stays
    alt, ias, vs = build_profile(segs, noise=False)
    c = rev2(TREND_S=1, VSPD_LEVEL_FPM=300, GROUND_CONFIRM_S=60)
    p = segment_phases(alt, ias, vs, c)
    assert names(p) == ["TAXI", "TAKEOFF", "TAXI"]
    assert first(p, TAXI, 140) == 160 + c.confirm_s - 1  # CONFIRM_S (15) after TAKEOFF, not GROUND_CONFIRM_S (60)
    assert np.array_equal(p, step_all(alt, ias, vs, c))


def test_ias_exactly_at_the_taxi_limit_is_flying_for_the_exit_from_taxi():
    n = 200
    alt = np.where(np.arange(n) < 60, FE, FE + 500.0)  # a jump of 500 ft after the field window: h is 500 ft, no TAKEOFF possible
    vs = np.where(np.arange(n) < 60, 0.0, 700.0)
    c = rev2(TREND_S=1, VSPD_LEVEL_FPM=300)
    for ias_v, want in ((40.0, True), (39.9, False)):
        ias = np.where(np.arange(n) < 60, 0.0, ias_v)
        p = segment_phases(alt, ias, vs, c)
        assert (CLIMB in p) == want, ias_v
        if want:
            assert first(p, CLIMB) == 60 + c.confirm_s - 1
        assert np.array_equal(p, step_all(alt, ias, vs, c)), ias_v


def test_with_trend_1_v_is_vspd_to_the_last_bit():
    rng = np.random.default_rng(5)
    m = PhaseMachine(rev2(TREND_S=1))
    xs = rng.uniform(-900, 900, 2000)
    for x in xs:
        m.step(FE + 2000.0, 100.0, float(x))
        assert m.v == float(x)
    out = ph._smooth_vspd(xs, 1)
    assert np.array_equal(out, xs) and out is not xs
    # for TREND_S 30 the first value starts the average (not 0) and the next ones move it by 1/30 of the difference
    m = PhaseMachine(rev2(TREND_S=30))
    m.step(FE, 0.0, 600.0)
    assert m.v == 600.0
    m.step(FE, 0.0, 0.0)
    assert m.v == pytest.approx(600.0 - 600.0 / 30)


def test_a_saved_state_resumes_in_the_middle_of_every_count():
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (600, 3000, 3000, 105, 105, 0)]
    alt, ias, vs = build_profile(segs, noise=False)
    ias = ias.copy()
    ias[700:790] = 0.0  # TAXI after 30 s of the dropout, CRUISE again after 15 s of IAS (run_air counts)
    c = rev2(TREND_S=30, VSPD_LEVEL_FPM=150)
    want = step_all(alt, ias, vs, c)
    assert np.array_equal(want, segment_phases(alt, ias, vs, c)) and names(want).count("TAXI") == 2
    for k in list(range(690, 740)) + list(range(780, 815)):
        m = PhaseMachine(c)
        head = [m.step(a, i, v) for a, i, v in zip(alt[:k], ias[:k], vs[:k])]
        m2 = PhaseMachine(c)
        m2.load_state_dict(json.loads(json.dumps(m.state_dict(), allow_nan=True)))
        tail = [m2.step(a, i, v) for a, i, v in zip(alt[k:], ias[k:], vs[k:])]
        assert np.array_equal(np.array(head + tail, dtype=np.int8), want), k


def test_a_state_without_run_air_and_v_loads_with_empty_counts():
    m = PhaseMachine(rev2())
    m.load_state_dict({"t": 5, "active": CRUISE, "run": [0, 0, 0, 5, 0, 0], "last": [3000.0, 100.0, 0.0], "window": [FE], "field_elev": FE})
    assert m.run_air == [0] * 6 and np.isnan(m.v) and m.active == CRUISE
