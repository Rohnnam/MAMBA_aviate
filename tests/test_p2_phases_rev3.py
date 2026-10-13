"""P2.14 (DEC-23). Tests of logic revision 3 of data/phases.py on synthetic profiles. No real data is read.

Revision 3 is revision 2 with two more changes (see the header of data/phases.py):
  d. the cap: TAXI needs h < H_CRUISE_MIN_FT, so slow level flight high above the field is not TAXI;
  e. the reference: after a landing (a TAXI that follows DESCENT or APPROACH_LANDING) the field elevation is the altitude of that stop.
Revisions 1 and 2 are not changed; their tests are in tests/test_p2_phases.py and tests/test_p2_phases_rev2.py.

Tested here: the config rules; the conditions at every edge, against an oracle; flights without a landing at another field give the bands of revision 2;
the cap (an IAS dropout in cruise); a landing at a higher field below the cap, above the cap, and at a lower field; what moves the reference and what does not
(the start, a stop after CRUISE, a stop shorter than GROUND_CONFIRM_S, the field window, a false stop after a descent); check G2.6 (whole flight = one row at a
time, exactly, also the reference) on random profiles and on random multi-leg flights; an oracle written from the header; causality; the saved state.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from data import phases as ph
from data.phases import (
    APPROACH_LANDING,
    CLIMB,
    CRUISE,
    DESCENT,
    FAST_EXIT,
    FLIGHT_PHASES,
    LANDING_PHASES,
    PERMIT_REV2,
    PHASES,
    TAKEOFF,
    TAXI,
    PhaseConfig,
    PhaseMachine,
    phase_segments,
    segment_phases,
    segment_phases_with_reference,
)

try:
    from test_p2_phases import FE, LOCAL_FLIGHT, PATTERN, build_profile, random_profile, step_all, taxi_only
    from test_p2_phases_rev2 import BASE, bands, first, gentle_landing, glide_profile, names, random_config2, rev1, rev2
except ImportError:  # pragma: no cover
    from tests.test_p2_phases import FE, LOCAL_FLIGHT, PATTERN, build_profile, random_profile, step_all, taxi_only
    from tests.test_p2_phases_rev2 import BASE, bands, first, gentle_landing, glide_profile, names, random_config2, rev1, rev2


def rev3(**kw):
    d = {**BASE, "LOGIC_REV": 3, "GROUND_CONFIRM_S": 30, "TREND_S": 30, "VSPD_LEVEL_FPM": 150}
    d.update(kw)
    return PhaseConfig.from_thresholds(d)


CAP = BASE["H_CRUISE_MIN_FT"]  # 700


def two_legs(stop_h, stop_s=300, cruise_s=300):
    """First field, climb to 3000 ft above it, cruise, a descent of about 420 ft/min to a second field at stop_h above the first, roll-out, a stop of
    stop_s seconds, a take-off roll, a climb of 1880 ft and cruise. Noise free. Returns (alt, ias, vs) and the second of the start of the stop (the roll-out)."""
    d = 3000.0 - stop_h
    secs = int(round(d / 7.0))
    v = -d / secs * 60.0
    segs = [
        (120, 0, 0, 12, 12, 0),
        (30, 0, 0, 12, 60, 0),
        (257, 0, 3000, 70, 70, 700),
        (cruise_s, 3000, 3000, 105, 105, 0),
        (secs, 3000, stop_h, 90, 90, v),
        (30, stop_h, stop_h, 65, 30, 0),  # roll-out
        (stop_s, stop_h, stop_h, 0, 0, 0),
        (30, stop_h, stop_h, 12, 60, 0),  # take-off roll
        (200, stop_h, stop_h + 1880, 75, 75, 564),
        (300, stop_h + 1880, stop_h + 1880, 100, 100, 0),
    ]
    return build_profile(segs, noise=False), 120 + 30 + 257 + cruise_s + secs


def ref_of(alt, ias, vs, cfg):
    p, ref = segment_phases_with_reference(alt, ias, vs, cfg)
    return p, ref


# ------------------------------------------------------------------------------------------ config
def test_config_of_revision_3():
    c = rev3()
    assert (c.logic_rev, c.ground_confirm_s, c.trend_s, c.vspd_level_fpm, c.h_cruise_min_ft) == (3, 30, 30, 150.0, 700.0)
    # the same keys as revision 2, the same rules
    bad = [
        {**BASE, "LOGIC_REV": 3},
        {**BASE, "LOGIC_REV": 3, "TREND_S": 30},
        {**BASE, "LOGIC_REV": 3, "GROUND_CONFIRM_S": 30},
        {**BASE, "LOGIC_REV": 3, "GROUND_CONFIRM_S": 14, "TREND_S": 30},
        {**BASE, "LOGIC_REV": 3, "GROUND_CONFIRM_S": 30, "TREND_S": 0},
        {**BASE, "LOGIC_REV": 3, "GROUND_CONFIRM_S": 30, "TREND_S": 2.5},
        {**BASE, "LOGIC_REV": 3, "GROUND_CONFIRM_S": 30, "TREND_S": 30, "EXTRA": 1},
        {**BASE, "LOGIC_REV": 4, "GROUND_CONFIRM_S": 30, "TREND_S": 30},
        {**BASE, "LOGIC_REV": 0, "GROUND_CONFIRM_S": 30, "TREND_S": 30},
        {**BASE, "LOGIC_REV": 3.0000001, "GROUND_CONFIRM_S": 30, "TREND_S": 30},
        {**BASE, "GROUND_CONFIRM_S": 30, "TREND_S": 30},  # no key means revision 1
    ]
    for d in bad:
        with pytest.raises(ValueError):
            PhaseConfig.from_thresholds(d)
    with pytest.raises(ValueError, match="LOGIC_REV 3 needs"):
        PhaseConfig.from_thresholds({**BASE, "LOGIC_REV": 3})
    with pytest.raises(ValueError, match="LOGIC_REV 2 needs"):
        PhaseConfig.from_thresholds({**BASE, "LOGIC_REV": 2})
    with pytest.raises(ValueError, match="only with LOGIC_REV 2 or 3"):  # revision 1 with revision 2 keys: the message names both revisions
        PhaseConfig.from_thresholds({**BASE, "GROUND_CONFIRM_S": 30, "TREND_S": 30})
    PhaseConfig.from_thresholds({**BASE, "LOGIC_REV": 3, "GROUND_CONFIRM_S": 15, "TREND_S": 1})
    assert PhaseConfig.from_thresholds({**BASE, "LOGIC_REV": 3, "GROUND_CONFIRM_S": 30, "TREND_S": 30, "VSPD_LEVEL_FPM": 150}) == c


def test_revision_3_uses_the_permit_table_of_revision_2_and_the_landing_phases():
    assert LANDING_PHASES == frozenset({DESCENT, APPROACH_LANDING})
    assert FAST_EXIT == frozenset({TAKEOFF, APPROACH_LANDING})  # unchanged
    assert FLIGHT_PHASES == (CLIMB, CRUISE, DESCENT, APPROACH_LANDING)
    for rev in (2, 3):
        m = PhaseMachine(rev3() if rev == 3 else rev2())
        assert m.active == TAXI and m.landed is False
    # every change of every machine of revision 3 is a permitted change of revision 2 (random flights; see also the G2.6 tests)
    rng = np.random.default_rng(99)
    for _ in range(120):
        cfg = random_config3(rng)
        alt, ias, vs = random_profile(rng, int(rng.integers(50, 1500)))
        for a, b in zip(*(lambda r: (r[:-1], r[1:]))([x[0] for x in phase_segments(segment_phases(alt, ias, vs, cfg))])):
            assert a in PERMIT_REV2[b], (PHASES[a], PHASES[b])


# ------------------------------------------------------------------------------------------ the conditions
def _table_rev3(h, i, v, cfg):
    """The conditions of revision 3 written out as plain comparisons (an oracle)."""
    a, t, c, lv = cfg.ias_taxi_max_kt, cfg.h_takeoff_max_ft, cfg.h_cruise_min_ft, cfg.vspd_level_fpm
    nh, ni, nv = (not np.isfinite(x) for x in (h, i, v))
    taxi = (not nh) and (not ni) and (not nv) and i < a and abs(v) <= lv and h < c
    takeoff = (not nh) and (not ni) and i >= a and h < t
    climb = (not nh) and (not nv) and v > lv and h >= t
    cruise = (not nh) and (not nv) and abs(v) <= lv and h >= c
    descent = (not nh) and (not nv) and v < -lv and h >= c
    appr = (not nh) and (not nv) and h < c and v < -lv
    return tuple(int(x) for x in (taxi, takeoff, climb, cruise, descent, appr))


def test_conditions_of_revision_3_at_every_edge():
    cfg = rev3(VSPD_LEVEL_FPM=150)
    nan = float("nan")
    hs = {nan, -2000.0, 5000.0}
    for t in (cfg.h_takeoff_max_ft, cfg.h_cruise_min_ft):
        hs |= {t - 0.01, t, t + 0.01}
    iass = {nan, 0.0, 200.0, cfg.ias_taxi_max_kt - 0.01, cfg.ias_taxi_max_kt, cfg.ias_taxi_max_kt + 0.01}
    lv = cfg.vspd_level_fpm
    vss = {nan, 0.0, 2500.0, -2500.0, lv - 0.01, lv, lv + 0.01, -lv + 0.01, -lv, -lv - 0.01}
    n = 0
    for h in sorted(hs, key=lambda x: (np.isnan(x), x)):
        for i in sorted(iass, key=lambda x: (np.isnan(x), x)):
            for v in sorted(vss, key=lambda x: (np.isnan(x), x)):
                want = _table_rev3(h, i, v, cfg)
                assert tuple(int(x) for x in ph._conditions_scalar(h, i, v, cfg)) == want, (h, i, v)
                vec = ph._conditions_vector(np.array([h]), np.array([i]), np.array([v]), cfg)
                assert tuple(int(x[0]) for x in vec) == want, (h, i, v, "vector")
                n += 1
    assert n >= 500
    # the cap, in words: slow and level 5000 ft above the reference is not the ground (revision 2 says it is); just below the cap it is
    assert ph._conditions_scalar(5000.0, 20.0, 0.0, rev2())[TAXI] and not ph._conditions_scalar(5000.0, 20.0, 0.0, cfg)[TAXI]
    assert ph._conditions_scalar(CAP - 0.01, 20.0, 0.0, cfg)[TAXI] and not ph._conditions_scalar(CAP, 20.0, 0.0, cfg)[TAXI]
    assert ph._conditions_scalar(-2000.0, 20.0, 0.0, cfg)[TAXI]  # the cap has no lower limit: a lower field is the ground
    assert not ph._conditions_scalar(float("nan"), 20.0, 0.0, cfg)[TAXI]  # a missing h is not below the cap
    # and the cap is H_CRUISE_MIN_FT, not another number: move it and the edge moves with it
    cfg2 = rev3(H_CRUISE_MIN_FT=950)
    assert ph._conditions_scalar(940.0, 20.0, 0.0, cfg2)[TAXI] and not ph._conditions_scalar(960.0, 20.0, 0.0, cfg2)[TAXI]


# ------------------------------------------------------------------------------------------ flights without a landing at another field
@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("name,segments", [("local", LOCAL_FLIGHT), ("pattern", PATTERN)])
def test_a_flight_that_lands_at_its_own_field_has_the_bands_of_revision_2(name, segments, noise):
    alt, ias, vs = build_profile(segments, noise=noise)
    for kw in ({}, {"TREND_S": 1, "VSPD_LEVEL_FPM": 300}):
        assert bands(segment_phases(alt, ias, vs, rev3(**kw))) == bands(segment_phases(alt, ias, vs, rev2(**kw))), (name, noise, kw)


def test_taxi_only_and_the_glide_are_as_in_revision_2():
    alt, ias, vs = taxi_only()
    assert (segment_phases(alt, ias, vs, rev3()) == TAXI).all()
    (alt, ias, vs), _ = glide_profile(-200)
    assert np.array_equal(segment_phases(alt, ias, vs, rev3()), segment_phases(alt, ias, vs, rev2()))


# ------------------------------------------------------------------------------------------ the cap
def test_an_ias_dropout_in_cruise_high_above_the_field_is_not_taxi():
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (600, 3000, 3000, 105, 105, 0)]
    alt, ias, vs = build_profile(segs, noise=False)
    ias = ias.copy()
    ias[700:790] = 0.0  # IAS reads 0 for 90 s in level cruise, 3000 ft above the field
    c2, c3 = rev2(), rev3()
    assert names(segment_phases(alt, ias, vs, c2)) == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE", "TAXI", "CRUISE"]  # revision 2: a false TAXI band
    p = segment_phases(alt, ias, vs, c3)
    assert names(p) == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE"]  # revision 3: CRUISE goes on
    assert np.array_equal(p, step_all(alt, ias, vs, c3))
    # the reference did not move
    assert (segment_phases_with_reference(alt, ias, vs, c3)[1] == FE).all()


def test_a_dropout_at_pattern_height_is_not_taxi_either():
    a = CAP + 10.0
    segs = [(90, 0, 0, 12, 12, 0), (25, 0, 0, 12, 60, 0), (100, 0, a, 80, 80, 600), (300, a, a, 90, 90, 0)]
    alt, ias, vs = build_profile(segs, noise=False)
    ias = ias.copy()
    ias[250:330] = 0.0
    assert TAXI not in segment_phases(alt, ias, vs, rev3())[200:]
    assert TAXI in segment_phases(alt, ias, vs, rev2())[200:]


# ------------------------------------------------------------------------------------------ a landing at another field
@pytest.mark.parametrize("stop_h", [300.0, 620.0, 690.0])
def test_a_landing_at_a_higher_field_below_the_cap_gets_a_takeoff_again(stop_h):
    (alt, ias, vs), t_roll = two_legs(stop_h)
    c = rev3()
    p, ref = ref_of(alt, ias, vs, c)
    seq = names(p)
    assert seq[0] == "TAXI" and seq[-4:] == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE"], seq
    # revision 2 has no TAKEOFF at the second field (h from the first field is above H_TAKEOFF_MAX_FT) when the field is higher than that
    if stop_h > BASE["H_TAKEOFF_MAX_FT"]:
        assert names(segment_phases(alt, ias, vs, rev2()))[-3:-1] != ["TAKEOFF", "CLIMB"]
        assert "TAKEOFF" not in names(segment_phases(alt, ias, vs, rev2()))[5:]
    # the reference is the first field until the landing stop has held GROUND_CONFIRM_S seconds, then the second field
    k_taxi = first(p, TAXI, t_roll)
    assert (ref[:k_taxi] == FE).all()
    assert ref[-1] == pytest.approx(FE + stop_h, abs=1e-9)
    changed = np.flatnonzero(ref != FE)
    assert changed.size and changed[0] > k_taxi  # it moves later than the first second of TAXI (the stop has to hold GROUND_CONFIRM_S seconds)
    assert np.array_equal(p, step_all(alt, ias, vs, c))
    # the first TAKEOFF of the second leg starts after the stop and the climb after it
    assert first(p, TAKEOFF, k_taxi) > k_taxi and first(p, CLIMB, k_taxi) > first(p, TAKEOFF, k_taxi)


def test_the_reference_moves_after_ground_confirm_s_seconds_of_the_stop():
    (alt, ias, vs), t_roll = two_legs(620.0)
    c = rev3()
    p, ref = ref_of(alt, ias, vs, c)
    k_taxi = first(p, TAXI, t_roll)
    slow = ph._run_length((ias < c.ias_taxi_max_kt) & (np.abs(ph._smooth_vspd(vs, c.trend_s)) <= c.vspd_level_fpm))
    # the first second of the landing stop in which the condition has held GROUND_CONFIRM_S seconds in a row, from the second in which it is TAXI
    k_move = int(np.flatnonzero((slow >= c.ground_confirm_s) & (np.arange(len(p)) >= k_taxi))[0])
    assert ref[k_move] == FE and ref[k_move + 1] == pytest.approx(alt[k_move])  # the reference of second t+1 is the altitude of second t, from the second t that holds the count
    assert (ref[: k_move + 1] == FE).all()
    # TAXI after APPROACH_LANDING is active after CONFIRM_S seconds; the reference waits for GROUND_CONFIRM_S: they differ by 15 s here
    assert names(p)[-5] == "APPROACH_LANDING"
    assert k_move - k_taxi == c.ground_confirm_s - c.confirm_s == 15


def test_a_landing_at_a_field_above_the_cap_is_not_taxi_a_known_limit():
    (alt, ias, vs), _ = two_legs(900.0)
    p = segment_phases(alt, ias, vs, rev3())
    assert TAXI not in p[200:]  # the stop is 900 ft above the reference: not below H_CRUISE_MIN_FT, not the ground
    assert PHASES[int(p[600])] in ("CRUISE", "DESCENT")  # the aircraft stands still labelled with a flight phase: flag E of Rule P2 counts it
    assert "TAXI" in names(segment_phases(alt, ias, vs, rev2()))[5:]  # revision 2 had TAXI there (no cap)
    assert np.array_equal(p, step_all(alt, ias, vs, rev3()))
    assert (segment_phases_with_reference(alt, ias, vs, rev3())[1] == FE).all()


def test_a_landing_at_a_lower_field_moves_the_reference_down():
    (alt, ias, vs), _ = two_legs(-1500.0)
    c = rev3()
    p, ref = ref_of(alt, ias, vs, c)
    assert names(p)[-4:] == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE"]
    assert ref[-1] == pytest.approx(FE - 1500.0)
    assert np.array_equal(p, step_all(alt, ias, vs, c))


def test_two_landings_two_moves_and_the_way_back():
    # field A -> field B (500 ft higher) -> field A again. The reference follows the aircraft's stops and the cap is measured from the last one.
    segs = [
        (120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (200, 3000, 3000, 105, 105, 0),
        (357, 3000, 500, 90, 90, -420), (30, 500, 500, 65, 30, 0), (200, 500, 500, 0, 0, 0), (30, 500, 500, 12, 60, 0),
        (100, 500, 1700, 75, 75, 720), (200, 1700, 1700, 100, 100, 0),
        (171, 1700, 0, 90, 90, -420), (30, 0, 0, 65, 30, 0), (200, 0, 0, 0, 0, 0),
    ]
    alt, ias, vs = build_profile(segs, noise=False)
    c = rev3()
    p, ref = ref_of(alt, ias, vs, c)
    assert names(p).count("TAXI") == 3 and names(p).count("TAKEOFF") == 2
    vals = []
    for r in ref:
        if not vals or r != vals[-1]:
            vals.append(r)
    assert vals == [FE, FE + 500.0, FE + 0.0]  # A, then B, then A again
    assert names(p)[-1] == "TAXI"
    assert np.array_equal(p, step_all(alt, ias, vs, c))


# ------------------------------------------------------------------------------------------ what does not move the reference
def test_the_start_a_stop_after_cruise_and_a_short_stop_do_not_move_it():
    # the start: a long stop at the first field, active from the first second. The reference is the median of the first 60 s and stays so.
    alt, ias, vs = taxi_only()
    p, ref = ref_of(alt, ias, vs, rev3())
    assert (ref[60:] == ref[59]).all() and (p == TAXI).all()
    # a stop after CRUISE (the glide never passes -150 ft/min on average, so the landing has no DESCENT and no APPROACH_LANDING): TAXI, but no landing
    (alt, ias, vs), _ = gentle_landing(stop_h=500.0)
    c = rev3(TREND_S=1, VSPD_LEVEL_FPM=300)
    p, ref = ref_of(alt, ias, vs, c)
    assert names(p) == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE", "TAXI"]
    assert (ref == FE).all()  # the reference stays at the first field: the stop is 500 ft above it
    assert np.array_equal(p, step_all(alt, ias, vs, c))
    # a stop that lasts less than GROUND_CONFIRM_S seconds after a landing (hand-made; no average of VSpd, so the stop is the IAS count alone).
    # The field is 300 ft above the first one, so the approach is below H_CRUISE_MIN_FT for a long time and APPROACH_LANDING is confirmed: TAXI follows it
    # after CONFIRM_S (15) seconds. A stop of 20 s is TAXI for 5 s and does not move the reference; a stop of 45 s does, from the second in which it holds 30 s.
    c = rev3(TREND_S=1, VSPD_LEVEL_FPM=300)
    for slow_s, moves in ((20, False), (29, False), (30, True), (45, True)):
        d = 2700.0
        secs = int(round(d / 7.0))
        segs = [
            (120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0),
            (secs, 3000, 300, 90, 90, -d / secs * 60.0), (slow_s, 300, 300, 30, 30, 0), (10, 300, 300, 50, 70, 0), (200, 300, 2180, 75, 75, 564), (300, 2180, 2180, 100, 100, 0),
        ]
        alt, ias, vs = build_profile(segs, noise=False)
        p, ref = ref_of(alt, ias, vs, c)
        assert "APPROACH_LANDING" in names(p)  # the stop follows an approach, so it is a landing
        t_stop = 120 + 30 + 257 + 300 + secs
        k_taxi = first(p, TAXI, t_stop)
        assert k_taxi == t_stop + c.confirm_s - 1, slow_s  # TAXI after APPROACH_LANDING: CONFIRM_S
        if moves:
            assert ref[-1] == pytest.approx(FE + 300.0), slow_s
            k_move = t_stop + c.ground_confirm_s - 1  # the second whose count reaches GROUND_CONFIRM_S: the reference of the next second is its altitude
            assert ref[k_move] == FE and ref[k_move + 1] == pytest.approx(alt[k_move]), slow_s
        else:
            assert (ref == FE).all(), slow_s
        assert np.array_equal(p, step_all(alt, ias, vs, c)), slow_s


def test_a_false_stop_after_a_descent_moves_the_reference_but_never_above_the_cap():
    # the documented risk: IAS reads 0 for 90 s in level flight 500 ft above the field, right after a descent. It looks like a landing.
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0), (300, 3000, 500, 95, 95, -500), (600, 500, 500, 105, 105, 0)]
    alt, ias, vs = build_profile(segs, noise=False)
    ias = ias.copy()
    ias[1100:1190] = 0.0
    p, ref = ref_of(alt, ias, vs, rev3())
    assert "APPROACH_LANDING" in names(p) and ref[-1] == pytest.approx(FE + 500.0)
    assert (ref - FE).max() < CAP  # a move is a stop below the cap, so one false stop moves the reference by less than H_CRUISE_MIN_FT
    # the same dropout 2000 ft above the field after the same kind of descent: the cap refuses it
    segs2 = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0), (150, 3000, 2000, 95, 95, -400), (600, 2000, 2000, 105, 105, 0)]
    alt, ias, vs = build_profile(segs2, noise=False)
    ias = ias.copy()
    ias[900:990] = 0.0
    p, ref = ref_of(alt, ias, vs, rev3())
    assert TAXI not in p[200:] and (ref == FE).all()


def test_the_reference_follows_the_stop_and_freezes_when_it_ends():
    # a landing stop at +400 ft in which the altitude drifts by +1 ft/s (60 ft/min, under the level limit) for 100 s, then a take-off roll
    segs = [
        (120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0),
        (371, 3000, 400, 90, 90, -420), (30, 400, 400, 65, 30, 0), (100, 400, 500, 0, 0, 60), (30, 500, 500, 12, 60, 0), (200, 500, 2380, 75, 75, 564),
    ]
    alt, ias, vs = build_profile(segs, noise=False)
    c = rev3()
    p, ref = ref_of(alt, ias, vs, c)
    t_stop = 120 + 30 + 257 + 300 + 371 + 30
    # during the stop (after the count) the reference is the altitude of the previous second
    k = t_stop + 80
    assert ref[k] == pytest.approx(alt[k - 1])
    # at the end of the stop the reference stays: the take-off roll and the climb do not move it
    end_stop = t_stop + 100
    assert np.ptp(ref[end_stop + 40 :]) == 0.0
    assert ref[-1] <= alt[end_stop] and ref[-1] >= alt[end_stop - 40]
    assert names(p)[-3:] == ["TAXI", "TAKEOFF", "CLIMB"]
    assert np.array_equal(p, step_all(alt, ias, vs, c))


def test_the_reference_does_not_move_during_the_field_window():
    # a short-count machine so that a landing stop has its count long before second FIELD_WINDOW_S: the reference is the window median until the window ends
    c = rev3(CONFIRM_S=2, GROUND_CONFIRM_S=3, TREND_S=1, FIELD_WINDOW_S=100, VSPD_LEVEL_FPM=300)
    segs = [
        (40, 0, 0, 0, 0, 0), (10, 0, 0, 10, 60, 0), (5, 0, 1000, 70, 70, 12000), (5, 1000, 1000, 100, 100, 0), (5, 1000, 0, 90, 90, -12000),
        (5, 0, 0, 90, 30, 0), (80, 0, 80, 0, 0, 60),  # the stop: the altitude drifts up by 1 ft/s (60 ft/min, level), so that no two seconds have the same altitude
    ]
    alt, ias, vs = build_profile(segs, noise=False)
    alt = alt.copy()
    alt[70:] += 600.0  # the second field is 600 ft higher: the landing stop starts at second 70 and has its count of 3 at second 72
    p, ref = ref_of(alt, ias, vs, c)
    fe = ph._field_elevation(alt, 100)
    assert names(p)[:7] == ["TAXI", "TAKEOFF", "CLIMB", "CRUISE", "DESCENT", "APPROACH_LANDING", "TAXI"], names(p)
    k_stop = first(p, TAXI, 60)
    assert 70 <= k_stop < 80
    assert np.array_equal(ref[:100], fe[:100])  # the window decides until second 99, although the stop has held its count since second 72
    assert ref[100] == fe[99] and fe[99] != alt[99]  # and the second 99 does not move it either (the stop is at a different altitude than the median)
    assert ref[101] == alt[100] and alt[100] != alt[101]  # the first move: second 100 is the first second with t >= FIELD_WINDOW_S; the reference of second 101 is its altitude
    assert ref[102] == alt[101]  # and it follows the altitude of the stop from there on
    assert np.array_equal(p, step_all(alt, ias, vs, c))
    w_ph, w_ref = ref_by_steps(alt, ias, vs, c)  # the machine that serves does the same, second by second, also at the edge of the window
    assert np.array_equal(w_ph, p) and np.array_equal(w_ref, ref)


def test_ias_exactly_at_the_taxi_limit_is_fast_when_a_flight_phase_follows_a_stop_and_just_below_it_is_not():
    c = rev3()
    lim = c.ias_taxi_max_kt
    # after a stop, a flight phase needs CONFIRM_S seconds of its condition at IAS >= the limit (a dropout to a low IAS must not leave the stop)
    for held, want in ((lim, CRUISE), (lim - 0.01, TAXI)):
        alt, ias, vs = build_profile([(60, 0, 0, 12, 12, 0), (40, 1000, 1000, held, held, 0)], noise=False)
        assert (ias[60:] == held).all()
        p, _ = ref_of(alt, ias, vs, c)
        assert p[-1] == want, (held, names(p))
        assert np.array_equal(p, step_all(alt, ias, vs, c))
        if want == CRUISE:
            assert first(p, CRUISE) == 60 + c.confirm_s - 1
    # and the take-off, whose own condition has the same edge
    alt, ias, vs = build_profile([(60, 0, 0, 12, 12, 0), (40, 0, 0, lim, lim, 0)], noise=False)
    p, _ = ref_of(alt, ias, vs, c)
    assert p[-1] == TAKEOFF and np.array_equal(p, step_all(alt, ias, vs, c))


def test_only_a_revision_3_machine_moves_the_reference_whatever_flag_a_loaded_state_has():
    state = {"t": 500, "active": TAXI, "run": [100, 0, 0, 0, 0, 0], "last": [FE + 620.0, 0.0, 0.0], "window": [FE] * 60, "field_elev": FE, "landed": True, "v": 0.0}
    m3 = PhaseMachine(rev3())
    m3.load_state_dict(copy.deepcopy(state))
    m3.step(FE + 620.0, 0.0, 0.0)
    assert m3.field_elev == FE + 620.0  # a landed stop of 101 s: the reference is its altitude
    m2 = PhaseMachine(rev2())
    m2.load_state_dict(copy.deepcopy(state))
    m2.step(FE + 620.0, 0.0, 0.0)
    assert m2.field_elev == FE  # revision 2 has no landing rule, whatever the flag says


# ------------------------------------------------------------------------------------------ G2.6 and the oracle
def random_config3(rng):
    d = {**BASE}
    d["CONFIRM_S"] = int(rng.integers(1, 16))
    d["FIELD_WINDOW_S"] = int(rng.integers(1, 100))
    d["IAS_TAXI_MAX_KT"] = float(rng.uniform(20, 60))
    d["VSPD_LEVEL_FPM"] = float(rng.uniform(80, 500))
    d["H_TAXI_MAX_FT"] = float(rng.uniform(50, 200))
    d["H_TAKEOFF_MAX_FT"] = float(rng.uniform(200, 500))
    d["H_CRUISE_MIN_FT"] = float(rng.uniform(600, 1500))
    d["LOGIC_REV"] = 3
    d["GROUND_CONFIRM_S"] = d["CONFIRM_S"] + int(rng.integers(0, 80))
    d["TREND_S"] = int(rng.choice([1, 1, 2, 5, 15, 30, 60, 90]))
    return PhaseConfig.from_thresholds(d)


def random_legs(rng):
    """A random flight of 1 to 4 legs between fields of different elevation. Each leg: roll, climb, cruise (maybe with a dropout of IAS), descent, roll-out,
    a stop. Noise, missing bursts and an occasional second dropout are added after the profile is built."""
    h_field = 0.0
    segs = [(int(rng.integers(20, 200)), 0, 0, 12, 12, 0)]
    for leg in range(int(rng.integers(1, 5))):
        segs.append((int(rng.integers(10, 40)), h_field, h_field, 12, 60, 0))
        up = float(rng.uniform(500, 4000))
        dur = int(rng.integers(60, 400))
        segs.append((dur, h_field, h_field + up, 70, 70, up / dur * 60))
        cr = int(rng.integers(30, 600))
        segs.append((cr, h_field + up, h_field + up, 105, 105, 0))
        if rng.random() < 0.4:  # a dropout of IAS in cruise
            segs.append((int(rng.integers(20, 150)), h_field + up, h_field + up, 0, 0, 0))
            segs.append((int(rng.integers(20, 200)), h_field + up, h_field + up, 105, 105, 0))
        nxt = h_field + float(rng.choice([0.0, rng.uniform(-300, 900), rng.uniform(-1800, 1800)]))
        dd = int(rng.integers(60, 500))
        segs.append((dd, h_field + up, nxt, 90, 90, (nxt - h_field - up) / dd * 60))
        segs.append((int(rng.integers(10, 40)), nxt, nxt, 65, 30, 0))
        segs.append((int(rng.integers(5, 200)), nxt, nxt, 0, 0, 0))
        h_field = nxt
    alt, ias, vs = build_profile(segs, seed=int(rng.integers(0, 1000)), noise=bool(rng.random() < 0.7))
    for col in (alt, ias, vs):
        for _ in range(int(rng.integers(0, 3))):
            s = int(rng.integers(0, len(col)))
            col[s : s + int(rng.integers(1, 30))] = np.nan
    return alt, ias, vs


def oracle_rev3(alt, ias, vs, cfg):
    """Revision 3 written second time, from the header, one row at a time, with plain Python (an oracle). Returns phases and the reference of every second."""
    nan = float("nan")
    a_max, t_max, c_min, lv = cfg.ias_taxi_max_kt, cfg.h_takeoff_max_ft, cfg.h_cruise_min_ft, cfg.vspd_level_fpm
    last = [nan, nan, nan]
    window = []
    ref = nan
    v = nan
    active, landed = TAXI, False
    count = [0] * 6
    count_air = [0] * 6
    out, refs = [], []
    for t in range(len(alt)):
        for k, x in enumerate((alt[t], ias[t], vs[t])):
            if not math.isnan(x):
                last[k] = float(x)
        if t < cfg.field_window_s and not math.isnan(alt[t]):
            window.append(float(alt[t]))
            ref = float(np.median(window))
        refs.append(ref)
        if not math.isnan(last[2]):
            if cfg.trend_s == 1 or math.isnan(v):
                v = last[2]
            else:
                v = v + (last[2] - v) / cfg.trend_s
        h, i = last[0] - ref, last[1]
        known = lambda *xs: all(not math.isnan(x) for x in xs)  # noqa: E731
        cond = [
            known(i, v, h) and i < a_max and abs(v) <= lv and h < c_min,
            known(i, h) and i >= a_max and h < t_max,
            known(v, h) and v > lv and h >= t_max,
            known(v, h) and abs(v) <= lv and h >= c_min,
            known(v, h) and v < -lv and h >= c_min,
            known(v, h) and h < c_min and v < -lv,
        ]
        for p in range(6):
            count[p] = count[p] + 1 if cond[p] else 0
            count_air[p] = count_air[p] + 1 if (cond[p] and known(i) and i >= a_max) else 0
        for p in range(6):
            if p == active or active not in PERMIT_REV2[p]:
                continue
            if p == TAXI:
                n_needed = cfg.confirm_s if active in (TAKEOFF, APPROACH_LANDING) else cfg.ground_confirm_s
                got = count[p]
            elif p in (CLIMB, CRUISE, DESCENT, APPROACH_LANDING) and active == TAXI:
                n_needed, got = cfg.confirm_s, count_air[p]
            else:
                n_needed, got = cfg.confirm_s, count[p]
            if got >= n_needed:
                landed = (p == TAXI) and active in (DESCENT, APPROACH_LANDING)
                active = p
                break
        out.append(active)
        if t >= cfg.field_window_s and active == TAXI and landed and count[TAXI] >= cfg.ground_confirm_s:
            ref = last[0]
    return np.array(out, dtype=np.int8), np.array(refs)


def ref_by_steps(alt, ias, vs, cfg):
    """The reference that PhaseMachine used in every second: field_elev after the window update of that second, before the landing update."""
    m = PhaseMachine(cfg)
    phases, refs = [], []
    for t, (a, i, v) in enumerate(zip(alt, ias, vs)):
        before = m.field_elev
        phases.append(m.step(a, i, v))
        if t < cfg.field_window_s:
            refs.append(m.field_elev)  # the window median that includes second t
        else:
            refs.append(before)
    return np.array(phases, dtype=np.int8), np.array(refs)


def test_g26_whole_flight_equals_one_row_at_a_time_for_revision_3_with_random_profiles():
    rng = np.random.default_rng(2025)
    lengths = [0, 1, 2, 5, 9, 10, 11, 59, 60, 61, 120] + [int(x) for x in rng.integers(100, 2500, size=289)]
    n_changes = n_taxi_after_flight = n_landing = 0
    for n in lengths:
        cfg = random_config3(rng)
        alt, ias, vs = random_profile(rng, n) if n else (np.empty(0),) * 3
        got, ref = segment_phases_with_reference(alt, ias, vs, cfg)
        want = step_all(alt, ias, vs, cfg)
        assert np.array_equal(got, want), f"length {n}"
        assert np.array_equal(got, segment_phases(alt, ias, vs, cfg))
        runs = phase_segments(got) if n else []
        n_changes += max(len(runs) - 1, 0)
        n_taxi_after_flight += sum(1 for a, b in zip(runs, runs[1:]) if b[0] == TAXI and a[0] not in (TAKEOFF, APPROACH_LANDING))
        n_landing += sum(1 for a, b in zip(runs, runs[1:]) if b[0] == TAXI and a[0] in LANDING_PHASES)
        if n:
            w_ph, w_ref = ref_by_steps(alt, ias, vs, cfg)
            assert np.array_equal(w_ph, got) and np.array_equal(w_ref, ref, equal_nan=True), f"reference, length {n}"
    assert n_changes > 300 and n_taxi_after_flight > 20
    assert n_landing > 10  # the random profiles do reach the landing edge


def test_g26_and_the_oracle_on_random_multi_leg_flights():
    rng = np.random.default_rng(31337)
    n_moves = n_flights_moved = n_cap = 0
    c_list = [rev3(), rev3(TREND_S=1, VSPD_LEVEL_FPM=300), rev3(TREND_S=60, VSPD_LEVEL_FPM=200)]
    for k in range(70):
        alt, ias, vs = random_legs(rng)
        cfg = c_list[k % 3] if k < 45 else random_config3(rng)
        got, ref = segment_phases_with_reference(alt, ias, vs, cfg)
        w_ph, w_ref = ref_by_steps(alt, ias, vs, cfg)
        o_ph, o_ref = oracle_rev3(alt, ias, vs, cfg)
        assert np.array_equal(got, w_ph) and np.array_equal(ref, w_ref, equal_nan=True), k
        assert np.array_equal(got, o_ph) and np.array_equal(ref, o_ref, equal_nan=True), f"oracle {k}"
        moved = np.flatnonzero(np.diff(ref[cfg.field_window_s :]) != 0) if len(ref) > cfg.field_window_s else []
        n_moves += int(len(moved) > 0)
        n_flights_moved += int(len(moved) > 0)
        n_cap += int(np.nanmax(np.abs(ref - ref[0])) > cfg.h_cruise_min_ft) if len(ref) else 0
    assert n_flights_moved >= 30  # most of the multi-leg flights move the reference (the test is not trivial)
    assert n_cap >= 3  # and some of them by more than the cap in total (several legs)


def test_the_oracle_equals_the_machine_on_the_hand_made_profiles():
    for segs in (LOCAL_FLIGHT, PATTERN):
        alt, ias, vs = build_profile(segs)
        for c in (rev3(), rev3(TREND_S=1, VSPD_LEVEL_FPM=300)):
            o_ph, o_ref = oracle_rev3(alt, ias, vs, c)
            assert np.array_equal(o_ph, segment_phases(alt, ias, vs, c))
    for stop_h in (-1500.0, 0.0, 300.0, 620.0, 900.0):
        (alt, ias, vs), _ = two_legs(stop_h)
        for c in (rev3(), rev3(TREND_S=1, VSPD_LEVEL_FPM=300)):
            o_ph, o_ref = oracle_rev3(alt, ias, vs, c)
            got, ref = segment_phases_with_reference(alt, ias, vs, c)
            assert np.array_equal(o_ph, got) and np.array_equal(o_ref, ref)


def test_every_change_of_a_multi_leg_flight_is_permitted():
    rng = np.random.default_rng(5)
    for _ in range(40):
        alt, ias, vs = random_legs(rng)
        p = segment_phases(alt, ias, vs, rev3())
        for a, b in zip(*(lambda r: (r[:-1], r[1:]))([x[0] for x in phase_segments(p)])):
            assert a in PERMIT_REV2[b]


def test_revision_3_is_causal_also_for_the_reference():
    rng = np.random.default_rng(7)
    for _ in range(30):
        alt, ias, vs = random_legs(rng)
        cfg = random_config3(rng) if rng.random() < 0.5 else rev3()
        full, ref = segment_phases_with_reference(alt, ias, vs, cfg)
        k = int(rng.integers(1, len(alt)))
        head, head_ref = segment_phases_with_reference(alt[:k], ias[:k], vs[:k], cfg)
        assert np.array_equal(head, full[:k]) and np.array_equal(head_ref, ref[:k], equal_nan=True)
        alt2, ias2, vs2 = alt.copy(), ias.copy(), vs.copy()
        alt2[k:], ias2[k:], vs2[k:] = rng.uniform(0, 5000), rng.uniform(0, 120), rng.uniform(-900, 900)
        late, late_ref = segment_phases_with_reference(alt2, ias2, vs2, cfg)
        assert np.array_equal(late[:k], full[:k]) and np.array_equal(late_ref[:k], ref[:k], equal_nan=True)


# ------------------------------------------------------------------------------------------ the state
def test_state_roundtrip_in_the_middle_of_a_landing_stop():
    (alt, ias, vs), t_roll = two_legs(620.0)
    cfg = rev3()
    want, want_ref = ref_of(alt, ias, vs, cfg)
    k_taxi = first(want, TAXI, t_roll)
    flag_seen = False
    for k in list(range(t_roll - 5, t_roll + 120)) + list(range(k_taxi + 5, k_taxi + 70)) + [len(alt) - 1]:
        m = PhaseMachine(cfg)
        head = [m.step(a, i, v) for a, i, v in zip(alt[:k], ias[:k], vs[:k])]
        state = copy.deepcopy(m.state_dict())
        flag_seen |= bool(state["landed"])
        m2 = PhaseMachine(cfg)
        m2.load_state_dict(json.loads(json.dumps(state, allow_nan=True)))
        assert m2.landed == m.landed and m2.field_elev == m.field_elev
        tail = [m2.step(a, i, v) for a, i, v in zip(alt[k:], ias[k:], vs[k:])]
        assert np.array_equal(np.array(head + tail, dtype=np.int8), want), k
        assert m2.field_elev == pytest.approx(FE + 620.0)  # the last reference of the flight, whichever second the state was saved in
    assert flag_seen  # some of the saved states were taken while the flag was set


def test_a_state_without_landed_loads_with_the_flag_cleared():
    m = PhaseMachine(rev3())
    m.load_state_dict({"t": 5, "active": CRUISE, "run": [0, 0, 0, 5, 0, 0], "last": [3000.0, 100.0, 0.0], "window": [FE], "field_elev": FE})
    assert m.landed is False and m.active == CRUISE
    s = m.state_dict()
    assert s["landed"] is False


def test_the_state_does_not_grow_and_the_reference_is_a_number():
    cfg = rev3()
    rng = np.random.default_rng(1)
    m = PhaseMachine(cfg)
    sizes = []
    for t in range(1, 6001):
        m.step(FE + 3000 + rng.normal(0, 3), 105.0, rng.normal(0, 100))
        if t in (500, 6000):
            s = m.state_dict()
            sizes.append(sum(len(v) if isinstance(v, list) else 1 for v in s.values()))
    assert sizes[0] == sizes[1]
    assert len(m.window) <= cfg.field_window_s and np.isfinite(m.field_elev)


def test_reset_clears_the_flag_and_the_reference():
    (alt, ias, vs), _ = two_legs(620.0)
    m = PhaseMachine(rev3())
    for a, i, v in zip(alt, ias, vs):
        m.step(a, i, v)
    assert m.field_elev == pytest.approx(FE + 620.0)
    m.reset()
    assert m.landed is False and math.isnan(m.field_elev) and m.active == TAXI and m.t == 0


# ------------------------------------------------------------------------------------------ missing values and the helper
def test_missing_values_in_revision_3():
    cfg = rev3()
    n = 400
    nan = np.full(n, np.nan)
    assert (segment_phases(nan, nan, nan, cfg) == TAXI).all()
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    ias_missing = np.full_like(ias, np.nan)
    p = segment_phases(alt, ias_missing, vs, cfg)
    assert not np.isin(p, [TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH_LANDING]).any()
    assert np.array_equal(p, step_all(alt, ias_missing, vs, cfg))
    # no altitude in the first window: h is missing for the whole flight, so nothing can leave TAXI, as in revision 2
    alt_missing = alt.copy()
    alt_missing[:200] = np.nan
    assert np.array_equal(segment_phases(alt_missing, ias, vs, cfg), step_all(alt_missing, ias, vs, cfg))
    alt_none = np.full_like(alt, np.nan)
    assert (segment_phases(alt_none, ias, vs, cfg) == TAXI).all()
    assert np.array_equal(segment_phases(alt_none, ias, vs, cfg), step_all(alt_none, ias, vs, cfg))


def test_segment_phases_with_reference_for_the_other_revisions_and_its_checks():
    alt, ias, vs = build_profile(LOCAL_FLIGHT)
    for c in (rev1(), rev2()):
        p, ref = segment_phases_with_reference(alt, ias, vs, c)
        assert np.array_equal(p, segment_phases(alt, ias, vs, c))
        assert np.array_equal(ref, ph._field_elevation(alt, c.field_window_s))
        assert (ref[c.field_window_s :] == ref[c.field_window_s - 1]).all()
    p, ref = segment_phases_with_reference(np.empty(0), np.empty(0), np.empty(0), rev3())
    assert p.shape == (0,) and ref.shape == (0,) and p.dtype == np.int8
    p, ref = segment_phases_with_reference(np.empty(0), np.empty(0), np.empty(0), rev2())
    assert p.shape == (0,) and ref.shape == (0,)
    with pytest.raises(ValueError):
        segment_phases_with_reference(alt, ias[:-1], vs, rev3())
    with pytest.raises(ValueError):
        segment_phases(alt, ias[:-1], vs, rev3())
    # revision 3 with the values of revision 2 and no landing gives the same answer as revision 2 on a flight that never goes high
    p3, _ = segment_phases_with_reference(*taxi_only(), rev3())
    assert (p3 == TAXI).all()
