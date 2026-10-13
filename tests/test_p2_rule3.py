"""P2.14 (DEC-21) and scripts/phase_rule3.py (Rule P3). Tests of the two new defect flags (R, A), the choice, the bar, the run (fresh DEV flights
only, resumable, changes nothing) and of the whole chain on flights with a known story.

The flags E, M, F, L, T are those of Rule P2 and are tested in tests/test_p2_rule2.py. The run is tested on the fake NGAFID world
(its flights are noise: only the plumbing is tested there). The chain (measure, aggregate, choose, bar) is tested on synthetic flights.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from data import ngafid as ng
from data import phases as ph
from data import stats as st
from scripts import build_ngafid_cache as bc
from scripts import make_phase_plots as mp
from scripts import phase_rule2 as r2
from scripts import phase_rule3 as r3
from scripts import phase_whatif as pw

try:
    from tests.p2_round1 import ROUND1_TEXT, ROUND1_TH, round1_config
    from tests.p2_world import make_world
    from tests.test_p2_phases import build_profile
    from tests.test_p2_phases_rev2 import rev2
    from tests.test_p2_whatif import dropout_flight, local_flight
except ImportError:  # pragma: no cover
    from p2_round1 import ROUND1_TEXT, ROUND1_TH, round1_config
    from p2_world import make_world
    from test_p2_phases import build_profile
    from test_p2_phases_rev2 import rev2
    from test_p2_whatif import dropout_flight, local_flight

REPO = Path(__file__).resolve().parents[1]
NOLOG = lambda m="": None  # noqa: E731
BASE_TH = {**ROUND1_TH, "H_CRUISE_MIN_FT": 700, "CONFIRM_S": 15}  # the values that FB2.1 locked (DEC-19)
E, M, F, L, T, R, A = range(7)


def phase_array(*bands):
    return np.concatenate([np.full(n, p, dtype=np.int8) for p, n in bands])


def cands():
    return r3.make_candidates(BASE_TH)


def flags(flight, j):
    """[E, M, F, L, T, R, A] of a flight (alt, ias, vspd) for candidate j."""
    alt, ias, vs = flight
    return r3.measure_flight(alt, ias, vs, [c[1] for c in cands()])["cand"][j][:7]


# ------------------------------------------------------------------------------------------ R and A on hand-made arrays
def test_R_a_cruise_band_that_hides_a_change_of_400_ft_in_180_s():
    n = 600
    phase = phase_array((ph.TAXI, 60), (ph.CRUISE, n - 60))
    for delta, want in ((399.0, 0), (400.0, 1), (900.0, 1)):
        alt = np.full(n, 3000.0)
        alt[300:] += delta  # a step: the two points 180 s apart straddle it
        assert r3.extra_flags(phase, alt)[0] == want, delta
    alt = np.full(n, 3000.0)
    alt[300:] -= 400.0  # down is the same as up
    assert r3.extra_flags(phase, alt)[0] == 1
    # a slow drift of 399 ft in 180 s is not hidden; 400 ft in 180 s is
    for rate, want in ((399.0 / 180, 0), (400.0 / 180, 1)):
        assert r3.extra_flags(phase, 3000.0 + rate * np.arange(n))[0] == want


def test_R_the_two_points_must_lie_inside_the_cruise_band():
    n = 600
    alt = np.full(n, 3000.0)
    alt[:300] = 2000.0  # a big change at second 300; the cruise band starts at second 300: both points of any pair are inside or outside the band
    phase = phase_array((ph.TAXI, 300), (ph.CRUISE, 300))
    assert r3.extra_flags(phase, alt)[0] == 0
    # the band is exactly 180 s long: no pair fits (it needs more than 180 s); 181 s: one pair
    phase = phase_array((ph.TAXI, 100), (ph.CRUISE, 180), (ph.TAXI, 100))
    alt = np.full(380, 3000.0)
    alt[100 + 179 :] = 4000.0
    assert r3.extra_flags(phase, alt)[0] == 0
    phase = phase_array((ph.TAXI, 100), (ph.CRUISE, 181), (ph.TAXI, 100))
    alt = np.full(381, 3000.0)
    alt[100 + 180 :] = 4000.0
    assert r3.extra_flags(phase, alt)[0] == 1


def test_R_a_climb_or_a_descent_in_the_right_band_is_not_hidden():
    n = 600
    alt = 1000.0 + np.arange(n) * 5.0  # 300 ft/min
    for band in (ph.CLIMB, ph.DESCENT, ph.APPROACH_LANDING):
        assert r3.extra_flags(phase_array((ph.TAXI, 60), (band, n - 60)), alt)[0] == 0


def test_R_missing_altitudes_are_skipped_not_counted():
    n = 600
    phase = phase_array((ph.TAXI, 60), (ph.CRUISE, n - 60))
    alt = np.full(n, 3000.0)
    alt[100:400] = np.nan
    assert r3.extra_flags(phase, alt)[0] == 0
    assert r3.extra_flags(phase, np.full(n, np.nan))[0] == 0


def test_R_a_missing_value_does_not_hide_a_real_change():
    n = 600
    phase = phase_array((ph.TAXI, 60), (ph.CRUISE, n - 60))
    alt = np.full(n, 3000.0)
    alt[350:] += 500.0
    alt[100:110] = np.nan  # a hole elsewhere in the band
    assert r3.extra_flags(phase, alt)[0] == 1


def test_A_a_taxi_band_that_is_not_the_last_must_be_followed_by_takeoff():
    ok = phase_array((ph.TAXI, 50), (ph.TAKEOFF, 20), (ph.CLIMB, 80), (ph.APPROACH_LANDING, 30), (ph.TAXI, 40), (ph.TAKEOFF, 20), (ph.CLIMB, 50), (ph.TAXI, 40))
    assert r3.extra_flags(ok, np.zeros(len(ok)))[1] == 0
    for nxt in (ph.CLIMB, ph.CRUISE, ph.DESCENT, ph.APPROACH_LANDING):
        bad = phase_array((ph.TAXI, 50), (ph.TAKEOFF, 20), (ph.CLIMB, 80), (ph.CRUISE, 30), (ph.TAXI, 40), (nxt, 50))
        assert r3.extra_flags(bad, np.zeros(len(bad)))[1] == 1, nxt
    first_band = phase_array((ph.TAXI, 50), (ph.CRUISE, 100))  # the first band counts too
    assert r3.extra_flags(first_band, np.zeros(150))[1] == 1
    assert r3.extra_flags(phase_array((ph.TAXI, 50)), np.zeros(50))[1] == 0  # taxi only
    assert r3.extra_flags(phase_array((ph.CLIMB, 50), (ph.TAXI, 50)), np.zeros(100))[1] == 0  # the last band is not an exit


# ------------------------------------------------------------------------------------------ the flags on flights with a known story
def gentle_landing_flight(stop_h=0.0, seed=0):
    descent_s = int(round((3000 - stop_h) / 200.0 * 60))
    segs = [
        (120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0),
        (descent_s, 3000, stop_h, 90, 90, -200), (30, stop_h, stop_h, 65, 30, 0), (600, stop_h, stop_h, 0, 0, 0),
    ]
    return build_profile(segs, seed=seed)


ORDER = [(v, t) for v in r3.GRID_V for t in r3.GRID_TREND]


def cell(v, t):
    """Index of the candidate (VSPD_LEVEL_FPM v, TREND_S t) in make_candidates(): 0 is 'now'."""
    return 1 + ORDER.index((v, t))


def test_a_normal_local_flight_has_no_defect_except_the_lag_of_the_slowest_average():
    # The local flight climbs and descends at 700 and 500 ft/min after a long level cruise. The average V of VSpd needs time to reach the level
    # VSPD_LEVEL_FPM, and the cruise band keeps the first seconds of the next climb or descent: tau * ln(700 / (700 - level)) seconds.
    # At level 300 and tau 60 that is 34 s = 400 ft, which is the limit of R. At every other candidate it is under 400 ft. So R is the price of a slow average.
    fl = local_flight()
    for j in range(len(cands())):
        want = [0, 0, 0, 0, 0, 1, 0] if j == cell(300, 60) else [0, 0, 0, 0, 0, 0, 0]
        assert flags(fl, j) == want, j


def test_a_gentle_landing_is_an_end_error_now_and_not_with_revision_2():
    fl = gentle_landing_flight()
    assert flags(fl, 0)[E] == 1  # now: it stands still and the last band is not TAXI (the whole glide and the stand are CRUISE)
    assert flags(fl, 0)[R] == 1  # and the glide at -200 ft/min, 3000 ft in 15 minutes, is hidden in that CRUISE band
    assert flags(fl, cell(300, 1))[E] == 0 and flags(fl, cell(300, 1))[A] == 0  # revision 2, ground rule only: it ends in TAXI, and that is the last band


def test_a_landing_900_ft_above_the_first_field_is_an_end_error_now_and_not_with_revision_2():
    fl = gentle_landing_flight(stop_h=900.0)
    assert flags(fl, 0)[E] == 1
    assert flags(fl, cell(150, 30))[E] == 0


def test_a_gentle_glide_is_a_hidden_change_now_and_not_with_the_average():
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0), (600, 3000, 1000, 95, 95, -200), (300, 1000, 1000, 105, 105, 0)]
    fl = build_profile(segs, seed=1)
    assert flags(fl, 0)[R] == 1  # -200 ft/min never passes -300: CRUISE hides 2000 ft
    assert flags(fl, cell(300, 30))[R] == 1  # the average alone does not help: the level is still 300
    assert flags(fl, cell(150, 30))[R] == 0
    assert flags(fl, cell(200, 30))[R] == 1  # -200 is not below -200: still level at V 200
    assert flags(fl, cell(150, 60))[R] == 0


def test_an_ias_dropout_in_level_cruise_is_an_exit_without_takeoff_with_revision_2():
    alt, ias, vs = build_profile([(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (900, 3000, 3000, 105, 105, 0)], seed=2)
    ias = ias.copy()
    ias[700:790] = 0.0  # 90 s of IAS 0 in level cruise
    f = flags((alt, ias, vs), cell(300, 1))
    assert f[A] == 1 and f[T] == 0  # a TAXI band in level flight: no AltMSL move, so no trap; but it left TAXI without TAKEOFF
    assert flags((alt, ias, vs), 0)[A] == 0  # revision 1: the dropout is ignored (h is large), no TAXI band


def test_a_false_taxi_with_a_changing_altitude_is_a_trap():
    # A dead IAS (0 for 400 s) while the aircraft sinks gently at 250 ft/min: 1670 ft. |V| = 250 is level for VSPD_LEVEL_FPM 300 but not for 200 or 150.
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0), (400, 3000, 1333, 0, 0, -250), (300, 1333, 1333, 105, 105, 0)]
    fl = build_profile(segs, seed=4)
    f = flags(fl, cell(300, 1))
    assert f[T] == 1 and f[A] == 1  # a TAXI band in the air: AltMSL moves by more than 300 ft, and it ends in a flight phase, not in TAKEOFF
    assert flags(fl, cell(200, 1))[T] == 0 and flags(fl, cell(150, 1))[T] == 0  # a smaller level: the sink of 250 ft/min is not 'level'
    assert flags(fl, 0)[T] == 0 and flags(fl, 0)[A] == 0  # revision 1: h is large, so no TAXI in the air
    # with a vertical speed above the level the aircraft is never TAXI, whatever IAS says
    segs2 = segs[:4] + [(200, 3000, 1000, 0, 0, -600)] + segs[5:]
    p = ph.segment_phases(*build_profile(segs2, seed=4), cands()[cell(300, 1)][1])
    assert (p[707:907] != ph.TAXI).all()


def test_destination_offset_uses_the_median_of_the_last_minute_and_of_the_first_minute():
    n = 300
    alt = np.full(n, 1000.0)
    alt[0] = 5000.0  # an outlier at the very first second: the median of the first 60 s ignores it
    alt[-60:] = 1300.0
    alt[-20:] = 4000.0  # 20 high values in the last minute and the median is still 1300; the mean (2200) and the last 30 s (median 4000) are not
    assert r3.destination_offset(alt, alt, True, 60) == pytest.approx(300.0)
    assert r3.destination_offset(alt, alt, False, 60) is None
    assert r3.destination_offset(alt[:59], alt[:59], True, 60) is None
    assert r3.destination_offset(np.full(100, np.nan), np.full(100, np.nan), True, 60) is None
    assert r3.destination_offset(alt + 777.0, alt + 777.0, True, 60) == pytest.approx(300.0)  # only the difference counts
    low = alt.copy()
    low[-60:] = 400.0
    assert r3.destination_offset(low, low, True, 60) == pytest.approx(-600.0)  # below the first field: negative


def test_measure_flight_has_nine_numbers_for_each_candidate_and_plain_values():
    rec = r3.measure_flight(*local_flight(), [c[1] for c in cands()])
    assert len(rec["cand"]) == 10 and all(len(c) == 9 for c in rec["cand"])
    assert json.loads(json.dumps(rec)) == rec
    assert rec["stopped"] == 1 and isinstance(rec["dest_ft"], float) and abs(rec["dest_ft"]) < 30  # the local flight ends at the first field
    assert r3.measure_flight(*local_flight(land_alt=850.0 + 650.0), [c[1] for c in cands()])["dest_ft"] == pytest.approx(650.0, abs=30)
    alt, ias, vs = (np.full(500, 3000.0), np.full(500, 100.0), np.zeros(500))
    assert r3.measure_flight(alt, ias, vs, [c[1] for c in cands()])["dest_ft"] is None  # still flying at the end


def test_measure_flight_with_missing_values_and_short_flights():
    n = 30
    nan = np.full(n, np.nan)
    rec = r3.measure_flight(nan, nan, nan, [c[1] for c in cands()])
    assert rec["dest_ft"] is None and rec["rows"] == n
    rec = r3.measure_flight(np.zeros(0), np.zeros(0), np.zeros(0), [c[1] for c in cands()])
    assert rec["rows"] == 0 and len(rec["cand"]) == 10


def test_measure_flight_does_not_change_its_inputs():
    alt, ias, vs = (a.copy() for a in local_flight())
    alt[100:120] = np.nan
    before = [a.copy() for a in (alt, ias, vs)]
    r3.measure_flight(alt, ias, vs, [c[1] for c in cands()])
    for b, a in zip(before, (alt, ias, vs)):
        assert np.array_equal(b, a, equal_nan=True)


# ------------------------------------------------------------------------------------------ the candidates
def test_the_candidates_are_the_values_now_and_nine_cells_of_revision_2():
    cs = cands()
    assert len(cs) == 10
    lab0, cfg0 = cs[0]
    assert lab0["cand"] == "now" and cfg0.logic_rev == 1 and cfg0 == ph.PhaseConfig.from_thresholds(BASE_TH)
    cells = [(lab["VSPD_LEVEL_FPM"], lab["TREND_S"]) for lab, _ in cs[1:]]
    assert cells == [(v, t) for v in (150, 200, 300) for t in (1, 30, 60)]
    for lab, c in cs[1:]:
        assert c.logic_rev == 2 and c.ground_confirm_s == 30 and c.confirm_s == 15 and c.vspd_level_fpm == lab["VSPD_LEVEL_FPM"] and c.trend_s == lab["TREND_S"]
        assert (c.h_cruise_min_ft, c.h_takeoff_max_ft, c.ias_taxi_max_kt, c.field_window_s) == (700.0, 300.0, 40.0, 60)  # the other values do not move


def test_the_constants_of_the_rule_are_the_ones_written_in_the_header():
    doc = r3.__doc__
    for s in ("GROUND_CONFIRM_S 30", "{150, 200, 300}", "{1, 30, 60}", "400 ft or more within 180 s", "NEAR = 1 point", "MIN_GAIN = 2 points", "default_rng(3)"):
        assert s in doc, s
    assert (r3.GRID_V, r3.GRID_TREND, r3.REF, r3.GROUND_CONFIRM_S) == ([150, 200, 300], [1, 30, 60], (300, 1), 30)
    assert (r3.HIDDEN_WINDOW_S, r3.HIDDEN_DELTA_FT, r3.NEAR, r3.MIN_GAIN, r3.SAMPLE_SEED, r3.MIN_N) == (180, 400.0, 0.01, 0.02, 3, 300)
    assert r3.BAR == {"E_MAX": 0.01, "TA_MAX": 0.01, "D_GAIN_MIN": 0.05, "M_F_RISE_MAX": 0.02, "L_RISE_MAX": 0.005}
    for line in ("B1  E: at most 1.0 %", "B2  T or A: at most 1.0 %", "B3  D at least 5 points", "B4  M and F: each at most 2 points", "B5  L: at most 0.5 point"):
        assert line in doc, line


# ------------------------------------------------------------------------------------------ aggregate
def work_record(cand_rows, dest=None):
    return {"rows": 100, "stopped": 0, "dest_ft": dest, "cand": cand_rows}


def test_aggregate_counts_a_flight_with_two_defects_once_and_each_defect_once():
    labels = [{"cand": "now"}, {"cand": "rev2"}]
    work = {
        1: work_record([[1, 1, 0, 0, 0, 0, 0, 10, 2], [0, 0, 0, 0, 0, 0, 0, 12, 0]]),
        2: work_record([[0, 0, 0, 0, 0, 1, 0, 8, 1], [0, 0, 0, 0, 0, 1, 1, 9, 1]]),
        3: work_record([[0, 0, 0, 0, 0, 0, 0, 6, 0], [0, 0, 0, 0, 1, 0, 0, 6, 0]]),
    }
    rows = r3.aggregate(work, [1, 2, 3], labels)
    a, b = rows
    assert (a["bad"], a["E"], a["M"], a["R"], a["TA"]) == (2, 1, 1, 1, 0) and a["D"] == pytest.approx(2 / 3)
    assert (b["bad"], b["R"], b["A"], b["T"], b["TA"]) == (2, 1, 1, 1, 2) and b["bands_mean"] == pytest.approx(9.0) and b["slivers_mean"] == pytest.approx(1 / 3)
    only_a = {1: work_record([[0, 0, 0, 0, 0, 0, 1, 5, 0]]), 2: work_record([[0, 0, 0, 0, 1, 0, 0, 5, 0]]), 3: work_record([[0, 0, 0, 0, 0, 0, 0, 5, 0]])}
    r = r3.aggregate(only_a, [1, 2, 3], [{"cand": "x"}])[0]
    assert (r["bad"], r["A"], r["T"], r["TA"]) == (2, 1, 1, 2)  # a flight with nothing but an exit error is bad; so is one with nothing but a trap
    ta_one_flight = {1: work_record([[0, 0, 0, 0, 1, 0, 1, 5, 0]])}
    assert r3.aggregate(ta_one_flight, [1], [{"cand": "x"}])[0]["TA"] == 1  # a flight with T and A counts once
    assert r3.aggregate(work, [2], labels)[0]["n_flights"] == 1  # only the flights asked for


def test_aggregate_of_no_flights():
    assert r3.aggregate({}, [], [{"cand": "x"}])[0]["D"] == 0.0


# ------------------------------------------------------------------------------------------ choose3
def cell_rows(ds, **extra):
    """Nine rows for the grid, D given in the order of (v, t) = (150,1),(150,30),(150,60),(200,1) ... (300,60)."""
    out = []
    k = 0
    for v in r3.GRID_V:
        for t in r3.GRID_TREND:
            d = ds[k]
            out.append({"VSPD_LEVEL_FPM": v, "TREND_S": t, "n_flights": 1000, "bad": int(round(d * 1000)), "D": d, **extra})
            k += 1
    return out


def idx(v, t):
    return [(a, b) for a in r3.GRID_V for b in r3.GRID_TREND].index((v, t))


def test_choose3_takes_the_cell_that_is_clearly_better():
    ds = [0.20] * 9
    ds[idx(150, 30)] = 0.10
    ch = r3.choose3(cell_rows(ds))
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (150, 30)


def test_choose3_among_cells_within_1_point_takes_the_one_nearest_to_300_1():
    ds = [0.20] * 9
    ds[idx(150, 30)] = 0.10
    ds[idx(200, 30)] = 0.105  # within 1 point of the best: fewer changed values? both change two values; 200 is one step from 300, 150 is two
    ds[idx(300, 30)] = 0.108  # only the average changed: one value
    ch = r3.choose3(cell_rows(ds))
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (300, 30)


def test_choose3_exactly_1_point_from_the_best_is_within_and_a_hair_more_is_not():
    ds = [0.30] * 9
    ds[idx(150, 30)] = 0.10
    ds[idx(300, 30)] = 0.11  # exactly 1 point above the best: within
    assert (r3.choose3(cell_rows(ds))["VSPD_LEVEL_FPM"], r3.choose3(cell_rows(ds))["TREND_S"]) == (300, 30)
    ds[idx(300, 30)] = 0.1101
    ch = r3.choose3(cell_rows(ds))
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (150, 30)


def test_choose3_ties_go_to_the_fewest_steps_then_to_the_smaller_key():
    ds = [0.30] * 9
    ds[idx(150, 60)] = 0.10
    ds[idx(200, 30)] = 0.10  # two changed values each; steps: (150,60) = 2 + 2 = 4, (200,30) = 1 + 1 = 2
    ch = r3.choose3(cell_rows(ds))
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (200, 30)
    ds = [0.30] * 9
    ds[idx(200, 1)] = 0.10  # one changed value, one step
    ds[idx(300, 30)] = 0.10  # one changed value, one step
    ch = r3.choose3(cell_rows(ds))
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (200, 1)  # the smaller (VSPD_LEVEL_FPM, TREND_S)


def test_choose3_keeps_300_1_when_it_is_within_1_point_of_the_best():
    ds = [0.20] * 9
    ds[idx(150, 30)] = 0.10
    ds[idx(300, 1)] = 0.105
    ch = r3.choose3(cell_rows(ds))
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (300, 1) and "does not earn its place" in " ".join(ch["notes"])


def test_choose3_needs_a_gain_of_2_points_over_300_1():
    ds = [0.30] * 9
    ds[idx(300, 1)] = 0.119  # 300,1 is 1.9 points above the best
    ds[idx(150, 30)] = 0.10
    ch = r3.choose3(cell_rows(ds))
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (300, 1)  # the nearest cell within 1 point of the best is (150,30) with a gain of 1.9 < 2
    ds[idx(300, 1)] = 0.12  # exactly 2 points
    ch = r3.choose3(cell_rows(ds))
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (150, 30)


def test_choose3_needs_the_reference_cell():
    rows = [r for r in cell_rows([0.2] * 9) if (r["VSPD_LEVEL_FPM"], r["TREND_S"]) != (300, 1)]
    with pytest.raises(ValueError):
        r3.choose3(rows)


# ------------------------------------------------------------------------------------------ the bar
def row(n, **kw):
    base = {"E": 0, "M": 0, "F": 0, "L": 0, "T": 0, "R": 0, "A": 0, "TA": 0, "D": 0.0, "bad": 0, "n_flights": n}
    base.update(kw)
    return base


def test_the_bar_accepts_a_clear_improvement():
    now = row(600, E=60, M=60, F=20, L=1, D=0.30, bad=180)
    new = row(600, E=2, M=50, F=22, L=1, TA=1, D=0.20, bad=120)
    checks, verdict = r3.apply_bar(now, new, 600)
    assert verdict == "ACCEPT" and all(c["ok"] for c in checks) and [c["id"] for c in checks] == ["B1", "B2", "B3", "B4a", "B4b", "B5"]


@pytest.mark.parametrize(
    "bad_id,change,limit_ok",
    [
        ("B1", {"E": 6}, {"E": 6}),  # 1.0 % of 600 = 6
        ("B2", {"TA": 6}, {"TA": 6}),
        ("B3", {"D": 0.25}, {"D": 0.25}),  # now is 0.30: a gain of exactly 5 points
        ("B4a", {"M": 72}, {"M": 72}),  # now is 60: +12 of 600 = 2 points
        ("B4b", {"F": 32}, {"F": 32}),  # now is 20
        ("B5", {"L": 4}, {"L": 4}),  # now is 1: +3 of 600 = 0.5 point
    ],
)
def test_each_check_of_the_bar_fails_one_step_past_its_limit_and_holds_at_it(bad_id, change, limit_ok):
    now = row(600, E=60, M=60, F=20, L=1, D=0.30, bad=180)
    good = dict(E=0, M=50, F=20, L=1, TA=0, D=0.20)
    at_limit = {**good, **limit_ok}
    checks, verdict = r3.apply_bar(now, row(600, **at_limit), 600)
    assert next(c for c in checks if c["id"] == bad_id)["ok"] and verdict == "ACCEPT", (bad_id, [c for c in checks if not c["ok"]])
    step = {"E": 7, "TA": 7, "D": 0.2501, "M": 73, "F": 33, "L": 5}[next(iter(change))]
    over = {**good, next(iter(change)): step}
    checks, verdict = r3.apply_bar(now, row(600, **over), 600)
    assert not next(c for c in checks if c["id"] == bad_id)["ok"] and verdict == "REJECT"


def test_the_bar_rejects_a_sample_that_is_too_small():
    now, new = row(299, E=30, D=0.3), row(299, D=0.0)
    checks, verdict = r3.apply_bar(now, new, 299)
    assert verdict == "REJECT" and checks[0]["id"] == "N" and not checks[0]["ok"]
    assert r3.apply_bar(row(300, E=30, D=0.3), row(300, D=0.0), 300)[1] == "ACCEPT"


# ------------------------------------------------------------------------------------------ the offsets
def test_offset_summary_counts_where_the_flights_stop():
    work = {i: {"dest_ft": v} for i, v in enumerate([-500.0, -300.0, 0.0, 300.0, 301.0, 699.0, 700.0, 1500.0, None, None])}
    s = r3.offset_summary(work, list(work), 700.0)
    assert s["n_stopped_at_end"] == 8 and s["n_flights"] == 10
    assert (s["below_minus_300"], s["within_300"], s["above_300_below_cruise_min"], s["at_or_above_cruise_min"]) == (1, 3, 2, 2)
    assert s["median_ft"] == pytest.approx(np.median([-500, -300, 0, 300, 301, 699, 700, 1500]))
    assert r3.offset_summary({1: {"dest_ft": None}}, [1], 700.0) == {"n_stopped_at_end": 0}


# ------------------------------------------------------------------------------------------ the whole chain on flights with a story
def story_flights(seed=0, n_normal=30, n_gentle=12, n_high=6, n_glide=6):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_normal):
        fe = 850.0 + 200 * rng.integers(0, 3)
        a, i, v = local_flight()
        out.append((a + fe - 850.0 + rng.normal(0, 2, a.size), i + rng.normal(0, 0.5, i.size), v + rng.normal(0, 20, v.size)))
    for k in range(n_gentle):
        out.append(gentle_landing_flight(seed=int(rng.integers(0, 10_000))))
    for k in range(n_high):
        out.append(gentle_landing_flight(stop_h=float(rng.integers(750, 1500)), seed=int(rng.integers(0, 10_000))))
    for k in range(n_glide):
        segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0), (600, 3000, 1000, 95, 95, -200), (300, 1000, 1000, 105, 105, 0),
                (300, 1000, 0, 80, 65, -200), (30, 0, 0, 65, 30, 0), (300, 0, 0, 0, 0, 0)]
        out.append(build_profile(segs, seed=int(rng.integers(0, 10_000))))
    return out


def chain(flights, monkeypatch):
    monkeypatch.setattr(r3, "MIN_N", 10)
    cs = cands()
    cfgs = [c[1] for c in cs]
    work = {i: r3.measure_flight(*fl, cfgs) for i, fl in enumerate(flights)}
    rows = r3.aggregate(work, list(work), [c[0] for c in cs])
    chosen = r3.choose3(rows[1:])
    j = cell(chosen["VSPD_LEVEL_FPM"], chosen["TREND_S"])
    bar, verdict = r3.apply_bar(rows[0], rows[j], len(flights))
    return rows, chosen, bar, verdict


def test_the_chain_accepts_when_flights_end_without_taxi_and_glide_gently(monkeypatch):
    rows, chosen, bar, verdict = chain(story_flights(), monkeypatch)
    now = rows[0]
    assert now["E"] >= 15 and now["R"] >= 6  # the stories are visible in the numbers now
    assert (chosen["VSPD_LEVEL_FPM"], chosen["TREND_S"]) != (300, 1)  # the glides need the average
    assert verdict == "ACCEPT", [c for c in bar if not c["ok"]]
    j = cell(chosen["VSPD_LEVEL_FPM"], chosen["TREND_S"])
    assert rows[j]["E"] == 0 and rows[j]["D"] < now["D"] - 0.3


def test_the_chain_rejects_when_a_dead_ias_makes_taxi_bands_in_the_air(monkeypatch):
    flights = story_flights(n_normal=30, n_gentle=0, n_high=0, n_glide=0)
    spoiled = []  # a dead IAS for 90 s in the level cruise of the local flight (during the climb, |V| is large, so it would not be TAXI)
    for alt, ias, vs in flights:
        ias = ias.copy()
        ias[430:520] = 0.0  # 90 s in the level cruise of the local flight
        spoiled.append((alt, ias, vs))
    rows, chosen, bar, verdict = chain(spoiled, monkeypatch)
    assert verdict == "REJECT" and any(c["id"] == "B2" and not c["ok"] for c in bar)


# ------------------------------------------------------------------------------------------ fresh flights
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("rule3world")
    w = make_world(root / "w", n_parts=6, flights_per_part=8, n_extra=2, seed=35, length=(80, 200))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=lambda m: None,
    )
    return w


FIRST_N, SECOND_N = 24, 6  # the world has 36 DEV flights: 24 for Rule P (20 review + 4), 6 for Rule P2, 6 are left


def test_fresh_flights_are_dev_flights_that_neither_rule_p_nor_rule_p2_used(world):
    used_p = set(pw.sample_ids(world.dev, 20, FIRST_N))
    used_p2 = set(r2.fresh_ids(world.dev, 20, SECOND_N, first_n=FIRST_N))
    ids = r3.fresh_ids(world.dev, 20, 5, FIRST_N, SECOND_N)
    assert len(ids) == 5 == len(set(ids)) and ids == sorted(ids)
    assert set(ids) <= set(world.dev) and not set(ids) & used_p and not set(ids) & used_p2 and not set(ids) & set(world.holdout)
    assert len(used_p) == FIRST_N and len(used_p2) == SECOND_N
    assert r3.fresh_ids(list(reversed(world.dev)), 20, 5, FIRST_N, SECOND_N) == ids
    assert r3.fresh_ids(world.dev, 20, 5, FIRST_N, SECOND_N, seed=4) != ids or len(world.dev) - FIRST_N - SECOND_N <= 5
    assert len(r3.fresh_ids(world.dev, 20, 10_000, FIRST_N, SECOND_N)) == len(world.dev) - FIRST_N - SECOND_N
    assert r3.fresh_ids(world.dev, 20, 5, first_n=10_000) == []
    assert r3.fresh_ids(world.dev, 20, 0, FIRST_N, SECOND_N) == []


def test_fresh_flights_with_the_real_sizes_never_meet_the_samples_of_rule_p_and_rule_p2():
    dev = list(range(1000, 6000))
    used_p = set(pw.sample_ids(dev, 20, 600))
    used_p2 = set(r2.fresh_ids(dev, 20, 600))
    ids = r3.fresh_ids(dev, 20, 600)
    assert len(ids) == 600 and len(used_p) == 600 and len(used_p2) == 600
    assert not set(ids) & used_p and not set(ids) & used_p2 and not used_p & used_p2


# ------------------------------------------------------------------------------------------ the run on the fake world
def round2_config(tmp_path, name="cfg_round2.yaml"):
    """The values that FB2.1 locked (DEC-19): the file the rule runs on in real life."""
    text = ROUND1_TEXT.replace("round: 1", "round: 2").replace("source: PLAN 4.4", "source: DEC-19")
    text = text.replace("  CONFIRM_S: 10 ", "  CONFIRM_S: 15 ").replace("  H_CRUISE_MIN_FT: 1000", "  H_CRUISE_MIN_FT: 700")
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def do_run(w, tmp_path, n=5, **kw):
    args = dict(
        n=n, first_n=FIRST_N, second_n=SECOND_N, cache_dir=w.cache_dir, header_path=w.header_path, splits_path=w.splits_path, channels_path=w.channels_path,
        config_path=round2_config(tmp_path), constants_path=REPO / "configs/plan_constants.yaml", out_path=tmp_path / "rule3.json", work_path=tmp_path / "work.json", log=NOLOG,
    )
    args.update(kw)
    return r3.run(**args)


def test_round2_config_helper(tmp_path):
    th = yaml.safe_load(round2_config(tmp_path).read_text())["thresholds"]
    assert {k: th[k] for k in ph.THRESHOLD_KEYS} == BASE_TH


def test_run_opens_only_dev_flights_and_writes_the_table(world, tmp_path, monkeypatch):
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), real(self, mi))[1])
    out = do_run(world, tmp_path)
    ids, review = out["sample"]["ids"], out["sample"]["review_ids"]
    assert sorted(opened) == sorted(ids + review) and len(opened) == 5 + 20 and not set(opened) & set(world.holdout)
    assert len(out["table"]) == 10 and all(r["n_flights"] == 5 for r in out["table"])  # the review flights are not in the table
    assert [r.get("cand") for r in out["table"]] == ["now"] + ["rev2"] * 9
    assert out["base"] == BASE_TH and out["sample"]["seed"] == 3 and out["sample"]["rule_p_first_n"] == FIRST_N and out["sample"]["rule_p2_n"] == SECOND_N
    assert out["config_sha256"] == st.sha256_file(tmp_path / "cfg_round2.yaml")
    for key, path in (("phases_py_sha256", "data/phases.py"), ("script_sha256", "scripts/phase_rule3.py"), ("rule2_py_sha256", "scripts/phase_rule2.py")):
        assert out[key] == st.sha256_file(REPO / path)
    assert json.loads((tmp_path / "rule3.json").read_text()) == out
    assert [r["k"] for r in out["review_flights"]] == list(range(1, 21)) and review == mp.select_flights(world.dev, 20)
    assert out["verdict"] == "REJECT" and out["bar"][0]["id"] == "N"  # 5 flights are fewer than MIN_N
    assert (tmp_path / "work.json").is_file()


def test_run_changes_no_config_and_writes_no_decision_record(world, tmp_path):
    cfgp = round2_config(tmp_path)
    before = cfgp.read_text()
    do_run(world, tmp_path)
    assert cfgp.read_text() == before and not (tmp_path / "decisions.md").exists()


def test_the_table_rows_equal_an_independent_computation(world, tmp_path):
    out = do_run(world, tmp_path)
    c = world.channels
    cs = r3.make_candidates(BASE_TH)
    for j in (0, 4, 9):
        bad = 0
        e_sum = 0
        for mi in out["sample"]["ids"]:
            x = world.truth[mi]
            cols = [np.where(np.isfinite(x[:, c.index(n)]), x[:, c.index(n)], np.nan) for n in ("AltMSL", "IAS", "VSpd")]
            rec = r3.measure_flight(*cols, [cs[j][1]])["cand"][0]
            bad += int(any(rec[:7]))
            e_sum += rec[0]
        assert out["table"][j]["bad"] == bad and out["table"][j]["E"] == e_sum


def test_run_resumes_from_the_work_file_and_gives_the_same_result(world, tmp_path, monkeypatch):
    monkeypatch.setattr(r3, "SAVE_EVERY", 5)
    (tmp_path / "ref").mkdir()
    ref = do_run(world, tmp_path / "ref")
    real = ng.NgafidStore.load
    calls = {"n": 0}

    def flaky(self, mi):
        calls["n"] += 1
        if calls["n"] == 13:
            raise KeyboardInterrupt
        return real(self, mi)

    monkeypatch.setattr(ng.NgafidStore, "load", flaky)
    with pytest.raises(KeyboardInterrupt):
        do_run(world, tmp_path)
    monkeypatch.setattr(ng.NgafidStore, "load", real)
    opened = []
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), real(self, mi))[1])
    out = do_run(world, tmp_path)
    assert 0 < len(opened) < 25 and out["table"] == ref["table"] and out["review_flights"] == ref["review_flights"]


def test_a_work_file_after_a_change_of_the_script_the_machine_or_rule2_is_ignored(world, tmp_path, monkeypatch):
    real = st.sha256_file
    for needle in ("phase_rule3.py", "phases.py", "phase_rule2.py"):
        do_run(world, tmp_path)  # a work file made with the real files
        opened = []
        load = ng.NgafidStore.load
        monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), load(self, mi))[1])
        do_run(world, tmp_path)
        assert opened == [], needle  # nothing changed: nothing is measured again
        monkeypatch.setattr(st, "sha256_file", lambda p, needle=needle: "0" * 64 if Path(p).name == needle else real(p))
        do_run(world, tmp_path)
        assert len(opened) == 25, needle  # one of the three files changed: everything is measured again
        monkeypatch.undo()


def test_a_work_file_of_other_thresholds_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    other = round2_config(tmp_path, name="cfg_other.yaml")
    other.write_text(other.read_text().replace("H_TAKEOFF_MAX_FT: 300", "H_TAKEOFF_MAX_FT: 250"), encoding="utf-8")
    opened = []
    load = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), load(self, mi))[1])
    do_run(world, tmp_path, config_path=other)
    assert len(opened) == 25


def test_a_work_file_of_another_setup_or_a_damaged_one_is_ignored(world, tmp_path):
    do_run(world, tmp_path)
    w = json.loads((tmp_path / "work.json").read_text())
    for bad in ('{"schema": "other", "sig": "x", "flights": {}}', "not json", json.dumps({**w, "sig": "0" * 64}), json.dumps({**w, "schema": "phase_rule2_work/1"})):
        (tmp_path / "work.json").write_text(bad, encoding="utf-8")
        assert r3.load_work(tmp_path / "work.json", w["sig"]) == {}


def test_run_stops_if_a_holdout_flight_is_in_the_dev_list(world, tmp_path, monkeypatch):
    bad = tmp_path / "splits.json"
    d = json.loads(Path(world.splits_path).read_text())
    d["dev"] = list(d["dev"]) + [d["holdout"][0]]
    bad.write_text(json.dumps(d), encoding="utf-8")
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    with pytest.raises(Exception):
        do_run(world, tmp_path, splits_path=bad)
    assert opened == [] and not (tmp_path / "rule3.json").exists() and not (tmp_path / "work.json").exists()


def test_run_stops_at_a_holdout_flight_in_the_dev_list_even_if_the_sample_is_clean(world, tmp_path, monkeypatch):
    bad = tmp_path / "splits.json"
    d = json.loads(Path(world.splits_path).read_text())
    d["dev"] = list(d["dev"]) + [d["holdout"][0]]
    bad.write_text(json.dumps(d), encoding="utf-8")
    safe = [int(i) for i in world.dev]
    monkeypatch.setattr(r3, "fresh_ids", lambda dev, n_review, n, first_n=600, second_n=600, seed=3: safe[-3:])
    monkeypatch.setattr(mp, "select_flights", lambda dev, n: safe[:20])
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    with pytest.raises(r3.Stop, match="DEV list"):
        do_run(world, tmp_path, splits_path=bad)
    assert opened == []


def test_the_bar_and_the_review_list_use_the_row_of_the_chosen_cell(world, tmp_path, monkeypatch):
    real_agg = r3.aggregate
    monkeypatch.setattr(r3, "measure_flight", lambda alt, ias, vs, cfgs: {"rows": 10, "stopped": 0, "dest_ft": None, "cand": [[j, 0, 0, 0, 0, 0, 0, j, 0] for j in range(len(cfgs))]})
    monkeypatch.setattr(r3, "aggregate", lambda work, ids, labels: [{**row_, "id": j} for j, row_ in enumerate(real_agg(work, ids, labels))])
    monkeypatch.setattr(r3, "choose3", lambda cells: {"VSPD_LEVEL_FPM": 200, "TREND_S": 30, "notes": ["x"]})
    seen = {}
    monkeypatch.setattr(r3, "apply_bar", lambda now, new, n: (seen.update(now=now, new=new, n=n), ([{"id": "B1", "text": "x", "value": 0.0, "limit": 0.01, "ok": True}], "ACCEPT"))[1])
    out = do_run(world, tmp_path)
    j = cell(200, 30)
    assert seen["now"]["id"] == 0 and seen["new"]["id"] == j and seen["n"] == 5
    assert all(r["chosen"][0] == j and r["now"][0] == 0 for r in out["review_flights"])


def test_run_never_samples_a_holdout_flight_even_if_the_store_check_is_weak(world, tmp_path, monkeypatch):
    holdout_id = int(world.holdout[0])
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    monkeypatch.setattr(r3, "fresh_ids", lambda dev, n_review, n, first_n=600, second_n=600, seed=3: [holdout_id] + [int(i) for i in world.dev[:3]])
    with pytest.raises(r3.Stop, match="HOLDOUT"):
        do_run(world, tmp_path)
    assert opened == []


def test_run_stops_if_a_review_flight_is_in_the_fresh_sample(world, tmp_path, monkeypatch):
    review = mp.select_flights(world.dev, 20)
    monkeypatch.setattr(r3, "fresh_ids", lambda dev, n_review, n, first_n=600, second_n=600, seed=3: [review[0]] + [int(i) for i in world.dev[-3:] if int(i) not in review])
    with pytest.raises(r3.Stop, match="review flight"):
        do_run(world, tmp_path)


def test_run_stops_when_the_earlier_rules_used_all_the_flights(world, tmp_path):
    with pytest.raises(r3.Stop, match="no fresh"):
        do_run(world, tmp_path, first_n=10_000)
    assert not (tmp_path / "rule3.json").exists()


def test_run_needs_revision_1_in_the_config(world, tmp_path):
    cfgp = tmp_path / "cfg_rev2.yaml"
    cfgp.write_text(round2_config(tmp_path).read_text().replace("  CONFIRM_S: 15 ", "  LOGIC_REV: 2\n  GROUND_CONFIRM_S: 30\n  TREND_S: 30\n  CONFIRM_S: 15 "), encoding="utf-8")
    with pytest.raises(r3.Stop, match="revision 2 already"):
        do_run(world, tmp_path, config_path=cfgp)
    assert not (tmp_path / "rule3.json").exists()


def test_the_table_text_marks_the_values_now_and_the_choice(world, tmp_path):
    out = do_run(world, tmp_path)
    pick = (out["chosen"]["VSPD_LEVEL_FPM"], out["chosen"]["TREND_S"])
    text = r3.fmt_table(out["table"], pick)
    lines = text.splitlines()
    assert sum(1 for l in lines if l.startswith(" *")) == 1 and sum(1 for l in lines if l.startswith(" >")) == 1 and len(lines) == 1 + 10 + 1


def test_the_report_names_the_verdict_and_the_review_flights(world, tmp_path):
    lines = []
    do_run(world, tmp_path, log=lines.append)
    text = "\n".join(lines)
    assert "Verdict: REJECT. Nothing changes." in text and "The 20 review flights (shown, not used)" in text and "The bar (all must hold):" in text
    assert text.count("\n  ") > 20


def test_the_run_report_of_an_accepted_rule_names_the_cell(world, tmp_path, monkeypatch):
    monkeypatch.setattr(r3, "MIN_N", 1)
    monkeypatch.setattr(r3, "apply_bar", lambda now, new, n: ([{"id": "B1", "text": "x", "value": 0.0, "limit": 0.01, "ok": True}], "ACCEPT"))
    lines = []
    out = do_run(world, tmp_path, log=lines.append)
    assert out["verdict"] == "ACCEPT" and f"Verdict: ACCEPT with VSPD_LEVEL_FPM {out['chosen']['VSPD_LEVEL_FPM']} and TREND_S {out['chosen']['TREND_S']}." in "\n".join(lines)
