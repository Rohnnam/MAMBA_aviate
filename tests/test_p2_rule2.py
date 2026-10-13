"""FB2.1 and scripts/phase_rule2.py (Rule P2). Tests of the five defect types, the choice, the run (fresh DEV flights only, resumable),
and the apply step.

The defects are tested on flight profiles with a known story and on hand-made phase arrays. The run is tested on the fake NGAFID world
(its flights are noise: only the plumbing is tested there).
"""
from __future__ import annotations

import json
import re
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
from scripts import phase_whatif as pw

try:
    from tests.p2_round1 import ROUND1_TEXT, ROUND1_TH, round1_config
    from tests.p2_world import make_world
    from tests.test_p2_whatif import build, dropout_flight, local_flight, wobble_flight
except ImportError:  # pragma: no cover
    from p2_round1 import ROUND1_TEXT, ROUND1_TH, round1_config
    from p2_world import make_world
    from test_p2_whatif import build, dropout_flight, local_flight, wobble_flight

REPO = Path(__file__).resolve().parents[1]
NOLOG = lambda m="": None  # noqa: E731
BASE_TH = ROUND1_TH  # the tests are about round 1; the live file changes with FB2.1
P = ph


def cfg(**kw):
    return ph.PhaseConfig.from_thresholds({**BASE_TH, **kw})


def flags(flight, config):
    alt, ias, vs = flight
    return r2.measure_flight(alt, ias, vs, [config])["cand"][0]


def phase_array(*bands):
    """bands: (phase, seconds). Returns the phase array."""
    return np.concatenate([np.full(n, p, dtype=np.int8) for p, n in bands])


def call(phase, alt=None, ias=None, level=None, stopped=0):
    n = len(phase)
    alt = np.full(n, 850.0) if alt is None else alt
    ias = np.zeros(n) if ias is None else ias
    level = np.zeros(n, dtype=bool) if level is None else level
    return r2.cell_flags(phase, alt, ias, level, stopped)


E, M, F, L, T = range(5)


# ------------------------------------------------------------------------------------------ level flight
def test_longest_run():
    f = lambda s: r2.longest_run(np.array([c == "1" for c in s]))  # noqa: E731
    assert f("") == 0 and f("0000") == 0 and f("1") == 1 and f("1111") == 4 and f("0110111010") == 3 and f("1110111") == 3 and f("01") == 1 and f("10") == 1


def test_level_mask_edges_of_the_200_ft_limit():
    n = 400
    flat = np.full(n, 1000.0)
    assert r2.level_mask(flat).all() and r2.level_mask(flat).size == n
    step = flat.copy()
    step[200:] += 200.0  # a step of exactly 200 ft: the range is 200 ft, which is allowed
    assert r2.level_mask(step).all()
    step[200:] += 1.0  # 201 ft
    m = r2.level_mask(step)
    assert not m[200 - 60 : 200 + 60].any() and m[: 200 - 61].all() and m[200 + 60 :].all()  # the window reaches 60 s to each side


def test_level_mask_window_is_60_seconds_to_each_side_and_is_cut_at_the_ends():
    n = 300
    alt = np.full(n, 1000.0)
    alt[150] = 1300.0  # one spike
    m = r2.level_mask(alt)
    assert not m[90:211].any() and m[89] and m[211]  # 150 - 60 = 90 ... 150 + 60 = 210
    ramp = np.linspace(0, 100, 50)  # a record shorter than the window: the window is the whole record
    assert r2.level_mask(ramp).all()
    assert not r2.level_mask(np.linspace(0, 300, 50)).any()


def test_level_mask_with_missing_values():
    alt = np.full(300, 1000.0)
    alt[:100] = np.nan  # leading values are missing (they cannot be forward-filled)
    m = r2.level_mask(alt)
    assert m[40:].all() and not m[:40].any()  # a window that holds only missing values (t + 60 s is still before the 100th value) is not level
    assert not r2.level_mask(np.full(50, np.nan)).any()
    assert r2.level_mask(np.zeros(0)).size == 0
    alt2 = np.full(300, 1000.0)
    alt2[50:80] = np.nan  # a gap inside a window is ignored
    assert r2.level_mask(alt2).all()


def test_level_mask_does_not_change_its_input():
    alt = np.linspace(0, 1000, 500)
    before = alt.copy()
    r2.level_mask(alt)
    assert np.array_equal(alt, before)


# ------------------------------------------------------------------------------------------ the five defects, on hand-made arrays
def test_a_normal_local_flight_has_no_defect_at_the_current_values():
    rec = flags(local_flight(), cfg())
    assert rec[:5] == [0, 0, 0, 0, 0] and rec[5] >= 6 and rec[6] == 0


def test_E_a_stopped_aircraft_must_end_in_taxi():
    ending = phase_array((P.TAXI, 100), (P.TAKEOFF, 30), (P.CLIMB, 100), (P.APPROACH_LANDING, 50))
    assert call(ending, stopped=1)[E] == 1  # stands still, the last band is APPROACH_LANDING
    assert call(ending, stopped=0)[E] == 0  # still flying at the end of the record: not an end error
    taxi_end = phase_array((P.TAXI, 100), (P.TAKEOFF, 30), (P.CLIMB, 100), (P.APPROACH_LANDING, 50), (P.TAXI, 30))
    assert call(taxi_end, stopped=1)[E] == 0
    assert call(phase_array((P.TAXI, 50)), stopped=1)[E] == 0


def test_E_landing_at_a_higher_airport_is_an_end_error_until_h_taxi_max_is_large():
    fl = local_flight(land_alt=850.0 + 650.0)
    assert flags(fl, cfg())[E] == 1 and flags(fl, cfg(H_TAXI_MAX_FT=300))[E] == 1 and flags(fl, cfg(H_TAXI_MAX_FT=700))[E] == 0


def test_M_120_s_of_level_flight_in_one_piece_inside_a_climb_descent_or_approach_band():
    n = 400
    for band in (P.CLIMB, P.DESCENT, P.APPROACH_LANDING):
        ph_arr = phase_array((P.TAXI, 60), (band, n - 60))
        for k, want in ((119, 0), (120, 1), (200, 1)):
            level = np.zeros(n, dtype=bool)
            level[100 : 100 + k] = True
            assert call(ph_arr, level=level)[M] == want, (band, k)
    for band in (P.TAXI, P.TAKEOFF, P.CRUISE):  # level flight is right in these bands
        level = np.zeros(n, dtype=bool)
        level[100:300] = True
        assert call(phase_array((P.TAXI, 60), (band, n - 60)), level=level)[M] == 0, band


def test_M_two_short_pieces_do_not_add_up():
    n = 400
    level = np.zeros(n, dtype=bool)
    level[100:200] = True
    level[210:300] = True  # 100 s and 90 s, a gap of 10 s between
    assert call(phase_array((P.TAXI, 60), (P.CLIMB, n - 60)), level=level)[M] == 0


def test_M_the_level_piece_must_lie_inside_one_band():
    n = 400
    level = np.zeros(n, dtype=bool)
    level[100:300] = True
    split = phase_array((P.TAXI, 60), (P.CLIMB, 90), (P.DESCENT, n - 150))  # 40 s in CLIMB, 160 s in DESCENT
    assert call(split, level=level)[M] == 1
    split = phase_array((P.TAXI, 60), (P.CLIMB, 90), (P.CRUISE, 40), (P.DESCENT, n - 190))
    assert call(split, level=level)[M] == 0


def level_leg_flight(leg_alt_agl, leg_s=400):
    """Climbs to leg_alt_agl, flies level for leg_s seconds, descends and lands."""
    f = 850.0
    return build(
        [
            (90, f, f, 0, 0),
            (25, f, f, 0, 62),
            (int(leg_alt_agl / 12.5), f, f + leg_alt_agl, 75, 75),  # 750 ft/min
            (leg_s, f + leg_alt_agl, f + leg_alt_agl, 90, 90),
            (int(leg_alt_agl / 8.0), f + leg_alt_agl, f, 80, 60),
            (120, f, f, 0, 0),
        ]
    )


def test_M_a_long_level_leg_below_h_cruise_min_is_a_defect_unless_h_cruise_min_is_lower():
    fl = level_leg_flight(700.0)
    assert flags(fl, cfg())[M] == 1  # 700 ft above the field is below H_CRUISE_MIN_FT 1000: the climb band goes on
    assert flags(fl, cfg(H_CRUISE_MIN_FT=700))[M] == 0 and flags(fl, cfg(H_CRUISE_MIN_FT=500))[M] == 0
    assert flags(level_leg_flight(1500.0), cfg())[M] == 0


def test_M_a_short_level_leg_is_not_a_defect():
    # the level mask needs a window of 121 s with a range of 200 ft or less; a 60 s leg between steep slopes never gives 120 s in one piece
    assert flags(level_leg_flight(700.0, leg_s=60), cfg())[M] == 0


def bands_of(lengths, sep=None):
    """A flight that climbs for 200 s, then has one short-or-long band for each length (CRUISE and DESCENT alternate), then climbs on.
    With `sep`, a CLIMB band of that many seconds lies between the bands."""
    parts = [(P.TAXI, 60), (P.TAKEOFF, 30), (P.CLIMB, 200)]
    for i, n in enumerate(lengths):
        parts.append((P.CRUISE if i % 2 == 0 else P.DESCENT, n))
        if sep and i < len(lengths) - 1:
            parts.append((P.CLIMB, sep))
    parts.append((P.CLIMB, 500))
    return phase_array(*parts)


def test_F_eight_short_bands_within_300_s():
    assert call(bands_of([25] * 8))[F] == 1 and call(bands_of([25] * 7))[F] == 0
    assert call(bands_of([25] * 7 + [59]))[F] == 1  # 59 s is short
    assert call(bands_of([25] * 7 + [60]))[F] == 0  # 60 s is not short (under 60 s): only 7 short bands
    assert call(bands_of([25] * 7 + [200]))[F] == 0


def test_F_the_8_short_bands_must_start_within_300_s():
    assert call(bands_of([42] * 6 + [48, 30]))[F] == 1  # the 8th band starts exactly 300 s after the 1st
    assert call(bands_of([42] * 6 + [49, 30]))[F] == 0  # 301 s
    assert call(bands_of([25] * 8, sep=100))[F] == 0  # 125 s from start to start: 875 s for 8 bands
    assert call(bands_of([25] * 8, sep=15))[F] == 1  # the CLIMB bands in between are short too, and the window is 300 s: 7 * 40 = 280 s


def test_F_eight_in_a_row_somewhere_in_the_flight_is_enough():
    # 5 short bands, a long stretch, then 8 short bands
    parts = [(P.TAXI, 60), (P.TAKEOFF, 30), (P.CLIMB, 200)]
    parts += [(P.CRUISE if i % 2 == 0 else P.DESCENT, 25) for i in range(5)] + [(P.CLIMB, 400)]
    parts += [(P.CRUISE if i % 2 == 0 else P.DESCENT, 25) for i in range(8)] + [(P.CLIMB, 300)]
    assert call(phase_array(*parts))[F] == 1


def test_F_taxi_and_takeoff_bands_are_not_counted():
    parts = []
    for _ in range(10):
        parts += [(P.TAXI, 10), (P.TAKEOFF, 10)]
    parts += [(P.CLIMB, 100)]
    assert call(phase_array(*parts))[F] == 0


def test_F_a_wobbling_cruise_has_the_defect_and_a_longer_confirm_time_removes_it():
    fl = wobble_flight()
    assert flags(fl, cfg(CONFIRM_S=10))[F] == 1
    assert flags(fl, cfg(CONFIRM_S=20))[F] == 0


def test_L_a_taxi_band_with_15_s_at_60_kt_is_late():
    n = 200
    taxi = np.full(n, P.TAXI, dtype=np.int8)

    def late(k, kt=70.0, start=50):
        ias = np.zeros(n)
        ias[start : start + k] = kt
        return call(taxi, ias=ias)[L]

    assert late(14) == 0 and late(15) == 1
    assert late(40, kt=59.9) == 0 and late(40, kt=60.0) == 1
    assert call(taxi, ias=np.where(np.arange(n) < 100, np.nan, 0.0))[L] == 0  # missing values are not fast


def test_L_is_counted_per_band_not_over_the_flight():
    n = 200
    ias = np.zeros(n)
    ias[20:30] = 70.0
    ias[70:80] = 70.0  # 10 s of speed in each of two TAXI bands (a touch and go): 20 s in all, 10 s in each
    two = phase_array((P.TAXI, 40), (P.TAKEOFF, 20), (P.TAXI, 40), (P.TAKEOFF, 20), (P.CLIMB, 80))
    assert call(two, ias=ias)[L] == 0
    assert pw.candidate_measures(two, np.full(n, 850.0), ias)[3] == 1  # Rule P counted the seconds of all TAXI bands together
    ias[20:35] = 70.0  # 15 s in one band
    assert call(two, ias=ias)[L] == 1


def test_L_speed_outside_taxi_bands_is_not_counted():
    n = 200
    ias = np.full(n, 90.0)
    assert call(phase_array((P.TAXI, 10), (P.TAKEOFF, 30), (P.CLIMB, n - 40)), ias=ias)[L] == 0


def test_L_a_long_confirm_time_labels_the_takeoff_too_late():
    fl = local_flight()
    assert flags(fl, cfg(CONFIRM_S=10))[L] == 0 and flags(fl, cfg(CONFIRM_S=15))[L] == 0
    assert flags(fl, cfg(CONFIRM_S=25))[L] == 1


def test_T_a_false_taxi_in_the_air_needs_a_large_h_taxi_max():
    fl = dropout_flight()
    assert flags(fl, cfg())[T] == 0  # h is 400 to 500 ft at the drop-out
    assert flags(fl, cfg(H_TAXI_MAX_FT=300))[T] == 0
    assert flags(fl, cfg(H_TAXI_MAX_FT=700))[T] == 1


def test_T_ignores_the_first_band_and_small_moves():
    n = 400
    ias = np.zeros(n)
    climbing = np.linspace(850.0, 1550.0, n)  # 700 ft
    assert call(np.full(n, P.TAXI, dtype=np.int8), alt=climbing, ias=ias)[T] == 0  # the first band is the start phase
    later = phase_array((P.TAXI, 50), (P.TAKEOFF, 20), (P.APPROACH_LANDING, 30), (P.TAXI, n - 100))
    assert call(later, alt=climbing, ias=ias)[T] == 1
    small = np.concatenate([np.full(100, 850.0), np.linspace(850.0, 1150.0, n - 100)])  # exactly 300 ft: not more than 300
    assert call(later, alt=small, ias=ias)[T] == 0
    with_nan = climbing.copy()
    with_nan[100:] = np.nan
    assert call(later, alt=with_nan, ias=ias)[T] == 0


def test_one_flight_can_have_two_defects_at_once():
    ph_arr = phase_array((P.TAXI, 50), (P.TAKEOFF, 20), (P.APPROACH_LANDING, 30), (P.TAXI, 60))
    rec = call(ph_arr, alt=np.concatenate([np.full(100, 850.0), np.linspace(850.0, 1300.0, 60)]), ias=np.full(160, 70.0), stopped=0)
    assert len(rec) == 7 and rec[T] == 1 and rec[L] == 1 and rec[E] == 0 and rec[M] == 0 and rec[F] == 0
    assert rec[5] == 4  # the number of bands


def test_measure_flight_does_not_change_its_inputs_and_handles_missing_values():
    alt, ias, vs = local_flight()
    alt, ias, vs = alt.copy(), ias.copy(), vs.copy()
    alt[100:110] = np.nan
    ias[:5] = np.nan
    vs[300:320] = np.nan
    before = [a.copy() for a in (alt, ias, vs)]
    rec = r2.measure_flight(alt, ias, vs, [cfg(), cfg(CONFIRM_S=20)])
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip((alt, ias, vs), before))
    assert len(rec["cand"]) == 2 and rec["rows"] == len(alt) and all(len(c) == 7 for c in rec["cand"])
    allnan = r2.measure_flight(np.full(300, np.nan), np.full(300, np.nan), np.full(300, np.nan), [cfg()])
    assert allnan["cand"][0][:5] == [0, 0, 0, 0, 0] and allnan["cand"][0][5] == 1 and allnan["stopped"] == 0


def test_the_record_is_json_serialisable_and_has_plain_numbers():
    rec = r2.measure_flight(*local_flight(), [cfg()])
    assert json.loads(json.dumps(rec)) == rec


# ------------------------------------------------------------------------------------------ aggregate
def test_aggregate_counts_a_flight_with_two_defects_once_and_each_defect_once():
    work = {
        0: {"rows": 100, "stopped": 1, "cand": [[1, 1, 0, 0, 0, 5, 1]]},  # two defects
        1: {"rows": 100, "stopped": 1, "cand": [[0, 0, 0, 0, 0, 7, 3]]},  # none
        2: {"rows": 100, "stopped": 0, "cand": [[0, 0, 1, 0, 0, 9, 5]]},
        3: {"rows": 100, "stopped": 0, "cand": [[0, 0, 0, 1, 1, 3, 0]]},  # two defects
        99: {"rows": 100, "stopped": 0, "cand": [[1, 1, 1, 1, 1, 1, 1]]},  # not in ids: not counted
    }
    (r,) = r2.aggregate(work, [0, 1, 2, 3], [(10, 100, 1000)])
    assert (r["n_flights"], r["bad"], r["D"]) == (4, 3, 0.75)
    assert (r["E"], r["M"], r["F"], r["L"], r["T"]) == (1, 1, 1, 1, 1)
    assert r["bands_mean"] == pytest.approx(6.0) and r["slivers_mean"] == pytest.approx(2.25)
    assert (r["CONFIRM_S"], r["H_TAXI_MAX_FT"], r["H_CRUISE_MIN_FT"]) == (10, 100, 1000)


def test_aggregate_takes_each_candidate_from_its_own_column():
    work = {0: {"rows": 10, "stopped": 0, "cand": [[0, 0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 1, 0]]}}
    a, b = r2.aggregate(work, [0], [(10, 100, 1000), (15, 100, 1000)])
    assert (a["bad"], b["bad"]) == (0, 1)


# ------------------------------------------------------------------------------------------ Rule P2
def row2(c, ht, hc, bad, n=1000):
    return {
        "CONFIRM_S": c, "H_TAXI_MAX_FT": ht, "H_CRUISE_MIN_FT": hc, "n_flights": n, "bad": bad, "D": bad / n,
        "E": 0, "M": 0, "F": 0, "L": 0, "T": 0, "bands_mean": 5.0, "slivers_mean": 1.0,
    }


CS, HTS, HCS = (10, 15, 20), (100, 300, 700), (500, 1000)


def table2(fn):
    return [row2(c, ht, hc, fn(c, ht, hc)) for c in CS for ht in HTS for hc in HCS]


def test_choose2_takes_the_best_candidate_when_it_is_clearly_better():
    rows = table2(lambda c, ht, hc: 400 if (c, ht, hc) == (15, 100, 500) else 500)
    ch = r2.choose2(rows, (10, 100, 1000))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"], ch["H_CRUISE_MIN_FT"]) == (15, 100, 500) and ch["changed"] == ["CONFIRM_S", "H_CRUISE_MIN_FT"]
    assert "CONFIRM_S 10 -> 15" in ch["notes"][0] and "H_CRUISE_MIN_FT 1000 -> 500" in ch["notes"][0] and "500 of 1000 (50.0%) -> 400 of 1000 (40.0%)" in ch["notes"][0]


def test_choose2_among_candidates_within_1_point_takes_the_one_that_changes_fewest_values():
    def bad(c, ht, hc):
        return {(20, 700, 500): 300, (15, 100, 1000): 309, (20, 300, 500): 305}.get((c, ht, hc), 500)

    ch = r2.choose2(table2(bad), (10, 100, 1000))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"], ch["H_CRUISE_MIN_FT"]) == (15, 100, 1000)  # 30.9 % is within 1 point of 30.0 %, one value changes


def test_choose2_exactly_1_point_from_the_best_is_within_and_a_hair_more_is_not():
    def bad(extra):
        return lambda c, ht, hc: {(20, 700, 500): 300, (15, 100, 1000): 300 + extra}.get((c, ht, hc), 500)

    assert r2.choose2(table2(bad(10)), (10, 100, 1000))["CONFIRM_S"] == 15  # exactly 1 point
    # 6.0 % and 7.0 %: in floating point 0.06 + 0.01 is a hair under 0.07
    rows = table2(lambda c, ht, hc: {(20, 700, 500): 60, (15, 100, 1000): 70}.get((c, ht, hc), 500))
    assert r2.choose2(rows, (10, 100, 1000))["CONFIRM_S"] == 15
    assert r2.choose2(table2(bad(11)), (10, 100, 1000))["CONFIRM_S"] == 20  # 1.1 points: not within


def test_choose2_ties_in_the_number_of_changes_go_to_the_fewest_grid_steps_then_to_the_smaller_key():
    def bad(c, ht, hc):
        return 300 if (c, ht, hc) in {(20, 100, 1000), (15, 100, 1000), (10, 100, 500), (10, 300, 1000)} else 500

    ch = r2.choose2(table2(bad), (10, 100, 1000))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"], ch["H_CRUISE_MIN_FT"]) == (10, 100, 500)  # one change each; 1 step for 15, 1 for 500, 1 for 300; key order decides
    ch = r2.choose2(table2(lambda c, ht, hc: 300 if (c, ht, hc) in {(20, 100, 1000), (15, 100, 1000)} else 500), (10, 100, 1000))
    assert ch["CONFIRM_S"] == 15  # 15 is one step away, 20 is two
    ch = r2.choose2(table2(lambda c, ht, hc: 300 if (c, ht, hc) in {(15, 700, 1000), (20, 300, 500)} else 500), (10, 100, 1000))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"], ch["H_CRUISE_MIN_FT"]) == (15, 700, 1000) and ch["changed"] == ["CONFIRM_S", "H_TAXI_MAX_FT"]  # 2 changes beat 3


def test_choose2_prefers_fewer_changed_values_over_fewer_steps():
    # (20, 100, 1000): one value changed, two steps.  (15, 300, 1000): two values changed, two steps.  (10, 700, 1000): one value, two steps.
    for good in ({(20, 100, 1000), (15, 300, 1000)}, {(10, 700, 1000), (15, 300, 1000)}):
        ch = r2.choose2(table2(lambda c, ht, hc: 300 if (c, ht, hc) in good else 500), (10, 100, 1000))
        assert len(ch["changed"]) == 1 and ch["CONFIRM_S"] != 15, good
    # one changed value that is 2 steps away beats two changed values that are 1 step each
    ch = r2.choose2(table2(lambda c, ht, hc: 300 if (c, ht, hc) in {(20, 100, 1000), (15, 300, 500)} else 500), (10, 100, 1000))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"], ch["H_CRUISE_MIN_FT"]) == (20, 100, 1000)


def test_choose2_counts_steps_on_the_grid_not_the_size_of_the_values():
    # H_TAXI 100 -> 700 is two steps and CONFIRM_S 10 -> 15 one step, although 600 ft is a bigger number than 5 s
    ch = r2.choose2(table2(lambda c, ht, hc: 300 if (c, ht, hc) in {(15, 100, 1000), (10, 700, 1000)} else 500), (10, 100, 1000))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"]) == (15, 100)


def test_choose2_keeps_the_values_when_they_are_within_1_point_of_the_best():
    rows = table2(lambda c, ht, hc: 295 if (c, ht, hc) == (20, 700, 500) else (300 if (c, ht, hc) == (10, 100, 1000) else 500))
    ch = r2.choose2(rows, (10, 100, 1000))
    assert ch["changed"] == [] and (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"], ch["H_CRUISE_MIN_FT"]) == (10, 100, 1000)
    assert ch["notes"][0].startswith("No change") and "within 1 point" in ch["notes"][0]


def test_choose2_needs_a_gain_of_2_points_over_the_values_now():
    def bad(now, best, near):
        return lambda c, ht, hc: {(10, 100, 1000): now, (20, 700, 500): best, (15, 100, 1000): near}.get((c, ht, hc), now + 100)

    # now 30.0 %, best 28.4 % (1.6 points better), the nearest candidate within 1 point of the best is 29.0 %: gain 1 point, not enough
    ch = r2.choose2(table2(bad(300, 284, 290)), (10, 100, 1000))
    assert ch["changed"] == [] and "less than 2 points" in ch["notes"][0]
    # now 30.0 %, near 28.0 %, best 27.5 %: gain exactly 2 points
    ch = r2.choose2(table2(bad(300, 275, 280)), (10, 100, 1000))
    assert ch["changed"] == ["CONFIRM_S"] and ch["CONFIRM_S"] == 15
    # near 28.1 %: gain 1.9 points
    ch = r2.choose2(table2(bad(300, 276, 281)), (10, 100, 1000))
    assert ch["changed"] == []


def test_choose2_when_nothing_helps_keeps_the_values():
    ch = r2.choose2(table2(lambda c, ht, hc: 400), (10, 100, 1000))
    assert ch["changed"] == [] and len(ch["notes"]) == 1


def test_choose2_needs_the_current_values_in_the_table():
    with pytest.raises(ValueError, match="not in the table"):
        r2.choose2(table2(lambda c, ht, hc: 400), (12, 100, 1000))


def test_choose2_from_a_base_in_the_middle_of_the_grid():
    rows = table2(lambda c, ht, hc: 200 if (c, ht, hc) == (10, 100, 500) else 500)
    ch = r2.choose2(rows, (15, 300, 1000))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"], ch["H_CRUISE_MIN_FT"]) == (10, 100, 500) and len(ch["changed"]) == 3


def test_the_default_grid_has_36_candidates_and_the_values_of_round_1():
    n = 1
    for k in r2.KEYS:
        n *= len(r2.GRID[k])
    assert n == 36
    assert BASE_TH["CONFIRM_S"] in r2.GRID["CONFIRM_S"] and BASE_TH["H_TAXI_MAX_FT"] in r2.GRID["H_TAXI_MAX_FT"] and BASE_TH["H_CRUISE_MIN_FT"] in r2.GRID["H_CRUISE_MIN_FT"]
    assert min(r2.GRID["H_CRUISE_MIN_FT"]) >= BASE_TH["H_TAKEOFF_MAX_FT"]


def test_the_table_text_marks_the_values_now_and_the_choice():
    rows = table2(lambda c, ht, hc: 400 if (c, ht, hc) == (15, 100, 500) else 500)
    ch = r2.choose2(rows, (10, 100, 1000))
    text = r2.fmt_table(rows, (10, 100, 1000), ch)
    lines = text.splitlines()
    assert sum(1 for l in lines if l.startswith(" *")) == 1 and sum(1 for l in lines if l.startswith(" >")) == 1
    assert len(lines) == 1 + len(rows) + 1


# ------------------------------------------------------------------------------------------ the run on a fake world
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("rule2world")
    w = make_world(root / "w", n_parts=6, flights_per_part=8, n_extra=2, seed=33, length=(80, 200))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=lambda m: None,
    )
    return w


FIRST_N = 25  # the world has 36 DEV flights: 20 review + 5 more are left out, 11 are fresh


def do_run(w, tmp_path, n=10, **kw):
    args = dict(
        n=n, first_n=FIRST_N, cache_dir=w.cache_dir, header_path=w.header_path, splits_path=w.splits_path, channels_path=w.channels_path,
        config_path=round1_config(tmp_path, name="cfg_round1.yaml"), constants_path=REPO / "configs/plan_constants.yaml",
        out_path=tmp_path / "rule2.json", work_path=tmp_path / "work.json", log=NOLOG,
    )
    args.update(kw)
    return r2.run(**args)


def test_fresh_flights_are_dev_flights_that_rule_p_did_not_use(world):
    used = set(pw.sample_ids(world.dev, 20, FIRST_N))
    review = set(mp.select_flights(world.dev, 20))
    ids = r2.fresh_ids(world.dev, 20, 10, FIRST_N)
    assert len(ids) == 10 == len(set(ids)) and ids == sorted(ids)
    assert set(ids) <= set(world.dev) and not set(ids) & used and not set(ids) & review and not set(ids) & set(world.holdout)
    assert r2.fresh_ids(list(reversed(world.dev)), 20, 10, FIRST_N) == ids  # the order of the input does not matter
    assert r2.fresh_ids(world.dev, 20, 10, FIRST_N, seed=3) != ids
    assert len(r2.fresh_ids(world.dev, 20, 10_000, FIRST_N)) == len(world.dev) - FIRST_N  # more than there are: all that are left
    assert r2.fresh_ids(world.dev, 20, 10, first_n=10_000) == []  # Rule P used all of them
    assert r2.fresh_ids(world.dev, 20, 0, FIRST_N) == []


def test_fresh_flights_with_the_real_sizes_never_meet_the_sample_of_rule_p():
    dev = list(range(1000, 6000))
    used = set(pw.sample_ids(dev, 20, 600))
    ids = r2.fresh_ids(dev, 20, 600)
    assert len(ids) == 600 and not set(ids) & used and len(used) == 600


def test_run_opens_only_dev_flights_and_writes_the_table(world, tmp_path, monkeypatch):
    opened = []
    real = ng.NgafidStore.load

    def spy(self, mi):
        opened.append(int(mi))
        return real(self, mi)

    monkeypatch.setattr(ng.NgafidStore, "load", spy)
    out = do_run(world, tmp_path)
    ids, review = out["sample"]["ids"], out["sample"]["review_ids"]
    assert sorted(opened) == sorted(ids + review) and len(opened) == 10 + 20 and not set(opened) & set(world.holdout)
    assert len(out["table"]) == 36 and all(r["n_flights"] == 10 for r in out["table"])  # the review flights are not in the table
    assert out["base"] == {"CONFIRM_S": 10, "H_TAXI_MAX_FT": 100, "H_CRUISE_MIN_FT": 1000}
    assert out["config_sha256"] == st.sha256_file(tmp_path / "cfg_round1.yaml")
    assert out["phases_py_sha256"] == st.sha256_file(REPO / "data/phases.py") and out["script_sha256"] == st.sha256_file(REPO / "scripts/phase_rule2.py")
    assert json.loads((tmp_path / "rule2.json").read_text()) == out
    assert [r["k"] for r in out["review_flights"]] == list(range(1, 21)) and review == mp.select_flights(world.dev, 20)
    assert out["sample"]["seed"] == 2 and out["sample"]["rule_p_first_n"] == FIRST_N and out["constants"]["LEVEL_MIN_S"] == 120
    assert (tmp_path / "work.json").is_file()


def test_run_changes_no_config_and_no_decision_record(world, tmp_path):
    cfgp = round1_config(tmp_path, name="cfg_round1.yaml")
    before = cfgp.read_text()
    do_run(world, tmp_path)
    assert cfgp.read_text() == before and not (tmp_path / "decisions.md").exists()


def test_the_table_rows_equal_an_independent_computation(world, tmp_path):
    out = do_run(world, tmp_path)
    c = world.channels
    cfg1 = cfg()
    row = next(r for r in out["table"] if (r["CONFIRM_S"], r["H_TAXI_MAX_FT"], r["H_CRUISE_MIN_FT"]) == (10, 100, 1000))
    bad = 0
    for mi in out["sample"]["ids"]:
        x = world.truth[mi]
        cols = [np.where(np.isfinite(x[:, c.index(n)]), x[:, c.index(n)], np.nan) for n in ("AltMSL", "IAS", "VSpd")]
        rec = r2.measure_flight(*cols, [cfg1])["cand"][0]
        bad += int(any(rec[:5]))
    assert row["bad"] == bad and row["n_flights"] == 10


def test_run_resumes_from_the_work_file_and_gives_the_same_result(world, tmp_path, monkeypatch):
    monkeypatch.setattr(r2, "SAVE_EVERY", 5)
    (tmp_path / "ref").mkdir()
    ref = do_run(world, tmp_path / "ref")
    real = ng.NgafidStore.load
    calls = {"n": 0}

    def crash_after_12(self, mi):
        calls["n"] += 1
        if calls["n"] > 12:
            raise RuntimeError("the computer stopped")
        return real(self, mi)

    monkeypatch.setattr(ng.NgafidStore, "load", crash_after_12)
    (tmp_path / "res").mkdir()
    with pytest.raises(RuntimeError, match="stopped"):
        do_run(world, tmp_path / "res")
    saved = json.loads((tmp_path / "res" / "work.json").read_text())["flights"]
    assert len(saved) == 10  # saved at flights 5 and 10; flights 11 and 12 were done but not yet saved
    loaded = []

    def count(self, mi):
        loaded.append(int(mi))
        return real(self, mi)

    monkeypatch.setattr(ng.NgafidStore, "load", count)
    out = do_run(world, tmp_path / "res")
    assert len(loaded) == 30 - 10 and not set(loaded) & {int(k) for k in saved}  # only the flights that were not saved
    assert out["table"] == ref["table"] and out["chosen"] == ref["chosen"] and out["review_flights"] == ref["review_flights"]


def test_a_work_file_of_another_setup_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(mi), real(self, mi))[1])
    do_run(world, tmp_path, n=8)  # another sample: another signature
    assert len(loaded) == 8 + 20
    loaded.clear()
    do_run(world, tmp_path, n=8)  # same setup again: nothing to measure
    assert loaded == []


def test_a_work_file_after_a_change_of_a_rule_constant_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(mi), real(self, mi))[1])
    monkeypatch.setattr(r2, "LEVEL_MIN_S", 90)
    do_run(world, tmp_path)
    assert len(loaded) == 30


def test_a_work_file_after_a_change_of_the_script_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    real_sha = st.sha256_file
    monkeypatch.setattr(st, "sha256_file", lambda p: "f" * 64 if Path(p).name == "phase_rule2.py" else real_sha(p))
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(mi), real(self, mi))[1])
    do_run(world, tmp_path)
    assert len(loaded) == 30


def test_a_work_file_with_another_schema_name_or_a_damaged_one_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    d = json.loads((tmp_path / "work.json").read_text())
    d["schema"] = "something_else/9"
    (tmp_path / "work.json").write_text(json.dumps(d), encoding="utf-8")
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(mi), real(self, mi))[1])
    do_run(world, tmp_path)
    assert len(loaded) == 30
    (tmp_path / "work.json").write_text("{not json", encoding="utf-8")
    loaded.clear()
    out = do_run(world, tmp_path)
    assert len(out["sample"]["ids"]) == 10 and len(loaded) == 30
    (tmp_path / "work.json").write_text("[1, 2]", encoding="utf-8")  # valid JSON, not a work file
    assert len(do_run(world, tmp_path)["sample"]["ids"]) == 10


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
    assert opened == [] and not (tmp_path / "rule2.json").exists() and not (tmp_path / "work.json").exists()


def test_run_never_samples_a_holdout_flight_even_if_the_store_check_is_weak(world, tmp_path, monkeypatch):
    holdout_id = int(world.holdout[0])
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    monkeypatch.setattr(r2, "fresh_ids", lambda dev, n_review, n, first_n=600, seed=2: [holdout_id] + [int(i) for i in world.dev[:5]])
    with pytest.raises(r2.Stop, match="HOLDOUT"):
        do_run(world, tmp_path)
    assert opened == []


def test_run_stops_if_a_review_flight_is_in_the_fresh_sample(world, tmp_path, monkeypatch):
    review = mp.select_flights(world.dev, 20)
    monkeypatch.setattr(r2, "fresh_ids", lambda dev, n_review, n, first_n=600, seed=2: [review[0]] + [int(i) for i in world.dev[-3:] if int(i) not in review])
    with pytest.raises(r2.Stop, match="review flight"):
        do_run(world, tmp_path)


def test_run_stops_when_rule_p_used_all_the_flights(world, tmp_path, monkeypatch):
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    with pytest.raises(r2.Stop, match="no fresh"):
        do_run(world, tmp_path, first_n=10_000)
    assert opened == [] and not (tmp_path / "rule2.json").exists()


def test_run_needs_the_round_1_file(world, tmp_path):
    cfgp = tmp_path / "cfg_round2.yaml"
    cfgp.write_text(ROUND1_TEXT.replace("round: 1", "round: 2", 1), encoding="utf-8")
    with pytest.raises(r2.Stop, match="round 2"):
        do_run(world, tmp_path, config_path=cfgp)
    assert not (tmp_path / "rule2.json").exists()


def test_run_with_values_that_are_not_on_the_grid_adds_them_to_the_grid(world, tmp_path):
    cfgp = tmp_path / "cfg.yaml"
    cfgp.write_text(ROUND1_TEXT.replace("  CONFIRM_S: 10 ", "  CONFIRM_S: 12 "), encoding="utf-8")
    out = do_run(world, tmp_path, config_path=cfgp)
    assert out["base"]["CONFIRM_S"] == 12 and out["grid"]["CONFIRM_S"] == [10, 12, 15, 20, 25] and len(out["table"]) == 45


def test_run_stops_if_the_grid_has_an_h_cruise_min_below_h_takeoff_max(world, tmp_path):
    cfgp = tmp_path / "cfg.yaml"
    cfgp.write_text(ROUND1_TEXT.replace("  H_TAKEOFF_MAX_FT: 300", "  H_TAKEOFF_MAX_FT: 600"), encoding="utf-8")
    with pytest.raises(r2.Stop, match="below H_TAKEOFF_MAX_FT"):
        do_run(world, tmp_path, config_path=cfgp)


# ------------------------------------------------------------------------------------------ apply
def setup_apply(tmp_path, *, g2_5="FAIL", changed=("H_CRUISE_MIN_FT",), cfg_text=None, n_pass=8, cruise=500):
    cfgp = tmp_path / "phases.yaml"
    cfgp.write_text(cfg_text if cfg_text is not None else ROUND1_TEXT, encoding="utf-8")
    dec = tmp_path / "decisions.md"
    dec.write_text("# decisions\n\n## DEC-05\nx\n\n## DEC-17\nPhase/task: P2.14\n", encoding="utf-8")
    r1 = tmp_path / "round1"
    r1.mkdir()
    (r1 / "review.md").write_text("| 01 | f | 1 | PASS | |\n", encoding="utf-8")
    (r1 / "result.json").write_text(
        json.dumps({"g2_5": g2_5, "n_pass": n_pass, "n_flights": 20, "pass_min": 18, "review_md_sha256": st.sha256_file(r1 / "review.md")}),
        encoding="utf-8",
    )
    chosen = {
        "CONFIRM_S": 15 if "CONFIRM_S" in changed else 10, "H_TAXI_MAX_FT": 100,
        "H_CRUISE_MIN_FT": cruise if "H_CRUISE_MIN_FT" in changed else 1000, "changed": list(changed), "notes": ["a note.", "another note."],
    }
    w = {
        "schema": r2.SCHEMA, "config_sha256": st.sha256_file(cfgp), "phases_py_sha256": st.sha256_file(REPO / "data/phases.py"),
        "script_sha256": st.sha256_file(REPO / "scripts/phase_rule2.py"),
        "base": {"CONFIRM_S": 10, "H_TAXI_MAX_FT": 100, "H_CRUISE_MIN_FT": 1000},
        "grid": {"CONFIRM_S": [10, 15], "H_TAXI_MAX_FT": [100, 300], "H_CRUISE_MIN_FT": [500, 1000]},
        "sample": {"n": 600, "n_review": 20, "seed": 2, "rule_p_first_n": 600, "ids": [], "review_ids": []}, "table": [], "chosen": chosen, "review_flights": [],
    }
    wp = tmp_path / "rule2.json"
    wp.write_text(json.dumps(w), encoding="utf-8")
    return dict(rule2_path=wp, config_path=cfgp, decisions_path=dec, round1_dir=r1, commit="abc1234", log=NOLOG)


def test_apply_writes_round_2_and_a_decision_record(tmp_path):
    kw = setup_apply(tmp_path, changed=("CONFIRM_S", "H_CRUISE_MIN_FT"))
    before = kw["config_path"].read_text()
    res = r2.apply(**kw)
    assert res == {"dec": "DEC-18", "values": {"CONFIRM_S": 15, "H_CRUISE_MIN_FT": 500}}
    doc = yaml.safe_load(kw["config_path"].read_text())
    assert doc["round"] == 2 and doc["source"] == "DEC-18"
    assert doc["thresholds"] == {**BASE_TH, "CONFIRM_S": 15, "H_CRUISE_MIN_FT": 500}
    after = kw["config_path"].read_text()
    assert [l for l in before.splitlines() if l.startswith("#")] == [l for l in after.splitlines() if l.startswith("#")]
    assert re.search(r"^  CONFIRM_S: 15 +# one row = one second", after, re.M) and "field elevation = median AltMSL" in after
    assert len([1 for a, b in zip(before.splitlines(), after.splitlines()) if a != b]) == 4  # round, source, CONFIRM_S, H_CRUISE_MIN_FT
    d = kw["decisions_path"].read_text()
    assert d.count("## DEC-18") == 1 and d.index("## DEC-18") > d.index("## DEC-17") and d.endswith("\n")
    blk = d[d.index("## DEC-18"):]
    for needle in (
        "FB2.1", "8 PASS of 20", "18 needed", "CONFIRM_S 10 -> 15", "H_CRUISE_MIN_FT 1000 -> 500", "H_TAXI_MAX_FT 100 -> 100", "commit: abc1234", "rule2 sha256",
        "a note. another note.", "The other 4 values do not change", "ran first and proposed no change", "new rule, written before it ran on the data",
        "while looking at the 20 plots of round 1", "not used for the choice", "HOLDOUT flights were not opened", "scripts/phase_rule2.py",
    ):
        assert needle in blk, needle
    assert "## DEC-05\nx\n" in d  # old records untouched


def test_apply_changes_only_the_chosen_values(tmp_path):
    kw = setup_apply(tmp_path, changed=("H_CRUISE_MIN_FT",))
    assert r2.apply(**kw)["values"] == {"H_CRUISE_MIN_FT": 500}
    assert yaml.safe_load(kw["config_path"].read_text())["thresholds"] == {**BASE_TH, "H_CRUISE_MIN_FT": 500}


def test_apply_stops_if_the_patched_file_is_not_what_was_chosen(tmp_path, monkeypatch):
    kw = setup_apply(tmp_path)
    before_cfg, before_dec = kw["config_path"].read_text(), kw["decisions_path"].read_text()
    real = pw.patch_phases_yaml
    monkeypatch.setattr(pw, "patch_phases_yaml", lambda text, vals, dec: real(text, {**vals, "H_TAXI_MAX_FT": 1234}, dec))
    with pytest.raises(r2.Stop, match="expected values"):
        r2.apply(**kw)
    assert kw["config_path"].read_text() == before_cfg and kw["decisions_path"].read_text() == before_dec


def test_apply_needs_a_failed_round_1(tmp_path):
    kw = setup_apply(tmp_path, g2_5="PASS", n_pass=19)
    before = kw["config_path"].read_text()
    with pytest.raises(r2.Stop, match="only when G2.5 fails"):
        r2.apply(**kw)
    assert kw["config_path"].read_text() == before and "DEC-18" not in kw["decisions_path"].read_text()


def test_apply_stops_without_the_count_or_with_a_changed_review(tmp_path):
    kw = setup_apply(tmp_path)
    (kw["round1_dir"] / "result.json").unlink()
    with pytest.raises(r2.Stop, match="round 1 count"):
        r2.apply(**kw)
    (tmp_path / "b").mkdir()
    kw = setup_apply(tmp_path / "b")
    (kw["round1_dir"] / "review.md").write_text("| 01 | f | 1 | FAIL | |\n", encoding="utf-8")
    with pytest.raises(r2.Stop, match="review.md changed after the count"):
        r2.apply(**kw)


def test_apply_stops_if_the_config_the_code_or_the_script_changed_after_the_run(tmp_path):
    kw = setup_apply(tmp_path)
    kw["config_path"].write_text(kw["config_path"].read_text() + "\n# a change\n", encoding="utf-8")
    with pytest.raises(r2.Stop, match="phases.yaml changed after"):
        r2.apply(**kw)
    for sub, field, msg in (("c", "phases_py_sha256", "phases.py changed after"), ("d", "script_sha256", "phase_rule2.py changed after")):
        (tmp_path / sub).mkdir()
        kw = setup_apply(tmp_path / sub)
        w = json.loads(kw["rule2_path"].read_text())
        w[field] = "0" * 64
        kw["rule2_path"].write_text(json.dumps(w), encoding="utf-8")
        with pytest.raises(r2.Stop, match=msg):
            r2.apply(**kw)
        assert "DEC-18" not in kw["decisions_path"].read_text()


def test_apply_stops_when_nothing_was_chosen_or_the_file_is_not_a_rule2_file(tmp_path):
    kw = setup_apply(tmp_path, changed=())
    with pytest.raises(r2.Stop, match="no change"):
        r2.apply(**kw)
    (tmp_path / "b").mkdir()
    kw = setup_apply(tmp_path / "b")
    w = json.loads(kw["rule2_path"].read_text())
    w["schema"] = "phase_whatif/1"
    kw["rule2_path"].write_text(json.dumps(w), encoding="utf-8")
    with pytest.raises(r2.Stop, match="schema"):
        r2.apply(**kw)
    (tmp_path / "c").mkdir()
    kw = setup_apply(tmp_path / "c")
    kw["rule2_path"].unlink()
    with pytest.raises(r2.Stop, match="missing"):
        r2.apply(**kw)


def test_apply_twice_stops_the_second_time_and_does_not_write_a_second_record(tmp_path):
    kw = setup_apply(tmp_path)
    r2.apply(**kw)
    with pytest.raises(r2.Stop, match="applied already"):
        r2.apply(**kw)
    assert kw["decisions_path"].read_text().count("## DEC-18") == 1


def test_apply_writes_the_record_before_the_config(tmp_path, monkeypatch):
    """If the computer stops after the first write, the record exists and the config is still the round 1 file (the switch is last)."""
    kw = setup_apply(tmp_path)
    before_cfg = kw["config_path"].read_text()
    real = ng.write_bytes_atomic
    calls = []

    def stop_at_second(path, data):
        calls.append(Path(path).name)
        if len(calls) == 2:
            raise RuntimeError("the computer stopped")
        return real(path, data)

    monkeypatch.setattr(ng, "write_bytes_atomic", stop_at_second)
    with pytest.raises(RuntimeError, match="stopped"):
        r2.apply(**kw)
    assert calls == ["decisions.md", "phases.yaml"]
    assert "## DEC-18" in kw["decisions_path"].read_text() and kw["config_path"].read_text() == before_cfg


def test_apply_after_a_stop_between_the_record_and_the_config_reuses_the_record(tmp_path):
    kw = setup_apply(tmp_path)
    w = json.loads(kw["rule2_path"].read_text())
    sha12 = st.sha256_file(kw["rule2_path"])[:12]
    block = r2.dec_text(dec_id="DEC-18", n_pass=8, n_flights=20, pass_min=18, rule2=w, sha12=sha12, commit="abc1234")
    kw["decisions_path"].write_text(kw["decisions_path"].read_text().rstrip("\n") + "\n\n" + block, encoding="utf-8")
    res = r2.apply(**kw)
    assert res["dec"] == "DEC-18" and kw["decisions_path"].read_text().count("## DEC-") == 3
    assert yaml.safe_load(kw["config_path"].read_text())["source"] == "DEC-18"


def test_apply_refuses_a_config_that_is_not_the_round_1_file(tmp_path):
    kw = setup_apply(tmp_path, cfg_text=ROUND1_TEXT.replace("source: PLAN 4.4", "source: something else"))
    with pytest.raises(r2.Stop, match="source: PLAN 4.4"):
        r2.apply(**kw)
    assert "DEC-18" not in kw["decisions_path"].read_text()


def test_apply_refuses_an_h_cruise_min_below_h_takeoff_max(tmp_path):
    kw = setup_apply(tmp_path, cruise=200)
    before = kw["config_path"].read_text()
    with pytest.raises(r2.Stop, match="below H_TAKEOFF_MAX_FT"):
        r2.apply(**kw)
    assert kw["config_path"].read_text() == before and "DEC-18" not in kw["decisions_path"].read_text()


def test_apply_after_rule_p_applied_round_2_stops(tmp_path):
    """If Rule P had written round 2, Rule P2 does not write over it."""
    kw = setup_apply(tmp_path, cfg_text=ROUND1_TEXT.replace("round: 1", "round: 2").replace("source: PLAN 4.4", "source: DEC-15"))
    with pytest.raises(r2.Stop, match="applied already"):
        r2.apply(**kw)


# ------------------------------------------------------------------------------------------ the values of round 2 and the rest of the suite
def test_the_candidates_still_pass_the_g2_4_profiles():
    """Every candidate of the grid must keep the phases of the G2.4 local flight: it starts and ends in TAXI, and climbs before it cruises."""
    fl = local_flight()
    for c in r2.GRID["CONFIRM_S"]:
        for ht in r2.GRID["H_TAXI_MAX_FT"]:
            for hc in r2.GRID["H_CRUISE_MIN_FT"]:
                runs = [ph.PHASES[p] for p, _, _ in ph.phase_segments(ph.segment_phases(*fl, cfg(CONFIRM_S=c, H_TAXI_MAX_FT=ht, H_CRUISE_MIN_FT=hc)))]
                assert runs[0] == "TAXI" and runs[-1] == "TAXI", (c, ht, hc, runs)
                assert "CRUISE" in runs and runs.index("CLIMB") < runs.index("CRUISE"), (c, ht, hc, runs)


def test_rule_p_still_gives_the_same_flags_it_gave():
    """Rule P2 imports from Rule P. A change in Rule P's helper would change the sample and the end-of-flight measure."""
    assert pw.SAMPLE_SEED == 1 and pw.N_DEFAULT == 600 and pw.STOP_WINDOW_S == 60 and pw.STOP_IAS_KT == 5.0 and pw.STOP_ALT_RANGE_FT == 30.0
    assert r2.FIRST_N == pw.N_DEFAULT
