"""P2.14 (DEC-23) and scripts/phase_rule4.py (Rule P4). Tests of the candidates, the measures that are new (the reference shift, E above the cap), the aggregate
(D without R), the draw of fresh flights (three earlier samples out), the bar (the bar of Rule P3, unchanged), the run (fresh DEV flights only, resumable, changes
nothing) and of the whole chain on flights with a known story.

The flags E, M, F, L, T are those of Rule P2 (tests/test_p2_rule2.py), R and A those of Rule P3 (tests/test_p2_rule3.py); the choice (choose3) and the bar (apply_bar)
are the functions of Rule P3 and are tested there. Here they are tested as Rule P4 uses them. The run is tested on the fake NGAFID world (its flights are noise: only
the plumbing is tested there). The chain (measure, aggregate, choose, bar) is tested on synthetic flights.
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
from scripts import phase_rule4 as r4
from scripts import phase_whatif as pw

try:
    from tests.p2_round1 import ROUND1_TEXT
    from tests.p2_world import make_world
    from tests.test_p2_phases import build_profile
    from tests.test_p2_phases_rev3 import two_legs
    from tests.test_p2_rule3 import BASE_TH, gentle_landing_flight, round2_config
    from tests.test_p2_whatif import local_flight
except ImportError:  # pragma: no cover
    from p2_round1 import ROUND1_TEXT
    from p2_world import make_world
    from test_p2_phases import build_profile
    from test_p2_phases_rev3 import two_legs
    from test_p2_rule3 import BASE_TH, gentle_landing_flight, round2_config
    from test_p2_whatif import local_flight

REPO = Path(__file__).resolve().parents[1]
NOLOG = lambda m="": None  # noqa: E731
E, M, F, L, T, R, A = range(7)
N_COLS = 11  # E M F L T R A, bands, slivers, moved, shift_ft
ORDER = [(v, t) for v in r4.GRID_V for t in r4.GRID_TREND]


def cands():
    return r4.make_candidates(BASE_TH)


def cell(v, t):
    """Index of the candidate (VSPD_LEVEL_FPM v, TREND_S t) of revision 3 in make_candidates(): 0 is 'now', 1 is revision 2."""
    return 2 + ORDER.index((v, t))


def flags(flight, j):
    alt, ias, vs = flight
    return r4.measure_flight(alt, ias, vs, [c[1] for c in cands()])["cand"][j][:7]


# ------------------------------------------------------------------------------------------ the candidates
def test_the_candidates_are_now_revision_2_at_the_cell_of_rule_p3_and_nine_cells_of_revision_3():
    cs = cands()
    assert len(cs) == 11
    lab0, cfg0 = cs[0]
    assert lab0["cand"] == "now" and cfg0.logic_rev == 1 and cfg0 == ph.PhaseConfig.from_thresholds(BASE_TH)
    lab1, cfg1 = cs[1]
    assert (lab1["cand"], lab1["VSPD_LEVEL_FPM"], lab1["TREND_S"]) == ("rev2", 150, 30) and cfg1.logic_rev == 2 and cfg1.ground_confirm_s == 30 and cfg1.trend_s == 30
    cells = [(lab["VSPD_LEVEL_FPM"], lab["TREND_S"]) for lab, _ in cs[2:]]
    assert cells == [(v, t) for v in (150, 200, 300) for t in (1, 30, 60)]
    for lab, c in cs[2:]:
        assert lab["cand"] == "rev3" and c.logic_rev == 3 and c.ground_confirm_s == 30 and c.confirm_s == 15 and c.vspd_level_fpm == lab["VSPD_LEVEL_FPM"] and c.trend_s == lab["TREND_S"]
        assert (c.h_cruise_min_ft, c.h_takeoff_max_ft, c.ias_taxi_max_kt, c.field_window_s, c.h_taxi_max_ft) == (700.0, 300.0, 40.0, 60, BASE_TH["H_TAXI_MAX_FT"])  # the other values do not move


def test_the_candidates_use_the_thresholds_they_are_given():
    th = {**BASE_TH, "H_CRUISE_MIN_FT": 650, "IAS_TAXI_MAX_KT": 35}
    for lab, c in r4.make_candidates(th):
        assert c.h_cruise_min_ft == 650.0 and c.ias_taxi_max_kt == 35.0, lab


def test_the_constants_of_the_rule_are_the_ones_written_in_the_header():
    doc = r4.__doc__
    for s in ("GROUND_CONFIRM_S 30", "{150, 200, 300} x TREND_S in {1, 30, 60}", "default_rng(4)", "NEAR = 1 point", "MIN_GAIN = 2 points", "(300, 1)", "H_CRUISE_MIN_FT is 700 ft",
              "NOT counted in D", "never chosen", "HOLDOUT flight is never opened"):
        assert s in doc, s
    assert (r4.GRID_V, r4.GRID_TREND, r4.REF, r4.REV2_CELL, r4.GROUND_CONFIRM_S) == ([150, 200, 300], [1, 30, 60], (300, 1), (150, 30), 30)
    assert (r4.NEAR, r4.MIN_GAIN, r4.SAMPLE_SEED, r4.MIN_N, r4.N_DEFAULT, r4.SAVE_EVERY) == (0.01, 0.02, 4, 300, 600, 50)
    assert r4.D_FLAGS == ("E", "M", "F", "L", "T", "A") and r4.FLAGS == r3.FLAGS and "R" not in r4.D_FLAGS
    # the bar is the bar of Rule P3, to the digit
    assert r4.BAR == r3.BAR == {"E_MAX": 0.01, "TA_MAX": 0.01, "D_GAIN_MIN": 0.05, "M_F_RISE_MAX": 0.02, "L_RISE_MAX": 0.005}
    assert r4.MIN_N == r3.MIN_N and r4.NEAR == r3.NEAR and r4.MIN_GAIN == r3.MIN_GAIN and r4.REF == r3.REF and r4.GRID_V == r3.GRID_V and r4.GRID_TREND == r3.GRID_TREND
    for line in ("B1  E: at most 1.0 %", "B2  T or A: at most 1.0 %", "B3  D at least 5 points", "B4  M and F: each at most 2 points", "B5  L: at most 0.5 point"):
        assert line in doc, line
    c = r4.constants()
    assert c["SAMPLE_SEED"] == 4 and c["D_FLAGS"] == list(r4.D_FLAGS) and c["BAR_E_MAX"] == 0.01 and c["RULE3"]["SAMPLE_SEED"] == 3 and c["RULE2"] == r2.constants()
    assert json.loads(json.dumps(c)) == c


def test_the_seed_of_rule_p4_is_not_one_of_the_earlier_seeds():
    assert len({pw.SAMPLE_SEED, r2.SAMPLE_SEED, r3.SAMPLE_SEED, r4.SAMPLE_SEED}) == 4


# ------------------------------------------------------------------------------------------ the reference shift
def test_reference_shift_is_the_largest_distance_from_the_field_of_the_window():
    w = 60
    ref = np.full(300, 850.0)
    assert r4.reference_shift(ref, w) == (0, 0.0)
    ref[100:] = 1000.0
    assert r4.reference_shift(ref, w) == (1, 150.0)
    ref[200:] = 600.0  # it went down below the first field afterwards: the largest distance counts, in either direction
    assert r4.reference_shift(ref, w) == (1, 250.0)
    ref[:] = 850.0
    ref[59] = 840.0  # the field is the reference of the second window-1; what happened before is not a move
    ref[60:] = 840.0
    assert r4.reference_shift(ref, w) == (0, 0.0)
    ref[60] = 840.04
    assert r4.reference_shift(ref, w) == (1, 0.0)  # a move of a hundredth of a foot is a move; the shift rounds to 0.1 ft


def test_reference_shift_skips_missing_values_and_short_flights():
    w = 60
    ref = np.full(200, 850.0)
    ref[100:110] = np.nan
    assert r4.reference_shift(ref, w) == (0, 0.0)
    ref[150:] = 900.0
    assert r4.reference_shift(ref, w) == (1, 50.0)
    assert r4.reference_shift(np.full(200, np.nan), w) == (0, 0.0)
    assert r4.reference_shift(np.full(60, 850.0), w) == (0, 0.0)  # no second at or after the window
    assert r4.reference_shift(np.full(61, 850.0), w) == (0, 0.0)
    assert r4.reference_shift(np.array([850.0] * 60 + [900.0]), w) == (1, 50.0)
    assert r4.reference_shift(np.zeros(0), w) == (0, 0.0)
    assert r4.reference_shift(np.arange(100.0), 0) == (0, 0.0)  # a window of 0 s has no field to compare with (not the last value of the flight)


# ------------------------------------------------------------------------------------------ measure_flight
def test_measure_flight_has_eleven_numbers_for_each_candidate_and_plain_values():
    rec = r4.measure_flight(*local_flight(), [c[1] for c in cands()])
    assert len(rec["cand"]) == 11 and all(len(c) == N_COLS for c in rec["cand"])
    assert json.loads(json.dumps(rec)) == rec
    assert rec["stopped"] == 1 and isinstance(rec["dest_ft"], float) and abs(rec["dest_ft"]) < 30
    assert r4.measure_flight(*local_flight(land_alt=850.0 + 650.0), [c[1] for c in cands()])["dest_ft"] == pytest.approx(650.0, abs=30)
    alt, ias, vs = (np.full(500, 3000.0), np.full(500, 100.0), np.zeros(500))
    assert r4.measure_flight(alt, ias, vs, [c[1] for c in cands()])["dest_ft"] is None


def test_the_first_seven_numbers_are_those_of_rule_p3_and_the_reference_is_measured_for_revision_3_only():
    cs = cands()
    cfgs = [c[1] for c in cs]
    for fl in (local_flight(), gentle_landing_flight(), two_legs(620.0)[0]):
        rec4 = r4.measure_flight(*fl, cfgs)
        rec3 = r3.measure_flight(*fl, cfgs[:1])
        assert rec4["cand"][0][:9] == rec3["cand"][0] and rec4["dest_ft"] == rec3["dest_ft"] and rec4["stopped"] == rec3["stopped"]
        for j in (0, 1):
            assert rec4["cand"][j][9:] == [0, 0.0]  # revisions 1 and 2 have one reference for the whole flight
        for j in range(2, 11):
            alt, ias, vs = fl
            p, ref = ph.segment_phases_with_reference(alt, ias, vs, cfgs[j])
            assert rec4["cand"][j][9:] == list(r4.reference_shift(ref, cfgs[j].field_window_s))
            assert np.array_equal(p, ph.segment_phases(alt, ias, vs, cfgs[j]))


def test_a_landing_at_a_higher_field_moves_the_reference_in_revision_3_and_is_a_defect_in_revision_2():
    fl, _ = two_legs(620.0)
    rec = r4.measure_flight(*fl, [c[1] for c in cands()])["cand"]
    assert r4.flag_string(rec[1]) == "...L..A"  # revision 2 at the cell of Rule P3: the take-off roll stays in TAXI, and the exit has no TAKEOFF
    for j in range(2, 11):
        assert rec[j][E] == rec[j][L] == rec[j][A] == rec[j][T] == 0, j
        assert rec[j][9] == 1 and rec[j][10] == pytest.approx(620.0, abs=1.0), j  # the reference moved by the height of the second field


def test_the_stories_of_the_cap_and_of_the_limit():
    # an IAS dropout in level cruise 2000 ft above the field: revision 2 calls it TAXI and leaves it without TAKEOFF; revision 3 does not call it TAXI
    alt, ias, vs = build_profile([(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (900, 3000, 3000, 105, 105, 0)], seed=2)
    ias = ias.copy()
    ias[700:790] = 0.0
    assert flags((alt, ias, vs), 1)[A] == 1 and all(flags((alt, ias, vs), j)[A] == 0 for j in range(2, 11))
    # a landing 900 ft above the first field is not TAXI under the cap: E, the known limit; a landing at its own field is
    assert all(flags(gentle_landing_flight(stop_h=900.0), j)[E] == 1 for j in range(2, 11))
    assert all(flags(gentle_landing_flight(), j)[E] == 0 for j in range(1, 11)) and flags(gentle_landing_flight(), 0)[E] == 1


def test_measure_flight_with_missing_values_and_short_flights():
    n = 30
    nan = np.full(n, np.nan)
    rec = r4.measure_flight(nan, nan, nan, [c[1] for c in cands()])
    assert rec["dest_ft"] is None and rec["rows"] == n and all(c[9:] == [0, 0.0] for c in rec["cand"])
    rec = r4.measure_flight(np.zeros(0), np.zeros(0), np.zeros(0), [c[1] for c in cands()])
    assert rec["rows"] == 0 and len(rec["cand"]) == 11


def test_measure_flight_does_not_change_its_inputs():
    alt, ias, vs = (a.copy() for a in local_flight())
    alt[100:120] = np.nan
    before = [a.copy() for a in (alt, ias, vs)]
    r4.measure_flight(alt, ias, vs, [c[1] for c in cands()])
    for b, a in zip(before, (alt, ias, vs)):
        assert np.array_equal(b, a, equal_nan=True)


# ------------------------------------------------------------------------------------------ aggregate
def rec11(e=0, m=0, f=0, late=0, t=0, r=0, a=0, bands=5, sliv=0, moved=0, shift=0.0):
    return [e, m, f, late, t, r, a, bands, sliv, moved, shift]


def work_record(cand_rows, dest=None):
    return {"rows": 100, "stopped": 0, "dest_ft": dest, "cand": cand_rows}


def test_aggregate_does_not_count_R_in_D_and_counts_each_defect_once():
    labels = [{"cand": "now"}, {"cand": "rev3"}]
    work = {
        1: work_record([rec11(e=1, m=1, bands=10, sliv=2), rec11(bands=12)]),
        2: work_record([rec11(r=1, bands=8, sliv=1), rec11(r=1, a=1, bands=9, sliv=1)]),
        3: work_record([rec11(bands=6), rec11(t=1, bands=6)]),
        4: work_record([rec11(r=1, bands=6), rec11(r=1, bands=6)]),
    }
    a, b = r4.aggregate(work, [1, 2, 3, 4], labels)
    assert (a["bad"], a["E"], a["M"], a["R"], a["TA"]) == (1, 1, 1, 2, 0) and a["D"] == pytest.approx(1 / 4)  # flights 2 and 4 have R alone: not bad
    assert (b["bad"], b["R"], b["A"], b["T"], b["TA"]) == (2, 2, 1, 1, 2) and b["bands_mean"] == pytest.approx(8.25) and b["slivers_mean"] == pytest.approx(0.25)
    assert (a["n_flights"], b["n_flights"]) == (4, 4)


@pytest.mark.parametrize("k,name", [(0, "E"), (1, "M"), (2, "F"), (3, "L"), (4, "T"), (6, "A")])
def test_aggregate_each_counted_flag_alone_makes_a_flight_bad(k, name):
    rec = rec11()
    rec[k] = 1
    r = r4.aggregate({1: work_record([rec]), 2: work_record([rec11()])}, [1, 2], [{"cand": "x"}])[0]
    assert (r["bad"], r[name]) == (1, 1) and r["D"] == 0.5
    assert r["TA"] == (1 if name in ("T", "A") else 0)


def test_aggregate_ta_counts_a_flight_with_T_and_A_once():
    r = r4.aggregate({1: work_record([rec11(t=1, a=1)]), 2: work_record([rec11(t=1)]), 3: work_record([rec11(a=1)]), 4: work_record([rec11()])}, [1, 2, 3, 4], [{"cand": "x"}])[0]
    assert (r["TA"], r["T"], r["A"], r["bad"]) == (3, 2, 2, 3)


def test_aggregate_the_reference_numbers():
    work = {
        1: work_record([rec11(moved=1, shift=4.8)]),
        2: work_record([rec11(moved=1, shift=300.0)]),
        3: work_record([rec11(moved=1, shift=299.9)]),
        4: work_record([rec11(moved=0, shift=0.0)]),
        5: work_record([rec11(moved=1, shift=1500.0)]),
    }
    r = r4.aggregate(work, [1, 2, 3, 4, 5], [{"cand": "x"}])[0]
    assert (r["moved"], r["moved_300"], r["shift_max_ft"]) == (4, 2, 1500.0)  # 300 ft or more is counted in moved_300
    r = r4.aggregate(work, [4], [{"cand": "x"}])[0]
    assert (r["moved"], r["moved_300"], r["shift_max_ft"]) == (0, 0, 0.0)
    assert r4.aggregate(work, [1, 2], [{"cand": "x"}])[0]["n_flights"] == 2  # only the flights asked for


def test_aggregate_of_no_flights():
    r = r4.aggregate({}, [], [{"cand": "x"}])[0]
    assert r["D"] == 0.0 and r["n_flights"] == 0 and r["shift_max_ft"] == 0.0 and r["bands_mean"] == 0.0


def test_aggregate_rows_feed_choose3_and_apply_bar_of_rule_p3():
    """Rule P4 uses r3.choose3 and r3.apply_bar on its own rows: the keys they read must be there."""
    work = {i: work_record([rec11(e=1)] + [rec11(late=int(i % 5 == 0))] * 10) for i in range(400)}
    rows = r4.aggregate(work, list(work), [c[0] for c in cands()])
    ch = r3.choose3(rows[2:])
    j = cell(ch["VSPD_LEVEL_FPM"], ch["TREND_S"])
    assert (ch["VSPD_LEVEL_FPM"], ch["TREND_S"]) == (300, 1) and rows[j]["VSPD_LEVEL_FPM"] == 300
    checks, verdict = r3.apply_bar(rows[0], rows[j], 400)
    assert verdict == "REJECT" and [c["id"] for c in checks] == ["B1", "B2", "B3", "B4a", "B4b", "B5"]
    assert next(c for c in checks if c["id"] == "B5")["value"] == pytest.approx(80 / 400)


# ------------------------------------------------------------------------------------------ E above the cap
def test_e_above_cap_counts_the_e_flights_that_stop_at_or_above_the_cap():
    j = 3
    work = {
        1: work_record([rec11(), rec11(), rec11(), rec11(e=1)], dest=900.0),
        2: work_record([rec11(), rec11(), rec11(), rec11(e=1)], dest=700.0),
        3: work_record([rec11(), rec11(), rec11(), rec11(e=1)], dest=699.9),
        4: work_record([rec11(), rec11(), rec11(), rec11(e=1)], dest=None),
        5: work_record([rec11(), rec11(), rec11(), rec11()], dest=2000.0),
        6: work_record([rec11(), rec11(), rec11(), rec11(e=1)], dest=-1500.0),
    }
    assert r4.e_above_cap(work, list(work), j, 700.0) == (5, 2)
    assert r4.e_above_cap(work, [5], j, 700.0) == (0, 0)
    assert r4.e_above_cap(work, list(work), 0, 700.0) == (0, 0)  # E of candidate 0 is 0 in every record
    assert r4.e_above_cap({}, [], j, 700.0) == (0, 0)


# ------------------------------------------------------------------------------------------ fresh flights
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("rule4world")
    w = make_world(root / "w", n_parts=6, flights_per_part=8, n_extra=2, seed=36, length=(80, 200))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=lambda m: None,
    )
    return w


FIRST_N, SECOND_N, THIRD_N = 24, 6, 2  # the world has 36 DEV flights: 24 for Rule P (20 review + 4), 6 for Rule P2, 2 for Rule P3, 4 are left


def test_fresh_flights_are_dev_flights_that_none_of_the_three_earlier_rules_used(world):
    used_p = set(pw.sample_ids(world.dev, 20, FIRST_N))
    used_p2 = set(r2.fresh_ids(world.dev, 20, SECOND_N, first_n=FIRST_N))
    used_p3 = set(r3.fresh_ids(world.dev, 20, THIRD_N, FIRST_N, SECOND_N))
    ids = r4.fresh_ids(world.dev, 20, 3, FIRST_N, SECOND_N, THIRD_N)
    assert len(ids) == 3 == len(set(ids)) and ids == sorted(ids)
    assert set(ids) <= set(world.dev) and set(world.dev) - set(ids)
    for used in (used_p, used_p2, used_p3, set(world.holdout)):
        assert not set(ids) & used
    assert (len(used_p), len(used_p2), len(used_p3)) == (FIRST_N, SECOND_N, THIRD_N)
    assert r4.fresh_ids(list(reversed(world.dev)), 20, 3, FIRST_N, SECOND_N, THIRD_N) == ids
    assert len(r4.fresh_ids(world.dev, 20, 10_000, FIRST_N, SECOND_N, THIRD_N)) == len(world.dev) - FIRST_N - SECOND_N - THIRD_N == 4
    assert r4.fresh_ids(world.dev, 20, 3, first_n=10_000) == []
    assert r4.fresh_ids(world.dev, 20, 0, FIRST_N, SECOND_N, THIRD_N) == []
    # the sample of Rule P3 matters: with it out (third_n 0) the draw is another one, and the flights of Rule P3 can come back
    others = r4.fresh_ids(world.dev, 20, 10_000, FIRST_N, SECOND_N, 0)
    assert set(used_p3) <= set(others) and len(others) == len(world.dev) - FIRST_N - SECOND_N


def test_fresh_flights_with_the_real_sizes_never_meet_the_samples_of_rules_p_p2_and_p3():
    dev = list(range(1000, 6000))
    used_p = set(pw.sample_ids(dev, 20, 600))
    used_p2 = set(r2.fresh_ids(dev, 20, 600))
    used_p3 = set(r3.fresh_ids(dev, 20, 600))
    ids = r4.fresh_ids(dev, 20, 600)
    assert len(ids) == 600 and len(used_p) == len(used_p2) == len(used_p3) == 600
    assert not set(ids) & used_p and not set(ids) & used_p2 and not set(ids) & used_p3
    assert not used_p & used_p2 and not used_p & used_p3 and not used_p2 & used_p3
    review = set(mp.select_flights(dev, 20))
    assert not set(ids) & review
    rest = sorted(set(dev) - used_p - used_p2 - used_p3)
    assert ids == sorted(int(i) for i in np.random.default_rng(4).choice(np.array(rest), size=600, replace=False))  # numpy default_rng(4) over what is left, as the header says


# ------------------------------------------------------------------------------------------ the whole chain on flights with a story
def story_flights(seed=0, n_normal=30, n_own=10, n_higher=12, n_dropout=10, n_limit=0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_normal):
        fe = 850.0 + 200 * rng.integers(0, 3)
        a, i, v = local_flight()
        out.append((a + fe - 850.0 + rng.normal(0, 2, a.size), i + rng.normal(0, 0.5, i.size), v + rng.normal(0, 20, v.size)))
    for k in range(n_own):
        out.append(gentle_landing_flight(seed=int(rng.integers(0, 10_000))))  # lands at its own field and stands: E now, nothing with revision 2 or 3
    for k in range(n_higher):
        fl, _ = two_legs(float(rng.integers(300, 690)))  # lands at a field 300 to 690 ft higher, takes off again: L and A with revision 2, nothing with revision 3
        out.append(tuple(a + rng.normal(0, s, a.size) for a, s in zip(fl, (1.5, 0.3, 10.0))))
    for k in range(n_dropout):
        alt, ias, vs = build_profile([(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (900, 3000, 3000, 105, 105, 0)], seed=int(rng.integers(0, 10_000)))
        ias = ias.copy()
        ias[700:790] = 0.0  # 90 s of a dead IAS 3000 ft above the field: A with revision 2, nothing with revision 3
        out.append((alt, ias, vs))
    for k in range(n_limit):
        out.append(gentle_landing_flight(stop_h=float(rng.integers(800, 1500)), seed=int(rng.integers(0, 10_000))))  # a stop at or above the cap: E with revision 3 (the known limit)
    return out


def chain(flights, monkeypatch):
    monkeypatch.setattr(r3, "MIN_N", 10)
    cs = cands()
    cfgs = [c[1] for c in cs]
    work = {i: r4.measure_flight(*fl, cfgs) for i, fl in enumerate(flights)}
    rows = r4.aggregate(work, list(work), [c[0] for c in cs])
    chosen = r3.choose3(rows[2:])
    j = cell(chosen["VSPD_LEVEL_FPM"], chosen["TREND_S"])
    bar, verdict = r3.apply_bar(rows[0], rows[j], len(flights))
    return rows, chosen, j, bar, verdict


def test_the_chain_accepts_when_flights_land_at_higher_fields_and_ias_drops_out_in_the_air(monkeypatch):
    rows, chosen, j, bar, verdict = chain(story_flights(), monkeypatch)
    now, rev2, new = rows[0], rows[1], rows[j]
    assert now["E"] >= 10 and rev2["A"] >= 20 and rev2["L"] >= 10  # the stories are visible in the numbers of revision 1 and of revision 2
    assert verdict == "ACCEPT", [c for c in bar if not c["ok"]]
    assert new["E"] == new["TA"] == new["L"] == 0 and new["D"] < now["D"] - 0.05
    assert new["moved"] >= 12  # the reference moved in the flights that landed at a higher field
    rev2_checks, rev2_verdict = r3.apply_bar(now, rev2, len(story_flights()))
    assert rev2_verdict == "REJECT" and any(c["id"] == "B2" and not c["ok"] for c in rev2_checks)  # the same flights reject revision 2 (as in Rule P3)


def test_the_chain_rejects_when_many_flights_end_at_or_above_the_cap(monkeypatch):
    rows, chosen, j, bar, verdict = chain(story_flights(n_limit=10), monkeypatch)
    assert rows[j]["E"] == 10
    assert verdict == "REJECT" and [c["id"] for c in bar if not c["ok"]] == ["B1"]
    n, n_high = r4.e_above_cap({i: r4.measure_flight(*fl, [c[1] for c in cands()]) for i, fl in enumerate(story_flights(n_limit=10))}, range(len(story_flights(n_limit=10))), j, 700.0)
    assert (n, n_high) == (10, 10)


def test_the_chain_rejects_when_the_gain_is_too_small(monkeypatch):
    flights = story_flights(n_normal=60, n_own=0, n_higher=0, n_dropout=2)
    rows, chosen, j, bar, verdict = chain(flights, monkeypatch)
    assert verdict == "REJECT" and any(c["id"] == "B3" and not c["ok"] for c in bar)  # nothing to repair: revision 3 is no better than revision 1


def test_a_hidden_change_alone_does_not_make_a_flight_bad_in_rule_p4(monkeypatch):
    segs = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700), (300, 3000, 3000, 105, 105, 0), (600, 3000, 1000, 95, 95, -200), (300, 1000, 1000, 105, 105, 0)]
    fl = build_profile(segs, seed=1)
    cs = cands()
    work = {0: r4.measure_flight(*fl, [c[1] for c in cs])}
    rows = r4.aggregate(work, [0], [c[0] for c in cs])
    assert rows[0]["R"] == 1 and rows[0]["bad"] == 0 and rows[0]["D"] == 0.0  # Rule P3 would count it
    assert r3.aggregate(work_p3(work), [0], [c[0] for c in cs])[0]["bad"] == 1


def work_p3(work):
    """The same record in the shape of Rule P3 (nine numbers for each candidate)."""
    return {i: {**w, "cand": [c[:9] for c in w["cand"]]} for i, w in work.items()}


# ------------------------------------------------------------------------------------------ the run on the fake world
def do_run(w, tmp_path, n=3, **kw):
    args = dict(
        n=n, first_n=FIRST_N, second_n=SECOND_N, third_n=THIRD_N, cache_dir=w.cache_dir, header_path=w.header_path, splits_path=w.splits_path, channels_path=w.channels_path,
        config_path=round2_config(tmp_path), constants_path=REPO / "configs/plan_constants.yaml", out_path=tmp_path / "rule4.json", work_path=tmp_path / "work.json", log=NOLOG,
    )
    args.update(kw)
    return r4.run(**args)


def test_run_opens_only_dev_flights_and_writes_the_table(world, tmp_path, monkeypatch):
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), real(self, mi))[1])
    out = do_run(world, tmp_path)
    ids, review = out["sample"]["ids"], out["sample"]["review_ids"]
    assert sorted(opened) == sorted(ids + review) and len(opened) == 3 + 20 and not set(opened) & set(world.holdout)
    assert len(out["table"]) == 11 and all(r["n_flights"] == 3 for r in out["table"])  # the review flights are not in the table
    assert [r.get("cand") for r in out["table"]] == ["now", "rev2"] + ["rev3"] * 9
    assert out["base"] == BASE_TH and out["sample"]["seed"] == 4 and (out["sample"]["rule_p_first_n"], out["sample"]["rule_p2_n"], out["sample"]["rule_p3_n"]) == (FIRST_N, SECOND_N, THIRD_N)
    assert out["config_sha256"] == st.sha256_file(tmp_path / "cfg_round2.yaml") and out["schema"] == "phase_rule4/1"
    for key, path in (("phases_py_sha256", "data/phases.py"), ("script_sha256", "scripts/phase_rule4.py"), ("rule2_py_sha256", "scripts/phase_rule2.py"), ("rule3_py_sha256", "scripts/phase_rule3.py")):
        assert out[key] == st.sha256_file(REPO / path)
    assert json.loads((tmp_path / "rule4.json").read_text()) == out
    assert [r["k"] for r in out["review_flights"]] == list(range(1, 21)) and review == mp.select_flights(world.dev, 20)
    assert out["verdict"] == "REJECT" and out["bar"][0]["id"] == "N"  # 3 flights are fewer than MIN_N
    assert (tmp_path / "work.json").is_file()
    assert out["chosen"]["VSPD_LEVEL_FPM"] in r4.GRID_V and out["chosen"]["TREND_S"] in r4.GRID_TREND
    assert set(out["e_flights_of_chosen"]) == {"n_e", "n_e_at_or_above_cap_from_first_field", "cap_ft"} and out["e_flights_of_chosen"]["cap_ft"] == 700.0
    assert out["constants"] == r4.constants() and out["grid"] == {"VSPD_LEVEL_FPM": r4.GRID_V, "TREND_S": r4.GRID_TREND, "GROUND_CONFIRM_S": 30}


def test_run_changes_no_config_and_writes_no_decision_record(world, tmp_path):
    cfgp = round2_config(tmp_path)
    before = cfgp.read_text()
    do_run(world, tmp_path)
    assert cfgp.read_text() == before and not (tmp_path / "decisions.md").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cfg_round2.yaml", "rule4.json", "work.json"]


def test_the_table_rows_equal_an_independent_computation(world, tmp_path):
    out = do_run(world, tmp_path)
    c = world.channels
    cs = r4.make_candidates(BASE_TH)
    for j in (0, 1, 2, 6, 10):
        bad = 0
        e_sum = 0
        r_sum = 0
        for mi in out["sample"]["ids"]:
            x = world.truth[mi]
            cols = [np.where(np.isfinite(x[:, c.index(n)]), x[:, c.index(n)], np.nan) for n in ("AltMSL", "IAS", "VSpd")]
            rec = r4.measure_flight(*cols, [cs[j][1]])["cand"][0]
            bad += int(any(rec[k] for k in (E, M, F, L, T, A)))
            e_sum += rec[E]
            r_sum += rec[R]
        assert out["table"][j]["bad"] == bad and out["table"][j]["E"] == e_sum and out["table"][j]["R"] == r_sum


def test_run_resumes_from_the_work_file_and_gives_the_same_result(world, tmp_path, monkeypatch):
    monkeypatch.setattr(r4, "SAVE_EVERY", 5)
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
    assert 0 < len(opened) < 23 and out["table"] == ref["table"] and out["review_flights"] == ref["review_flights"]


def test_a_work_file_after_a_change_of_the_script_the_machine_or_an_earlier_rule_is_ignored(world, tmp_path, monkeypatch):
    real = st.sha256_file
    for needle in ("phase_rule4.py", "phases.py", "phase_rule2.py", "phase_rule3.py"):
        do_run(world, tmp_path)  # a work file made with the real files
        opened = []
        load = ng.NgafidStore.load
        monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), load(self, mi))[1])
        do_run(world, tmp_path)
        assert opened == [], needle  # nothing changed: nothing is measured again
        monkeypatch.setattr(st, "sha256_file", lambda p, needle=needle: "0" * 64 if Path(p).name == needle else real(p))
        do_run(world, tmp_path)
        assert len(opened) == 23, needle  # one of the four files changed: everything is measured again
        monkeypatch.undo()


def test_a_work_file_of_other_thresholds_or_other_sample_sizes_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    other = round2_config(tmp_path, name="cfg_other.yaml")
    other.write_text(other.read_text().replace("H_TAKEOFF_MAX_FT: 300", "H_TAKEOFF_MAX_FT: 250"), encoding="utf-8")
    opened = []
    load = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), load(self, mi))[1])
    do_run(world, tmp_path, config_path=other)
    assert len(opened) == 23
    opened.clear()
    do_run(world, tmp_path, third_n=0)  # the sample of Rule P3 is another one: the fresh flights are other flights
    assert len(opened) > 0


def test_a_work_file_of_another_setup_or_a_damaged_one_is_ignored(world, tmp_path):
    do_run(world, tmp_path)
    w = json.loads((tmp_path / "work.json").read_text())
    assert w["schema"] == "phase_rule4_work/1" and len(r4.load_work(tmp_path / "work.json", w["sig"])) == 23
    for bad in ('{"schema": "other", "sig": "x", "flights": {}}', "not json", json.dumps({**w, "sig": "0" * 64}), json.dumps({**w, "schema": "phase_rule3_work/1"}), json.dumps([1, 2])):
        (tmp_path / "work.json").write_text(bad, encoding="utf-8")
        assert r4.load_work(tmp_path / "work.json", w["sig"]) == {}
    assert r4.load_work(tmp_path / "nothing.json", w["sig"]) == {}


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
    assert opened == [] and not (tmp_path / "rule4.json").exists() and not (tmp_path / "work.json").exists()


def test_run_stops_at_a_holdout_flight_in_the_dev_list_even_if_the_sample_is_clean(world, tmp_path, monkeypatch):
    bad = tmp_path / "splits.json"
    d = json.loads(Path(world.splits_path).read_text())
    d["dev"] = list(d["dev"]) + [d["holdout"][0]]
    bad.write_text(json.dumps(d), encoding="utf-8")
    safe = [int(i) for i in world.dev]
    monkeypatch.setattr(r4, "fresh_ids", lambda dev, n_review, n, first_n=600, second_n=600, third_n=600, seed=4: safe[-3:])
    monkeypatch.setattr(mp, "select_flights", lambda dev, n: safe[:20])
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    with pytest.raises(r4.Stop, match="DEV list"):
        do_run(world, tmp_path, splits_path=bad)
    assert opened == []


def test_run_never_samples_a_holdout_flight_even_if_the_store_check_is_weak(world, tmp_path, monkeypatch):
    holdout_id = int(world.holdout[0])
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    monkeypatch.setattr(r4, "fresh_ids", lambda dev, n_review, n, first_n=600, second_n=600, third_n=600, seed=4: [holdout_id] + [int(i) for i in world.dev[:3]])
    with pytest.raises(r4.Stop, match="HOLDOUT"):
        do_run(world, tmp_path)
    assert opened == []


def test_the_review_flights_are_checked_against_holdout_too(world, tmp_path, monkeypatch):
    holdout_id = int(world.holdout[0])
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    monkeypatch.setattr(mp, "select_flights", lambda dev, n: [holdout_id] + [int(i) for i in world.dev[: n - 1]])
    with pytest.raises(r4.Stop, match="HOLDOUT"):
        do_run(world, tmp_path)
    assert opened == []


def test_run_stops_if_a_review_flight_is_in_the_fresh_sample(world, tmp_path, monkeypatch):
    review = mp.select_flights(world.dev, 20)
    monkeypatch.setattr(r4, "fresh_ids", lambda dev, n_review, n, first_n=600, second_n=600, third_n=600, seed=4: [review[0]] + [int(i) for i in world.dev[-3:] if int(i) not in review])
    with pytest.raises(r4.Stop, match="review flight"):
        do_run(world, tmp_path)


def test_run_stops_when_the_earlier_rules_used_all_the_flights(world, tmp_path):
    with pytest.raises(r4.Stop, match="no fresh"):
        do_run(world, tmp_path, first_n=10_000)
    with pytest.raises(r4.Stop, match="no fresh"):
        do_run(world, tmp_path, n=0)
    assert not (tmp_path / "rule4.json").exists()


@pytest.mark.parametrize("extra", ["  LOGIC_REV: 2\n  GROUND_CONFIRM_S: 30\n  TREND_S: 30\n", "  LOGIC_REV: 3\n  GROUND_CONFIRM_S: 30\n  TREND_S: 30\n"])
def test_run_needs_revision_1_in_the_config(world, tmp_path, extra):
    cfgp = tmp_path / "cfg_rev.yaml"
    cfgp.write_text(round2_config(tmp_path).read_text().replace("  CONFIRM_S: 15 ", extra + "  CONFIRM_S: 15 "), encoding="utf-8")
    assert yaml.safe_load(cfgp.read_text())["thresholds"]["LOGIC_REV"] in (2, 3)
    with pytest.raises(r4.Stop, match="not logic revision 1"):
        do_run(world, tmp_path, config_path=cfgp)
    assert not (tmp_path / "rule4.json").exists() and not (tmp_path / "work.json").exists()


def test_the_bar_and_the_review_list_use_the_row_of_the_chosen_cell(world, tmp_path, monkeypatch):
    real_agg = r4.aggregate
    monkeypatch.setattr(r4, "measure_flight", lambda alt, ias, vs, cfgs: {"rows": 10, "stopped": 0, "dest_ft": None, "cand": [[j, 0, 0, 0, 0, 0, 0, j, 0, 0, 0.0] for j in range(len(cfgs))]})
    monkeypatch.setattr(r4, "aggregate", lambda work, ids, labels: [{**row_, "id": j} for j, row_ in enumerate(real_agg(work, ids, labels))])
    seen_cells = {}
    monkeypatch.setattr(r3, "choose3", lambda cells: (seen_cells.update(first=cells[0]["id"], n=len(cells)), {"VSPD_LEVEL_FPM": 200, "TREND_S": 30, "notes": ["x"]})[1])
    seen = {}
    monkeypatch.setattr(r3, "apply_bar", lambda now, new, n: (seen.update(now=now, new=new, n=n), ([{"id": "B1", "text": "x", "value": 0.0, "limit": 0.01, "ok": True}], "ACCEPT"))[1])
    out = do_run(world, tmp_path)
    j = cell(200, 30)
    assert seen_cells == {"first": 2, "n": 9}  # the nine cells of revision 3: not "now", not revision 2
    assert seen["now"]["id"] == 0 and seen["new"]["id"] == j and seen["n"] == 3
    assert all(r["chosen"][0] == j and r["now"][0] == 0 for r in out["review_flights"])


def test_revision_2_is_in_the_table_and_is_never_chosen(world, tmp_path, monkeypatch):
    monkeypatch.setattr(r3, "choose3", lambda cells: {"VSPD_LEVEL_FPM": 150, "TREND_S": 30, "notes": ["x"]})
    out = do_run(world, tmp_path)
    assert out["table"][1]["cand"] == "rev2" and (out["table"][1]["VSPD_LEVEL_FPM"], out["table"][1]["TREND_S"]) == (150, 30)
    # the cell (150, 30) of revision 3 is the pick, not the row of revision 2 with the same numbers
    text = r4.fmt_table(out["table"], (150, 30))
    lines = text.splitlines()
    assert [l[:3] for l in lines if l.startswith(" >")] == [" > "] and "rev 3  V 150  avg 30" in [l for l in lines if l.startswith(" >")][0]
    assert any(l.startswith(" r ") and "rev 2  V 150  avg 30" in l for l in lines)


def test_the_table_text_marks_the_values_now_revision_2_and_the_choice(world, tmp_path):
    out = do_run(world, tmp_path)
    pick = (out["chosen"]["VSPD_LEVEL_FPM"], out["chosen"]["TREND_S"])
    text = r4.fmt_table(out["table"], pick)
    lines = text.splitlines()
    assert sum(1 for l in lines if l.startswith(" *")) == 1 and sum(1 for l in lines if l.startswith(" >")) == 1 and sum(1 for l in lines if l.startswith(" r")) == 1
    assert len(lines) == 1 + 11 + 1 and "R" in lines[0] and "|" in lines[0]


def test_flag_string_shows_counted_flags_in_capitals_and_r_in_lower_case():
    assert r4.flag_string(rec11()) == "......."
    assert r4.flag_string(rec11(e=1, m=1, f=1, late=1, t=1, a=1)) == "EMFLT.A"
    assert r4.flag_string(rec11(r=1)) == ".....r."
    assert r4.flag_string(rec11(e=1, r=1)) == "E....r."


def test_the_report_names_the_verdict_and_the_review_flights(world, tmp_path):
    lines = []
    do_run(world, tmp_path, log=lines.append)
    text = "\n".join(lines)
    assert "Verdict: REJECT. Nothing changes." in text and "The 20 review flights (shown, not used)" in text and "The bar (all must hold):" in text
    assert "The reference of revision 3 with the chosen cell" in text and "E flights with the chosen cell" in text and "R is shown and not counted" in text
    assert "Rule P4. 3 fresh DEV flights" in text and "HOLDOUT flights are not opened" in text
    assert "revision 2 at the cell of Rule P3 (150, 30) (comparison only)" in text and "= 9 cells" in text
    assert text.count("\n  ") > 20


def test_the_run_report_of_an_accepted_rule_names_the_cell(world, tmp_path, monkeypatch):
    monkeypatch.setattr(r3, "MIN_N", 1)
    monkeypatch.setattr(r3, "apply_bar", lambda now, new, n: ([{"id": "B1", "text": "x", "value": 0.0, "limit": 0.01, "ok": True}], "ACCEPT"))
    lines = []
    out = do_run(world, tmp_path, log=lines.append)
    assert out["verdict"] == "ACCEPT" and f"Verdict: ACCEPT with VSPD_LEVEL_FPM {out['chosen']['VSPD_LEVEL_FPM']} and TREND_S {out['chosen']['TREND_S']}." in "\n".join(lines)


def test_main_stops_with_exit_code_2_on_a_stop(monkeypatch, capsys):
    monkeypatch.setattr(r4, "run", lambda **kw: (_ for _ in ()).throw(r4.Stop("a test stop")))
    monkeypatch.setattr("sys.argv", ["phase_rule4.py"])
    with pytest.raises(SystemExit) as e:
        r4.main()
    assert e.value.code == 2 and "STOP: a test stop" in capsys.readouterr().err


def test_main_passes_the_number_of_flights(monkeypatch):
    got = {}
    monkeypatch.setattr(r4, "run", lambda **kw: got.update(kw))
    monkeypatch.setattr("sys.argv", ["phase_rule4.py", "--n", "321"])
    r4.main()
    assert got == {"n": 321}
