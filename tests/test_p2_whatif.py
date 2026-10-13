"""FB2.1 and scripts/phase_whatif.py. Tests of the measures, Rule P, the run (DEV only, resumable), and the apply step.

The measures are tested on flight profiles with a known story (a local flight, a landing at a higher airport, a false TAXI in the
air, a wobbling cruise). The run is tested on the fake NGAFID world (its flights are noise: only the plumbing is tested there).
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
from scripts import phase_whatif as wi

try:
    from tests.p2_round1 import ROUND1_TEXT, ROUND1_TH, round1_config
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_round1 import ROUND1_TEXT, ROUND1_TH, round1_config
    from p2_world import make_world

REPO = Path(__file__).resolve().parents[1]
NOLOG = lambda m="": None  # noqa: E731
BASE_TH = ROUND1_TH  # the tests are about round 1; the live file changes with FB2.1


def cfg(**kw):
    return ph.PhaseConfig.from_thresholds({**BASE_TH, **kw})


def build(parts):
    """parts: list of (seconds, alt0, alt1, ias0, ias1). Linear in each part. Returns alt, ias, vspd (ft/min) at 1 Hz."""
    alt = np.concatenate([np.linspace(a0, a1, n, endpoint=False) for n, a0, a1, _, _ in parts])
    ias = np.concatenate([np.linspace(i0, i1, n, endpoint=False) for n, _, _, i0, i1 in parts])
    vs = np.gradient(alt) * 60.0
    return alt, ias, vs


def local_flight(land_alt=850.0):
    f = 850.0
    return build(
        [
            (90, f, f, 0, 0),  # taxi
            (25, f, f, 0, 62),  # takeoff roll
            (120, f, f + 1500, 75, 75),  # climb, 750 ft/min
            (300, f + 1500, f + 1500, 105, 105),  # cruise
            (150, f + 1500, f + 500, 85, 85),  # descent
            (60, f + 500, land_alt, 70, 50),  # approach
            (30, land_alt, land_alt, 50, 0),  # landing roll
            (180, land_alt, land_alt, 0, 0),  # parked or taxiing
        ]
    )


def measures(flight, config):
    alt, ias, vs = flight
    return wi.measure_flight(alt, ias, vs, [config])["cand"][0]


# ------------------------------------------------------------------------------------------ the measures
def test_a_normal_local_flight_has_no_problem_at_the_current_values():
    runs, slivers, last_taxi, late, trap = measures(local_flight(), cfg())
    assert runs >= 6 and slivers == 0 and last_taxi == 1 and late == 0 and trap == 0
    assert wi.measure_flight(*local_flight(), [cfg()])["stopped"] == 1


def test_landing_at_a_higher_airport_ends_in_approach_landing_unless_h_taxi_max_is_large():
    fl = local_flight(land_alt=850.0 + 650.0)
    assert measures(fl, cfg())[2] == 0  # last band is not TAXI: the aircraft stands 650 ft above the field of departure
    assert measures(fl, cfg(H_TAXI_MAX_FT=500))[2] == 0
    assert measures(fl, cfg(H_TAXI_MAX_FT=700))[2] == 1


def test_a_landing_at_a_lower_airport_is_not_a_problem():
    assert measures(local_flight(land_alt=850.0 - 300.0), cfg())[2] == 1


def dropout_flight():
    """A go-around. On the approach the IAS reads 0 for 40 s (a sensor drop-out) at 400 to 500 ft above the field, then the aircraft climbs away."""
    f = 850.0
    return build(
        [
            (90, f, f, 0, 0),
            (25, f, f, 0, 62),
            (120, f, f + 1500, 75, 75),
            (300, f + 1500, f + 1500, 105, 105),
            (100, f + 1500, f + 500, 85, 70),  # the descent ends in APPROACH_LANDING below 1000 ft
            (40, f + 500, f + 400, 0, 0),  # the drop-out
            (120, f + 400, f + 1900, 75, 75),  # the go-around climb
            (200, f + 1900, f, 80, 60),
            (60, f, f, 0, 0),
        ]
    )


def test_a_large_h_taxi_max_makes_a_false_taxi_in_the_air_and_the_measure_sees_it():
    fl = dropout_flight()
    base = measures(fl, cfg())
    assert base[4] == 0 and base[3] == 0  # h is 400 to 500 ft at the drop-out: not TAXI at H_TAXI_MAX_FT = 100
    s = measures(fl, cfg(H_TAXI_MAX_FT=700))
    assert s[4] == 1 and s[3] == 1  # TAXI band with AltMSL moving more than 300 ft, and a long stretch of TAXI at IAS >= 60


def test_a_taxi_band_on_the_flat_ground_is_not_taxi_in_air():
    f = 850.0
    two_landings = build(
        [(90, f, f, 0, 0), (25, f, f, 0, 62), (120, f, f + 1500, 75, 75), (100, f + 1500, f + 1500, 100, 100), (150, f + 1500, f, 80, 60),
         (60, f, f, 0, 0), (25, f, f, 0, 62), (120, f, f + 1500, 75, 75), (150, f + 1500, f, 80, 60), (120, f, f, 0, 0)]
    )
    s = measures(two_landings, cfg())
    assert s[4] == 0 and s[2] == 1


def test_a_long_confirm_time_labels_the_takeoff_too_late():
    fl = local_flight()
    assert measures(fl, cfg(CONFIRM_S=10))[3] == 0
    assert measures(fl, cfg(CONFIRM_S=40))[3] == 1


def wobble_flight(period=40.0, amp=250.0):
    f = 850.0
    base = build([(90, f, f, 0, 0), (25, f, f, 0, 62), (120, f, f + 2000, 75, 75), (600, f + 2000, f + 2000, 105, 105), (150, f + 2000, f, 80, 60), (150, f, f, 0, 0)])
    alt, ias, vs = base
    t = np.arange(len(alt))
    w = np.zeros(len(alt))
    w[235:835] = amp * np.sin(2 * np.pi * (t[235:835] - 235) / period)
    alt = alt + w
    return alt, ias, np.gradient(alt) * 60.0


def test_slivers_fall_when_confirm_s_grows():
    fl = wobble_flight()
    s10, s20, s30 = (measures(fl, cfg(CONFIRM_S=c))[1] for c in (10, 20, 30))
    assert s10 >= wi.FLICKER_N and s10 > s20 >= s30


def test_ends_stopped():
    n = 200
    still = np.full(n, 850.0)
    assert wi.ends_stopped(still, np.zeros(n)) == 1
    assert wi.ends_stopped(still, np.full(n, 60.0)) == 0  # moving
    assert wi.ends_stopped(still, np.full(n, 10.0)) == 0  # rolling slowly: not stopped
    assert wi.ends_stopped(still, np.full(n, 4.0)) == 1
    alt_small = still.copy()
    alt_small[-40:] += np.linspace(0, 25, 40)
    assert wi.ends_stopped(alt_small, np.zeros(n)) == 1  # under 30 ft of drift (GPS noise on the ground)
    alt = still.copy()
    alt[-30:] += np.linspace(0, 100, 30)
    assert wi.ends_stopped(alt, np.zeros(n)) == 0  # altitude moves
    assert wi.ends_stopped(still[:30], np.zeros(30)) == 0  # shorter than the window
    assert wi.ends_stopped(np.full(n, np.nan), np.full(n, np.nan)) == 0
    ias = np.zeros(n)
    ias[-60:-5] = np.nan  # mostly missing: not enough values to say
    assert wi.ends_stopped(still, ias) == 0


def test_measure_flight_does_not_change_its_inputs_and_handles_missing_values():
    alt, ias, vs = local_flight()
    alt, ias, vs = alt.copy(), ias.copy(), vs.copy()
    alt[100:110] = np.nan
    ias[:5] = np.nan
    vs[300:320] = np.nan
    before = [a.copy() for a in (alt, ias, vs)]
    rec = wi.measure_flight(alt, ias, vs, [cfg(), cfg(CONFIRM_S=20)])
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip((alt, ias, vs), before))
    assert len(rec["cand"]) == 2 and rec["rows"] == len(alt)
    allnan = wi.measure_flight(np.full(300, np.nan), np.full(300, np.nan), np.full(300, np.nan), [cfg()])
    assert allnan["cand"][0][0] == 1 and allnan["stopped"] == 0


def phase_array(*bands):
    """bands: (phase, seconds). Returns the phase array."""
    return np.concatenate([np.full(n, p, dtype=np.int8) for p, n in bands])


def test_candidate_measures_sliver_rules():
    n = 400
    flat = np.full(n, 850.0)
    ias = np.full(n, 70.0)
    P = ph
    # a 29 s CRUISE band between two CLIMB bands is a sliver; a 30 s band is not
    a = phase_array((P.TAXI, 60), (P.TAKEOFF, 20), (P.CLIMB, 100), (P.CRUISE, 29), (P.CLIMB, n - 209))
    b = phase_array((P.TAXI, 60), (P.TAKEOFF, 20), (P.CLIMB, 100), (P.CRUISE, 30), (P.CLIMB, n - 210))
    assert wi.candidate_measures(a, flat, ias)[1] == 1 and wi.candidate_measures(b, flat, ias)[1] == 0
    # short TAXI and short TAKEOFF bands are not slivers (a stop on the way, a short roll)
    c = phase_array((P.TAXI, 5), (P.TAKEOFF, 5), (P.TAXI, 5), (P.TAKEOFF, 5), (P.CLIMB, n - 20))
    assert wi.candidate_measures(c, flat, ias)[1] == 0
    assert wi.candidate_measures(c, flat, ias)[0] == 5


def test_candidate_measures_late_taxi_needs_20_s_at_60_kt():
    n = 200
    flat = np.full(n, 850.0)
    P = ph
    ph_all_taxi = np.full(n, P.TAXI, dtype=np.int8)

    def late(k, kt=70.0):
        ias = np.zeros(n)
        ias[50:50 + k] = kt
        return wi.candidate_measures(ph_all_taxi, flat, ias)[3]

    assert late(19) == 0 and late(20) == 1
    assert late(40, kt=59.0) == 0 and late(40, kt=60.0) == 1
    ias = np.zeros(n)
    ias[50:100] = np.nan
    assert wi.candidate_measures(ph_all_taxi, flat, ias)[3] == 0  # missing values are not fast


def test_candidate_measures_taxi_in_air_ignores_the_first_band_and_small_moves():
    n = 400
    P = ph
    ias = np.zeros(n)
    climbing = np.linspace(850.0, 1550.0, n)  # 700 ft
    starts_in_air = np.full(n, P.TAXI, dtype=np.int8)
    assert wi.candidate_measures(starts_in_air, climbing, ias)[4] == 0  # the first band is the start phase, not a TAXI entered later
    later = phase_array((P.TAXI, 50), (P.TAKEOFF, 20), (P.APPROACH_LANDING, 30), (P.TAXI, n - 100))
    assert wi.candidate_measures(later, climbing, ias)[4] == 1
    small = np.concatenate([np.full(100, 850.0), np.linspace(850.0, 1150.0, n - 100)])  # exactly 300 ft: not more than 300
    assert wi.candidate_measures(later, small, ias)[4] == 0
    flat = np.full(n, 850.0)
    assert wi.candidate_measures(later, flat, ias)[4] == 0
    with_nan = climbing.copy()
    with_nan[100:] = np.nan  # only the first 100 values are finite: 100 * 700/400 = 175 ft
    assert wi.candidate_measures(later, with_nan, ias)[4] == 0


def test_flicker_flights_counts_flights_with_6_or_more_slivers():
    work = {i: {"rows": 100, "stopped": 1, "cand": [[5, k, 1, 0, 0]]} for i, k in enumerate([0, 5, 6, 7, 12])}
    (r,) = wi.aggregate(work, list(work), [(10, 100)])
    assert r["flicker_flights"] == 3 and r["slivers_mean"] == pytest.approx(6.0) and r["n_flights"] == 5
    assert r["late"] == 0 and r["trap"] == 0 and r["n_stopped"] == 5 and r["end_bad"] == 0


def test_aggregate_counts_end_errors_only_over_flights_that_stand_still():
    work = {
        0: {"rows": 100, "stopped": 1, "cand": [[5, 0, 0, 1, 0]]},  # stands still, last band not TAXI: an error
        1: {"rows": 100, "stopped": 1, "cand": [[5, 0, 1, 0, 1]]},
        2: {"rows": 100, "stopped": 0, "cand": [[5, 0, 0, 0, 0]]},  # still flying at the end of the record: not counted
        3: {"rows": 100, "stopped": 0, "cand": [[5, 0, 1, 0, 0]]},
    }
    (r,) = wi.aggregate(work, [0, 1, 2, 3], [(10, 100)])
    assert (r["n_stopped"], r["end_bad"], r["M_end"], r["late"], r["trap"]) == (2, 1, 0.5, 1, 1)


# ------------------------------------------------------------------------------------------ Rule P
def row(c, h, *, end_bad=0, n_stopped=100, sl=4.0, late=0, trap=0, n=600):
    return {
        "CONFIRM_S": c, "H_TAXI_MAX_FT": h, "n_flights": n, "n_stopped": n_stopped, "end_bad": end_bad,
        "M_end": end_bad / n_stopped if n_stopped else 0.0, "slivers_mean": sl, "flicker_flights": 0, "late": late, "trap": trap,
    }


def table(fn, cs=(10, 20, 30), hs=(100, 300, 700)):
    return [fn(c, h) for c in cs for h in hs]


def test_choose_takes_the_smallest_h_taxi_max_that_is_enough():
    rows = table(lambda c, h: row(c, h, end_bad={100: 20, 300: 8, 700: 1}[h], sl=4.0))
    ch = wi.choose(rows, (10, 100))
    assert ch["H_TAXI_MAX_FT"] == 700 and ch["CONFIRM_S"] == 10 and ch["changed"] == ["H_TAXI_MAX_FT"]
    rows = table(lambda c, h: row(c, h, end_bad={100: 20, 300: 1, 700: 0}[h]))
    assert wi.choose(rows, (10, 100))["H_TAXI_MAX_FT"] == 300  # 300 is within 1 point of the best (0)


def test_choose_rejects_a_value_that_raises_taxi_in_air_or_late_taxi():
    rows = table(lambda c, h: row(c, h, end_bad={100: 20, 300: 8, 700: 0}[h], trap=0 if h < 700 else 9))
    ch = wi.choose(rows, (10, 100))
    assert ch["H_TAXI_MAX_FT"] == 300  # 700 is better at the end but gives 9 flights with a false TAXI
    rows = table(lambda c, h: row(c, h, end_bad={100: 20, 300: 8, 700: 0}[h], trap=3))  # 3 of 600 = TOL: allowed (current is 3 too)
    assert wi.choose(rows, (10, 100))["H_TAXI_MAX_FT"] == 700
    rows = table(lambda c, h: row(c, h, end_bad={100: 20, 300: 8, 700: 0}[h], trap=0 if h == 100 else 4))  # 4 of 600 > 0 + TOL (3)
    assert wi.choose(rows, (10, 100))["changed"] == []


def test_choose_keeps_the_values_when_nothing_helps():
    rows = table(lambda c, h: row(c, h, end_bad=20, sl=4.0))
    ch = wi.choose(rows, (10, 100))
    assert ch["changed"] == [] and (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"]) == (10, 100) and len(ch["notes"]) == 2
    rows = table(lambda c, h: row(c, h, end_bad=20, sl=4.0 if c == 10 else 3.8))  # slivers fall by 5 %: not enough
    assert wi.choose(rows, (10, 100))["CONFIRM_S"] == 10


def test_choose_takes_the_smallest_confirm_s_that_halves_the_slivers():
    sl = {10: 8.0, 20: 3.9, 30: 1.0}
    rows = table(lambda c, h: row(c, h, end_bad=5, sl=sl[c]))
    ch = wi.choose(rows, (10, 100))
    assert ch["CONFIRM_S"] == 20 and ch["changed"] == ["CONFIRM_S"]


def test_choose_falls_back_to_the_fewest_slivers_when_none_halves_them():
    sl = {10: 8.0, 20: 6.0, 30: 5.0}  # 30 gives 62 %: no half, but under 90 %
    rows = table(lambda c, h: row(c, h, end_bad=5, sl=sl[c]))
    assert wi.choose(rows, (10, 100))["CONFIRM_S"] == 30


def test_choose_does_not_raise_confirm_s_when_it_delays_the_takeoff_or_worsens_the_end():
    sl = {10: 8.0, 20: 2.0, 30: 1.0}
    rows = table(lambda c, h: row(c, h, end_bad=5, sl=sl[c], late=0 if c == 10 else 50))
    assert wi.choose(rows, (10, 100))["CONFIRM_S"] == 10
    rows = table(lambda c, h: row(c, h, end_bad=5 if c == 10 else 9, sl=sl[c]))  # a larger CONFIRM_S gives more flights stuck at the end
    assert wi.choose(rows, (10, 100))["CONFIRM_S"] == 10
    rows = table(lambda c, h: row(c, h, end_bad=5 if c == 10 else 5, sl=sl[c]))
    assert wi.choose(rows, (10, 100))["CONFIRM_S"] == 20


def test_choose_looks_at_confirm_s_with_the_h_taxi_max_of_step_1():
    sl = {10: 8.0, 20: 2.0, 30: 1.0}
    # at H_TAXI_MAX 700 a CONFIRM_S of 20 raises the false TAXI in air: it is not allowed there, so 30 is not either (same flag)
    rows = table(lambda c, h: row(c, h, end_bad={100: 20, 300: 20, 700: 1}[h], sl=sl[c], trap=5 if (h == 700 and c > 10) else 0))
    ch = wi.choose(rows, (10, 100))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"]) == (10, 700)


def test_choose_needs_more_than_one_point_of_gain_in_step_1():
    n = 1000
    rows = table(lambda c, h: row(c, h, end_bad={100: 200, 300: 195, 700: 195}[h], n_stopped=n))  # 0.5 point
    ch = wi.choose(rows, (10, 100))
    assert ch["changed"] == [] and "stays 100" in ch["notes"][0]
    rows = table(lambda c, h: row(c, h, end_bad={100: 200, 300: 190, 700: 190}[h], n_stopped=n))  # exactly 1 point: not more than 1 point
    ch = wi.choose(rows, (10, 100))
    assert ch["changed"] == [] and ch["H_TAXI_MAX_FT"] == 100 and "stays 100" in ch["notes"][0]
    rows = table(lambda c, h: row(c, h, end_bad={100: 7, 300: 6, 700: 6}[h], n_stopped=100))  # exactly 1 point; 6/100 < 7/100 - 0.01 in floating point
    ch = wi.choose(rows, (10, 100))
    assert ch["changed"] == [] and "stays 100" in ch["notes"][0]
    rows = table(lambda c, h: row(c, h, end_bad={100: 200, 300: 185, 700: 185}[h], n_stopped=n))  # 1.5 points
    ch = wi.choose(rows, (10, 100))
    assert ch["H_TAXI_MAX_FT"] == 300 and ch["changed"] == ["H_TAXI_MAX_FT"] and "100 -> 300" in ch["notes"][0]
    rows = table(lambda c, h: row(c, h, end_bad={100: 3, 300: 2, 700: 2}[h], n_stopped=300))  # 0.33 points
    assert wi.choose(rows, (10, 100))["changed"] == []
    rows = table(lambda c, h: row(c, h, end_bad={100: 30, 300: 0, 700: 0}[h], n_stopped=3000))  # exactly 1 point, as a ratio of big counts
    assert wi.choose(rows, (10, 100))["changed"] == []
    rows = table(lambda c, h: row(c, h, end_bad={100: 31, 300: 0, 700: 0}[h], n_stopped=3000))  # 1.03 points
    assert wi.choose(rows, (10, 100))["H_TAXI_MAX_FT"] == 300


def test_choose_looks_only_at_confirm_s_values_from_the_current_one_upward():
    sl = {10: 0.5, 20: 8.0, 30: 3.0}  # 10 has the fewest slivers, but it is below the current value
    rows = table(lambda c, h: row(c, h, end_bad=5, sl=sl[c]))
    ch = wi.choose(rows, (20, 100))
    assert ch["CONFIRM_S"] == 30 and ch["changed"] == ["CONFIRM_S"]


def test_choose_says_stays_when_the_current_confirm_s_has_no_slivers():
    rows = table(lambda c, h: row(c, h, end_bad=5, sl=0.0))
    ch = wi.choose(rows, (10, 100))
    assert ch["changed"] == [] and "CONFIRM_S stays 10" in ch["notes"][-1]


def test_choose_step_2_uses_the_h_taxi_max_of_step_1_for_every_flag():
    # H_TAXI_MAX 700 is chosen in step 1. At 700 only CONFIRM_S 10 is allowed. At the old H_TAXI_MAX 100 CONFIRM_S 20 would be allowed.
    sl = {10: 8.0, 20: 2.0, 30: 1.0}
    rows = table(lambda c, h: row(c, h, end_bad={100: 20, 300: 20, 700: 1}[h], sl=sl[c], late=(7 if (h == 700 and c > 10) else 0)))
    ch = wi.choose(rows, (10, 100))
    assert (ch["CONFIRM_S"], ch["H_TAXI_MAX_FT"]) == (10, 700)
    # and the reverse: at 700 the slivers are lower and the table at 100 is not looked at
    rows = table(lambda c, h: row(c, h, end_bad={100: 20, 300: 20, 700: 1}[h], sl=(sl[c] if h == 700 else 8.0)))
    assert wi.choose(rows, (10, 100))["CONFIRM_S"] == 20


def test_choose_needs_the_current_values_in_the_table():
    with pytest.raises(ValueError, match="not in the table"):
        wi.choose(table(lambda c, h: row(c, h)), (15, 100))


# ------------------------------------------------------------------------------------------ the run on a fake world
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("whatifworld")
    w = make_world(root / "w", n_parts=6, flights_per_part=8, n_extra=2, seed=33, length=(80, 200))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=lambda m: None,
    )
    return w


def do_run(w, tmp_path, n=30, **kw):
    args = dict(
        n=n, cache_dir=w.cache_dir, header_path=w.header_path, splits_path=w.splits_path, channels_path=w.channels_path,
        config_path=round1_config(tmp_path, name="cfg_round1.yaml"), constants_path=REPO / "configs/plan_constants.yaml",
        out_path=tmp_path / "whatif.json", work_path=tmp_path / "work.json", log=NOLOG,
    )
    args.update(kw)
    return wi.run(**args)


def test_sample_is_the_20_review_flights_then_other_dev_flights(world):
    ids = wi.sample_ids(world.dev, 20, 30)
    assert ids[:20] == mp.select_flights(world.dev, 20)
    assert len(ids) == 30 == len(set(ids)) and set(ids) <= set(world.dev) and not set(ids) & set(world.holdout)
    assert ids[20:] == sorted(ids[20:])
    assert wi.sample_ids(list(reversed(world.dev)), 20, 30) == ids
    assert wi.sample_ids(world.dev, 20, 5) == ids[:20]  # fewer than the review flights: the review flights only
    assert len(wi.sample_ids(world.dev, 20, 10_000)) == len(world.dev)  # more than there are: all of them


def test_run_opens_only_dev_flights_and_writes_the_table(world, tmp_path, monkeypatch):
    opened = []
    real = ng.NgafidStore.load

    def spy(self, mi):
        opened.append(int(mi))
        return real(self, mi)

    monkeypatch.setattr(ng.NgafidStore, "load", spy)
    out = do_run(world, tmp_path)
    assert opened and not set(opened) & set(world.holdout) and set(opened) == set(out["sample"]["ids"]) and len(opened) == 30
    assert len(out["table"]) == len(wi.GRID["CONFIRM_S"]) * len(wi.GRID["H_TAXI_MAX_FT"])
    assert out["base"] == {"CONFIRM_S": 10, "H_TAXI_MAX_FT": 100}
    assert out["config_sha256"] == st.sha256_file(tmp_path / "cfg_round1.yaml")
    assert out["phases_py_sha256"] == st.sha256_file(REPO / "data/phases.py")
    assert json.loads((tmp_path / "whatif.json").read_text()) == out
    assert [r["k"] for r in out["review_flights"]] == list(range(1, 21))
    assert (tmp_path / "work.json").is_file()


def test_run_resumes_from_the_work_file_and_gives_the_same_result(world, tmp_path, monkeypatch):
    monkeypatch.setattr(wi, "SAVE_EVERY", 5)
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
    assert len(loaded) == 20 and not set(loaded) & {int(k) for k in saved}  # only the flights that were not saved
    assert out["table"] == ref["table"] and out["chosen"] == ref["chosen"]


def test_a_work_file_of_another_setup_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(mi), real(self, mi))[1])
    do_run(world, tmp_path, n=25)  # another sample: another signature
    assert len(loaded) == 25
    loaded.clear()
    do_run(world, tmp_path, n=25)  # same setup again: nothing to measure
    assert loaded == []


def test_a_work_file_with_another_schema_name_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    d = json.loads((tmp_path / "work.json").read_text())
    d["schema"] = "something_else/9"
    (tmp_path / "work.json").write_text(json.dumps(d), encoding="utf-8")
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(mi), real(self, mi))[1])
    do_run(world, tmp_path)
    assert len(loaded) == 30


def test_a_damaged_work_file_is_ignored(world, tmp_path):
    (tmp_path / "work.json").write_text("{not json", encoding="utf-8")
    out = do_run(world, tmp_path)
    assert len(out["sample"]["ids"]) == 30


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
    assert opened == [] and not (tmp_path / "whatif.json").exists() and not (tmp_path / "work.json").exists()


def test_run_never_samples_a_holdout_flight_even_if_the_store_check_is_weak(world, tmp_path, monkeypatch):
    """The sample is checked a second time. If the store let a HOLDOUT id into the DEV list, the sample check still stops the run."""
    holdout_id = int(world.holdout[0])
    monkeypatch.setattr(wi, "sample_ids", lambda dev, n_review, n, seed=1: [holdout_id] + [int(i) for i in world.dev[:19]])
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    with pytest.raises(wi.Stop, match="HOLDOUT"):
        do_run(world, tmp_path)
    assert opened == []


# ------------------------------------------------------------------------------------------ apply
def setup_apply(tmp_path, *, g2_5="FAIL", changed=("H_TAXI_MAX_FT",), cfg_text=None, n_pass=11):
    cfgp = tmp_path / "phases.yaml"
    cfgp.write_text(cfg_text if cfg_text is not None else ROUND1_TEXT, encoding="utf-8")
    dec = tmp_path / "decisions.md"
    dec.write_text("# decisions\n\n## DEC-05\nx\n\n## DEC-14\nPhase/task: P2.7\n", encoding="utf-8")
    r1 = tmp_path / "round1"
    r1.mkdir()
    (r1 / "review.md").write_text("| 01 | f | 1 | PASS | |\n", encoding="utf-8")
    (r1 / "result.json").write_text(
        json.dumps({"g2_5": g2_5, "n_pass": n_pass, "n_flights": 20, "pass_min": 18, "review_md_sha256": st.sha256_file(r1 / "review.md")}),
        encoding="utf-8",
    )
    chosen = {
        "CONFIRM_S": 20 if "CONFIRM_S" in changed else 10, "H_TAXI_MAX_FT": 700 if "H_TAXI_MAX_FT" in changed else 100,
        "changed": list(changed), "notes": ["a note.", "another note."],
    }
    w = {
        "schema": wi.SCHEMA, "config_sha256": st.sha256_file(cfgp), "phases_py_sha256": st.sha256_file(REPO / "data/phases.py"),
        "base": {"CONFIRM_S": 10, "H_TAXI_MAX_FT": 100}, "grid": {"CONFIRM_S": [10, 20], "H_TAXI_MAX_FT": [100, 700]},
        "sample": {"n": 600, "n_review": 20, "extra_seed": 1, "ids": []}, "table": [], "chosen": chosen, "review_flights": [],
    }
    wp = tmp_path / "whatif.json"
    wp.write_text(json.dumps(w), encoding="utf-8")
    return dict(whatif_path=wp, config_path=cfgp, decisions_path=dec, round1_dir=r1, commit="abc1234", log=NOLOG)


def test_apply_writes_round_2_and_a_decision_record(tmp_path):
    kw = setup_apply(tmp_path, changed=("CONFIRM_S", "H_TAXI_MAX_FT"))
    before = kw["config_path"].read_text()
    res = wi.apply(**kw)
    assert res == {"dec": "DEC-15", "values": {"CONFIRM_S": 20, "H_TAXI_MAX_FT": 700}}
    doc = yaml.safe_load(kw["config_path"].read_text())
    assert doc["round"] == 2 and doc["source"] == "DEC-15"
    assert doc["thresholds"] == {**BASE_TH, "CONFIRM_S": 20, "H_TAXI_MAX_FT": 700}
    # comments and the other lines stay
    after = kw["config_path"].read_text()
    assert [l for l in before.splitlines() if l.startswith("#")] == [l for l in after.splitlines() if l.startswith("#")]
    assert re.search(r"^  CONFIRM_S: 20 +# one row = one second", after, re.M) and "field elevation = median AltMSL" in after
    changed_lines = [(a, b) for a, b in zip(before.splitlines(), after.splitlines()) if a != b]
    assert len(changed_lines) == 4  # round, source, CONFIRM_S, H_TAXI_MAX_FT
    d = kw["decisions_path"].read_text()
    assert d.count("## DEC-15") == 1 and d.index("## DEC-15") > d.index("## DEC-14") and d.endswith("\n")
    blk = d[d.index("## DEC-15"):]
    for needle in ("FB2.1", "11 PASS of 20", "CONFIRM_S 10 -> 20", "H_TAXI_MAX_FT 100 -> 700", "commit: abc1234", "what-if sha256", "a note. another note.",
                   "The other 5 values do not change"):
        assert needle in blk
    assert "## DEC-05\nx\n" in d  # old records untouched


def test_apply_stops_if_the_patched_file_is_not_what_was_chosen(tmp_path, monkeypatch):
    kw = setup_apply(tmp_path)
    before_cfg, before_dec = kw["config_path"].read_text(), kw["decisions_path"].read_text()
    real = wi.patch_phases_yaml
    monkeypatch.setattr(wi, "patch_phases_yaml", lambda text, vals, dec: real(text, {**vals, "H_TAXI_MAX_FT": 1234}, dec))
    with pytest.raises(wi.Stop, match="expected values"):
        wi.apply(**kw)
    assert kw["config_path"].read_text() == before_cfg and kw["decisions_path"].read_text() == before_dec


def test_apply_changes_only_the_chosen_values(tmp_path):
    kw = setup_apply(tmp_path, changed=("H_TAXI_MAX_FT",))
    assert wi.apply(**kw)["values"] == {"H_TAXI_MAX_FT": 700}
    assert yaml.safe_load(kw["config_path"].read_text())["thresholds"] == {**BASE_TH, "H_TAXI_MAX_FT": 700}


def test_apply_needs_a_failed_round_1(tmp_path):
    kw = setup_apply(tmp_path, g2_5="PASS", n_pass=19)
    before = kw["config_path"].read_text()
    with pytest.raises(wi.Stop, match="only when G2.5 fails"):
        wi.apply(**kw)
    assert kw["config_path"].read_text() == before and "DEC-15" not in kw["decisions_path"].read_text()


def test_apply_stops_without_the_count_or_with_a_changed_review(tmp_path):
    kw = setup_apply(tmp_path)
    (kw["round1_dir"] / "result.json").unlink()
    with pytest.raises(wi.Stop, match="round 1 count"):
        wi.apply(**kw)
    (tmp_path / "b").mkdir()
    kw = setup_apply(tmp_path / "b")
    (kw["round1_dir"] / "review.md").write_text("| 01 | f | 1 | FAIL | |\n", encoding="utf-8")
    with pytest.raises(wi.Stop, match="review.md changed after the count"):
        wi.apply(**kw)


def test_apply_stops_if_the_config_or_the_code_changed_after_the_whatif(tmp_path):
    kw = setup_apply(tmp_path)
    kw["config_path"].write_text(kw["config_path"].read_text() + "\n# a change\n", encoding="utf-8")
    with pytest.raises(wi.Stop, match="phases.yaml changed after"):
        wi.apply(**kw)
    (tmp_path / "c").mkdir()
    kw = setup_apply(tmp_path / "c")
    w = json.loads(kw["whatif_path"].read_text())
    w["phases_py_sha256"] = "0" * 64
    kw["whatif_path"].write_text(json.dumps(w), encoding="utf-8")
    with pytest.raises(wi.Stop, match="phases.py changed after"):
        wi.apply(**kw)


def test_apply_stops_when_nothing_was_chosen(tmp_path):
    kw = setup_apply(tmp_path, changed=())
    with pytest.raises(wi.Stop, match="no change"):
        wi.apply(**kw)


def test_apply_twice_stops_the_second_time_and_does_not_write_a_second_record(tmp_path):
    kw = setup_apply(tmp_path)
    wi.apply(**kw)
    with pytest.raises(wi.Stop, match="applied already"):
        wi.apply(**kw)
    assert kw["decisions_path"].read_text().count("## DEC-15") == 1


def test_apply_after_a_stop_between_the_record_and_the_config_reuses_the_record(tmp_path):
    kw = setup_apply(tmp_path)
    w = json.loads(kw["whatif_path"].read_text())
    sha12 = st.sha256_file(kw["whatif_path"])[:12]
    # the first attempt wrote the record and stopped before the config
    block = wi.dec_text(dec_id="DEC-15", n_pass=11, n_flights=20, pass_min=18, whatif=w, sha12=sha12, commit="abc1234")
    kw["decisions_path"].write_text(kw["decisions_path"].read_text().rstrip("\n") + "\n\n" + block, encoding="utf-8")
    res = wi.apply(**kw)
    assert res["dec"] == "DEC-15" and kw["decisions_path"].read_text().count("## DEC-") == 3
    assert yaml.safe_load(kw["config_path"].read_text())["source"] == "DEC-15"


def test_apply_refuses_a_config_that_is_not_the_round_1_file(tmp_path):
    txt = ROUND1_TEXT.replace("source: PLAN 4.4", "source: something else")
    kw = setup_apply(tmp_path, cfg_text=txt)
    with pytest.raises(wi.Stop, match="source: PLAN 4.4"):
        wi.apply(**kw)
    assert "DEC-15" not in kw["decisions_path"].read_text()  # nothing is written when the patch cannot be made


def test_patch_phases_yaml_on_the_round_1_file_keeps_everything_else():
    txt = ROUND1_TEXT
    out = wi.patch_phases_yaml(txt, {"CONFIRM_S": 20}, "DEC-99")
    assert len(txt.splitlines()) == len(out.splitlines())
    diff = [(a, b) for a, b in zip(txt.splitlines(), out.splitlines()) if a != b]
    assert [b.split("#")[0].strip() for _, b in diff] == ["round: 2", "source: DEC-99", "CONFIRM_S: 20"]
    assert yaml.safe_load(out)["thresholds"] == {**BASE_TH, "CONFIRM_S": 20}


def test_next_dec_number():
    assert wi.next_dec_number("") == 1
    assert wi.next_dec_number("## DEC-05\nx\n## DEC-14\n") == 15
    assert wi.next_dec_number("text mentions DEC-99 but is not a heading\n## DEC-02\n") == 3


def test_the_values_of_round_2_still_pass_the_g2_4_profiles():
    """FB2.1 may set CONFIRM_S up to 30 and H_TAXI_MAX_FT up to 1500. The three profiles of G2.4 must still give their phases."""
    fl = local_flight()
    for c in wi.GRID["CONFIRM_S"]:
        for h in wi.GRID["H_TAXI_MAX_FT"]:
            runs = [ph.PHASES[p] for p, _, _ in ph.phase_segments(ph.segment_phases(*fl, cfg(CONFIRM_S=c, H_TAXI_MAX_FT=h)))]
            assert runs[0] == "TAXI" and runs[-1] == "TAXI", (c, h, runs)
            assert "CRUISE" in runs and runs.index("CLIMB") < runs.index("CRUISE"), (c, h, runs)


def test_the_pinned_round_1_text_is_the_round_1_file():
    """While configs/phases.yaml is the round 1 file, the pinned copy in tests/p2_round1.py is the same text."""
    live = (REPO / "configs/phases.yaml").read_text()
    if re.search(r"^round: 1[ \t]*$", live, re.M):
        assert live == ROUND1_TEXT
