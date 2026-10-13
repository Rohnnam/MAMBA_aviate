"""scripts/phase_diag.py. Read-only diagnosis of the phase bands. Tested on profiles with a known story, and on the fake NGAFID world."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from data import ngafid as ng
from data import phases as ph
from scripts import build_ngafid_cache as bc
from scripts import make_phase_plots as mp
from scripts import phase_diag as dg
from scripts import phase_whatif as wi

try:
    from tests.p2_round1 import ROUND1_TEXT, ROUND1_TH, round1_config
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_round1 import ROUND1_TEXT, ROUND1_TH, round1_config
    from p2_world import make_world

REPO = Path(__file__).resolve().parents[1]
NOLOG = lambda m="": None  # noqa: E731
TH = ROUND1_TH  # these tests are about round 1; the live file changes with FB2.1
F = 850.0


def build(parts):
    """parts: (seconds, alt0, alt1, ias0, ias1). Linear in each part. alt, ias, vs (ft/min)."""
    alt = np.concatenate([np.linspace(a0, a1, n, endpoint=False) for n, a0, a1, _, _ in parts])
    ias = np.concatenate([np.linspace(i0, i1, n, endpoint=False) for n, _, _, i0, i1 in parts])
    return alt, ias, np.gradient(alt) * 60.0


def local_flight(land_alt=F):
    return build(
        [(90, F, F, 0, 0), (25, F, F, 0, 62), (120, F, F + 1500, 75, 75), (300, F + 1500, F + 1500, 105, 105), (150, F + 1500, F + 500, 85, 85),
         (60, F + 500, land_alt, 70, 50), (30, land_alt, land_alt, 50, 0), (180, land_alt, land_alt, 0, 0)]
    )


def diag(flight, **th):
    return dg.diagnose_flight(*flight, {**TH, **th})


# ------------------------------------------------------------------------------------------ slivers and their cause
def test_a_vspd_that_jitters_around_the_limit_gives_slivers_whose_cause_is_vspd():
    alt, ias, vs = build([(90, F, F, 0, 0), (25, F, F, 0, 62), (120, F, F + 2000, 75, 75), (600, F + 2000, F + 2000, 105, 105), (150, F + 2000, F, 80, 60), (150, F, F, 0, 0)])
    t = np.arange(vs.size)
    seg = slice(300, 800)
    vs = vs.copy()
    vs[seg] = 300 + 60 * np.sin(2 * np.pi * (t[seg] - 300) / 26.0)  # between 240 and 360 ft/min: crosses the limit of 300 every 13 s
    d = diag((alt, ias, vs))
    sl = d["slivers"]
    assert len(sl) >= 10
    causes = {s["cause"] for s in sl}
    assert causes == {"VSpd"}
    assert {(s["prev"], s["phase"], s["next"]) for s in sl} <= {(ph.CRUISE, ph.CLIMB, ph.CRUISE), (ph.CLIMB, ph.CRUISE, ph.CLIMB)}
    assert all(s["len"] < wi.SLIVER_S and s["h_mean"] > 1500 for s in sl)


def test_a_vspd_that_jitters_around_minus_the_limit_is_also_a_vspd_cause():
    alt, ias, vs = build([(90, F, F, 0, 0), (25, F, F, 0, 62), (120, F, F + 2000, 75, 75), (600, F + 2000, F + 2000, 105, 105), (150, F + 2000, F, 80, 60), (150, F, F, 0, 0)])
    t = np.arange(vs.size)
    seg = slice(300, 800)
    vs = vs.copy()
    vs[seg] = -300 + 60 * np.sin(2 * np.pi * (t[seg] - 300) / 26.0)
    d = diag((alt, ias, vs))
    assert len(d["slivers"]) >= 10 and {s["cause"] for s in d["slivers"]} == {"VSpd"}


def test_the_cause_looks_at_the_seconds_before_the_band_too():
    n = 200
    h = np.full(n, 3000.0)
    h[40:50] = 1000.0  # the height sits on H_CRUISE_MIN_FT in the CONFIRM_S seconds before the band starts
    ias, vs = np.full(n, 100.0), np.full(n, 1500.0)
    assert dg.boundary_cause(50, 55, h, ias, vs, TH) == "h at H_CRUISE_MIN"


def test_a_wobble_around_the_cruise_floor_gives_slivers_whose_cause_is_the_height():
    """Pattern-altitude flying: the height moves +-95 ft around 1000 ft above the field with a period of 60 s (vertical speed +-600 ft/min)."""
    alt, ias, vs = build([(90, F, F, 0, 0), (25, F, F, 0, 62), (60, F, F + 1000, 75, 75), (600, F + 1000, F + 1000, 80, 80), (60, F + 1000, F, 70, 50), (120, F, F, 0, 0)])
    t = np.arange(alt.size)
    seg = slice(200, 800)
    alt = alt.copy()
    alt[seg] = F + 1000 - (600 / 60 * 60 / (2 * np.pi)) * np.cos(2 * np.pi * (t[seg] - 200) / 60.0)
    vs = np.gradient(alt) * 60.0
    d = diag((alt, ias, vs))
    sl = d["slivers"]
    assert len(sl) >= 10
    assert {s["cause"] for s in sl} == {"h at H_CRUISE_MIN"}
    assert 900 < float(np.median([s["h_mean"] for s in sl])) < 1100


def test_slivers_do_not_include_taxi_or_takeoff_bands():
    d = diag(local_flight())
    assert d["slivers"] == []
    n = 300
    alt, ias, vs = np.full(n, F), np.zeros(n), np.zeros(n)
    ias[100:112] = 50  # a 12 s TAKEOFF band that falls back to TAXI
    assert diag((alt, ias, vs))["slivers"] == []


def test_a_short_taxi_band_in_the_middle_is_not_a_sliver():
    n = 400
    alt, vs = np.full(n, F), np.zeros(n)
    ias = np.zeros(n)
    ias[100:112] = 50.0  # TAKEOFF
    ias[112:127] = 20.0  # TAXI again for 15 s
    ias[127:140] = 50.0  # TAKEOFF again
    p = ph.segment_phases(alt, ias, vs, ph.PhaseConfig.from_thresholds(TH))
    runs = [(ph.PHASES[a], e - s) for a, s, e in ph.phase_segments(p)]
    middle = [r for r in runs[1:-1] if r[0] == "TAXI"]
    assert middle and all(length < wi.SLIVER_S for _, length in middle)  # the profile does have a short TAXI band that is not the first band
    assert diag((alt, ias, vs))["slivers"] == []


def test_boundary_cause_is_other_when_nothing_is_near_a_threshold():
    n = 200
    h = np.full(n, 3000.0)
    ias = np.full(n, 100.0)
    vs = np.full(n, 1500.0)
    assert dg.boundary_cause(50, 70, h, ias, vs, TH) == "other"
    assert dg.boundary_cause(0, 0, np.zeros(0), np.zeros(0), np.zeros(0), TH) == "other"


# ------------------------------------------------------------------------------------------ the start of the flight
def test_takeoff_window_kinds():
    n = 400

    def flat(ias_fn, alt_fn=lambda t: np.full(t.size, F)):
        t = np.arange(n)
        return alt_fn(t), ias_fn(t)

    # a normal takeoff: the window is long enough
    alt, ias, vs = local_flight()
    af, iasf = ph._ffill1d(alt), ph._ffill1d(ias)
    w = dg.takeoff_window(af, iasf, dg.field_elevation(alt, 60), TH)
    assert w["kind"] == "window of 15 s or more" and w["run"] >= 15
    # exactly CONFIRM_S 15 seconds: long enough
    alt, ias = flat(lambda t: np.where((t >= 70) & (t < 85), 60.0, np.where(t >= 85, 20.0, 0.0)))
    w = dg.takeoff_window(alt, ias, F, TH)
    assert w["kind"] == "window of 15 s or more" and w["run"] == 15
    alt, ias = flat(lambda t: np.where((t >= 70) & (t < 84), 60.0, np.where(t >= 84, 20.0, 0.0)))
    assert dg.takeoff_window(alt, ias, F, TH)["kind"] == "window cut by an IAS dip"
    # a fast climb: 40 ft per second, 300 ft in 8 s
    alt, ias = flat(lambda t: np.where(t < 70, 0.0, 60.0), lambda t: F + np.clip(t - 70, 0, None) * 40.0)
    w = dg.takeoff_window(alt, ias, F, TH)
    assert w["kind"] == "window cut by the climb through H_TAKEOFF_MAX_FT" and 7 <= w["run"] <= 9
    # an IAS dip: 8 s fast, then 20 kt
    alt, ias = flat(lambda t: np.where((t >= 70) & (t < 78), 60.0, np.where(t >= 78, 20.0, 0.0)))
    w = dg.takeoff_window(alt, ias, F, TH)
    assert w["kind"] == "window cut by an IAS dip" and w["run"] == 8
    # the record starts while moving
    alt, ias = flat(lambda t: np.full(t.size, 60.0))
    assert dg.takeoff_window(alt, ias, F, TH)["kind"] == "record starts while moving"
    # no IAS above the limit
    alt, ias = flat(lambda t: np.zeros(t.size))
    assert dg.takeoff_window(alt, ias, F, TH)["kind"] == "no IAS above the TAXI limit"
    # unsteady field window: AltMSL moves 200 ft in the first minute
    alt, ias = flat(lambda t: np.where(t >= 70, 60.0, 0.0), lambda t: F + np.minimum(t, 59) * 3.4)
    assert dg.takeoff_window(alt, ias, F, TH)["kind"].startswith("field window unsteady")
    # h is already above the limit when the IAS comes up
    alt, ias = flat(lambda t: np.where(t >= 70, 60.0, 0.0), lambda t: np.where(t >= 65, F + 1000.0, F))
    assert dg.takeoff_window(alt, ias, F, TH)["kind"] == "no TAKEOFF window (h is already above the limit)"
    # the record ends inside the window
    alt, ias = flat(lambda t: np.where(t >= 390, 60.0, 0.0))
    assert dg.takeoff_window(alt, ias, F, TH)["kind"] == "window cut by the end of the record"


def test_late_taxi_flag_follows_the_confirm_time_and_the_window_is_reported():
    # IAS 62 kt from the 70th second, 300 ft reached in 12 s: the window is 12 s. CONFIRM_S 10 sees it, CONFIRM_S 15 does not.
    n = 400
    t = np.arange(n)
    ias = np.where(t >= 70, 62.0, 0.0)
    alt = F + np.clip(t - 70, 0, None) * 25.0  # 300 ft in 12 s, then it keeps climbing
    vs = np.gradient(alt) * 60.0
    d = diag((alt, ias, vs))
    assert d["late"] == 0 and d["late_c15"] == 1
    assert d["window"]["kind"] == "window cut by the climb through H_TAKEOFF_MAX_FT" and d["window"]["run"] == 12


# ------------------------------------------------------------------------------------------ the end of the flight
def test_end_facts_at_the_field_and_at_a_higher_airport():
    d = diag(local_flight())
    assert d["stopped"] == 1 and d["last"] == ph.TAXI and abs(d["h_end"]) < 1
    d = diag(local_flight(land_alt=F + 650))
    assert d["stopped"] == 1 and d["last"] == ph.APPROACH_LANDING and d["h_end"] == pytest.approx(650, abs=1)
    s = dg.summarize({1: d, 2: diag(local_flight())}, [1, 2])
    assert s["end_errors"] == {"n_stopped": 2, "n_wrong": 1, "by_last_phase_and_height": {"APPROACH_LANDING, 300-700 ft": 1}}


def test_a_flight_that_lands_without_a_steep_descent_is_stuck_in_cruise_at_the_field():
    """A shallow descent (250 ft/min) never gives APPROACH_LANDING, and TAXI can follow only TAKEOFF and APPROACH_LANDING (Table P2-A)."""
    alt, ias, vs = build([(90, F, F, 0, 0), (25, F, F, 0, 62), (120, F, F + 1500, 75, 75), (200, F + 1500, F + 1500, 105, 105), (360, F + 1500, F, 85, 60), (200, F, F, 0, 0)])
    d = diag((alt, ias, vs))
    assert d["stopped"] == 1 and d["last"] == ph.CRUISE and abs(d["h_end"]) < 30
    s = dg.summarize({1: d}, [1])
    assert s["end_errors"]["by_last_phase_and_height"] == {"CRUISE, <=100 ft": 1}


# ------------------------------------------------------------------------------------------ TAXI in air
def go_around():
    return build(
        [(90, F, F, 0, 0), (25, F, F, 0, 62), (120, F, F + 1500, 75, 75), (300, F + 1500, F + 1500, 105, 105), (100, F + 1500, F + 500, 85, 70), (40, F + 500, F + 400, 0, 0),
         (120, F + 400, F + 1900, 75, 75), (200, F + 1900, F, 80, 60), (60, F, F, 0, 0)]
    )


def test_taxi_in_air_variants_report_the_phase_before_and_the_dropout():
    d = diag(go_around())
    assert d["trap"] is None and d["trap_h"]["300"] is None
    ev = d["trap_h"]["700"]
    assert ev is not None and ev["prev"] == ph.APPROACH_LANDING and ev["dropout"] is True and ev["range"] > wi.TRAP_FT
    assert 300 <= ev["h_start"] <= 700 and ev["ias_min_30s"] < dg.DROPOUT_KT
    s = dg.summarize({7: d, 8: diag(local_flight())}, [7, 8])
    t = s["taxi_in_air_h_700"]
    assert t["n_new"] == 1 and t["phase_before"] == {"APPROACH_LANDING": 1} and t["ias_dropout_under_5_kt"] == 1 and t["n_at_values_now"] == 0
    assert s["taxi_in_air_h_300"]["n_new"] == 0


def test_trap_event_ignores_the_first_band_and_looks_at_30_s_for_the_dropout():
    n = 300
    ias = np.zeros(n)
    climbing = np.linspace(F, F + 700, n)
    first = np.full(n, ph.TAXI, dtype=np.int8)
    assert dg.trap_event(first, climbing, ias, F) is None  # the first band is the start phase
    phase = np.concatenate([np.full(50, ph.TAKEOFF), np.full(250, ph.TAXI)]).astype(np.int8)
    ias2 = np.concatenate([np.full(50, 60.0), np.full(30, 30.0), np.zeros(220)])  # slow (30 kt) for 30 s, then 0
    ev = dg.trap_event(phase, climbing, ias2, F)
    assert ev["prev"] == ph.TAKEOFF and ev["dropout"] is False and ev["ias_min_30s"] == 30.0 and ev["len"] == 250
    ias3 = np.concatenate([np.full(50, 60.0), np.zeros(250)])
    assert dg.trap_event(phase, climbing, ias3, F)["dropout"] is True
    assert dg.trap_event(phase, np.full(n, F), ias3, F) is None  # no altitude change: not in the air


def test_a_taxi_in_the_air_at_the_values_now_is_reported_and_is_not_new_in_a_variant():
    # an IAS drop-out of 60 s right after the takeoff roll, while the aircraft climbs slowly (5 ft/s): TAXI is confirmed at h < 100 ft
    alt, ias, vs = build([(90, F, F, 0, 0), (25, F, F, 0, 62), (3, F, F + 5, 62, 62), (60, F + 5, F + 305, 0, 0), (100, F + 305, F + 1500, 75, 75), (60, F + 1500, F + 1500, 100, 100)])
    d = diag((alt, ias, vs))
    assert d["trap"] is not None and d["trap"]["prev"] == ph.TAKEOFF and d["trap"]["dropout"] is True
    s = dg.summarize({1: d}, [1])
    assert s["taxi_in_air_h_300"]["n_new"] == 0 and s["taxi_in_air_h_300"]["n_at_values_now"] == 1
    assert s["taxi_in_air_h_700"]["n_new"] == 0


def test_air_dropout():
    alt, ias, vs = local_flight()
    assert dg.diagnose_flight(alt, ias, vs, TH)["air_dropout"] == 0
    for k, want in ((4, 0), (6, 1)):
        i = ias.copy()
        i[300 : 300 + k] = 0.0
        assert dg.diagnose_flight(alt, i, vs, TH)["air_dropout"] == want
    i = ias.copy()
    i[10:40] = 0.0  # on the ground: not an air drop-out
    assert dg.diagnose_flight(alt, i, vs, TH)["air_dropout"] == 0


# ------------------------------------------------------------------------------------------ robustness
def test_all_missing_flight_is_plain_json_and_inputs_are_not_changed():
    n = 300
    nan = np.full(n, np.nan)
    d = diag((nan, nan, nan))
    json.dumps(d, allow_nan=False)
    assert d["ias_all_missing"] == 1 and d["stopped"] == 0 and d["window"]["kind"] == "no IAS above the TAXI limit"
    alt, ias, vs = local_flight()
    alt[100:110] = np.nan
    ias[:5] = np.nan
    before = [a.copy() for a in (alt, ias, vs)]
    d = diag((alt, ias, vs))
    json.dumps(d, allow_nan=False)
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip((alt, ias, vs), before)) and d["ias_missing"] == 1


def test_clean_turns_non_finite_numbers_into_none():
    assert dg._clean({"a": float("nan"), "b": [1.0, np.float64("inf"), np.nan], "c": 3, "d": "x"}) == {"a": None, "b": [1.0, None, None], "c": 3, "d": "x"}


def test_summarize_counts_flights_and_slivers():
    base = {"rows": 1, "fe": 0, "ias_missing": 0, "ias_all_missing": 0, "air_dropout": 0, "stopped": 1, "last": 0, "h_end": 0.0, "late": 0, "late_c15": 0,
            "window": {"kind": "window of 15 s or more", "run": 30}, "trap": None, "trap_h": {"300": None, "700": None}}
    sl = lambda cause, ln=12: {"phase": ph.CLIMB, "prev": ph.CRUISE, "next": ph.CRUISE, "len": ln, "h_mean": 2000.0, "cause": cause}  # noqa: E731
    facts = {
        1: {**base, "slivers": [sl("VSpd"), sl("VSpd", 22), sl("other", 28)]},
        2: {**base, "slivers": [], "late": 1, "late_c15": 1, "window": {"kind": "record starts while moving", "run": 0}},
        3: {**base, "slivers": [sl("VSpd", 16)], "late_c15": 1, "window": {"kind": "window cut by an IAS dip", "run": 9}, "air_dropout": 1, "ias_missing": 1},
        4: {**base, "slivers": [], "late_c15": 1, "window": {"kind": "window cut by an IAS dip", "run": 13}},
    }
    facts[5] = {**base, "slivers": [sl("other", 14), sl("other", 15), sl("other", 9)], "stopped": 0, "last": ph.CRUISE,
                "trap": {"prev": 1}, "trap_h": {"300": {"prev": ph.TAKEOFF, "h_start": 50.0, "dropout": True}, "700": {"prev": ph.TAKEOFF, "h_start": 50.0, "dropout": True}}}
    s = dg.summarize(facts, [1, 2, 3, 4, 5])
    assert s["slivers"]["by_length"] == {"<10 s": 1, "10-14 s": 2, "15-19 s": 2, "20-24 s": 1, "25-29 s": 1}
    assert s["end_errors"]["n_wrong"] == 0 and s["end_errors"]["n_stopped"] == 4  # a flight that does not stand still is not an end error
    assert s["taxi_in_air_h_300"]["n_new"] == 0 and s["taxi_in_air_h_300"]["n_at_values_now"] == 1  # it is there at the values now: not new
    del facts[5]
    s = dg.summarize(facts, [1, 2, 3, 4])
    assert s["n_flights"] == 4 and s["slivers"]["total"] == 4 and s["slivers"]["per_flight"] == 1.0
    assert s["slivers"]["by_length"] == {"<10 s": 0, "10-14 s": 1, "15-19 s": 1, "20-24 s": 1, "25-29 s": 1}
    assert s["slivers"]["by_cause"] == {"VSpd": 3, "other": 1}
    assert s["slivers"]["by_pattern"] == {"CRUISE > CLIMB > CRUISE": 4}
    assert s["late_taxi"]["at_values_now"] == {"n": 1, "start_of_flight": {"record starts while moving": 1}}
    a = s["late_taxi"]["added_by_confirm_s_15"]
    assert a["n"] == 2 and a["start_of_flight"] == {"window cut by an IAS dip": 2} and a["window_s_quartiles"] == [10.0, 11.0, 12.0]
    assert s["ias"] == {"flights_with_missing_ias": 1, "flights_without_any_ias": 0, "flights_with_air_dropout": 1}
    assert s["end_errors"] == {"n_stopped": 4, "n_wrong": 0, "by_last_phase_and_height": {}}


# ------------------------------------------------------------------------------------------ the run on a fake world
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("diagworld")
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
        out_path=tmp_path / "diag.json", work_path=tmp_path / "work.json", log=NOLOG,
    )
    args.update(kw)
    return dg.run(**args)


def test_run_opens_only_the_dev_flights_of_the_whatif_sample_and_writes_the_report(world, tmp_path, monkeypatch):
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), real(self, mi))[1])
    lines = []
    out = do_run(world, tmp_path, log=lines.append)
    assert set(opened) == set(out["sample"]["ids"]) and len(opened) == 30 and not set(opened) & set(world.holdout)
    assert out["sample"]["ids"] == wi.sample_ids(world.dev, 20, 30)
    assert json.loads((tmp_path / "diag.json").read_text()) == out
    assert [r["k"] for r in out["review_flights"]] == list(range(1, 21))
    text = "\n".join(lines)
    for needle in ("1. Slivers", "2. Flights that stand still", "3. Late TAXI", "4. TAXI in air at H_TAXI_MAX_FT 300", "4. TAXI in air at H_TAXI_MAX_FT 700", "The 20 review flights"):
        assert needle in text
    assert out["thresholds"] == TH


def test_run_resumes_and_gives_the_same_result(world, tmp_path, monkeypatch):
    monkeypatch.setattr(dg, "SAVE_EVERY", 5)
    (tmp_path / "ref").mkdir()
    ref = do_run(world, tmp_path / "ref")
    real = ng.NgafidStore.load
    calls = {"n": 0}

    def crash(self, mi):
        calls["n"] += 1
        if calls["n"] > 12:
            raise RuntimeError("the computer stopped")
        return real(self, mi)

    monkeypatch.setattr(ng.NgafidStore, "load", crash)
    (tmp_path / "res").mkdir()
    with pytest.raises(RuntimeError, match="stopped"):
        do_run(world, tmp_path / "res")
    saved = json.loads((tmp_path / "res" / "work.json").read_text())["flights"]
    assert len(saved) == 10
    loaded = []
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(int(mi)), real(self, mi))[1])
    out = do_run(world, tmp_path / "res")
    assert len(loaded) == 20 and not set(loaded) & {int(k) for k in saved}
    assert out["summary"] == ref["summary"]


def test_a_work_file_of_another_setup_or_a_damaged_one_is_ignored(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(int(mi)), real(self, mi))[1])
    do_run(world, tmp_path, n=25)
    assert len(loaded) == 25
    (tmp_path / "work.json").write_text("{not json", encoding="utf-8")
    loaded.clear()
    do_run(world, tmp_path, n=25)
    assert len(loaded) == 25


def test_a_work_file_made_at_other_values_is_not_reused(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    other = tmp_path / "phases.yaml"
    doc = yaml.safe_load(ROUND1_TEXT)
    doc["thresholds"]["H_TAXI_MAX_FT"] = 200
    other.write_text(yaml.safe_dump(doc), encoding="utf-8")
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(int(mi)), real(self, mi))[1])
    out = do_run(world, tmp_path, config_path=other)
    assert len(loaded) == 30 and out["thresholds"]["H_TAXI_MAX_FT"] == 200


def test_run_stops_without_opening_a_flight_if_a_holdout_flight_is_in_the_dev_list(world, tmp_path, monkeypatch):
    bad = tmp_path / "splits.json"
    d = json.loads(Path(world.splits_path).read_text())
    d["dev"] = list(d["dev"]) + [d["holdout"][0]]
    bad.write_text(json.dumps(d), encoding="utf-8")
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(mi), real(self, mi))[1])
    with pytest.raises(Exception):
        do_run(world, tmp_path, splits_path=bad)
    assert opened == [] and not (tmp_path / "diag.json").exists()


def test_run_changes_no_setting(world, tmp_path):
    cfg = round1_config(tmp_path, name="cfg_pin.yaml")
    before = cfg.read_bytes()
    do_run(world, tmp_path, config_path=cfg)
    assert cfg.read_bytes() == before
