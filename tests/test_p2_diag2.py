"""scripts/phase_diag2.py. Read-only: where is the late TAXI, and what does VSPD_LEVEL_FPM do to the bands."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from data import ngafid as ng
from data import phases as ph
from scripts import build_ngafid_cache as bc
from scripts import phase_diag as dg
from scripts import phase_diag2 as d2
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
    alt = np.concatenate([np.linspace(a0, a1, n, endpoint=False) for n, a0, a1, _, _ in parts])
    ias = np.concatenate([np.linspace(i0, i1, n, endpoint=False) for n, _, _, i0, i1 in parts])
    return alt, ias, np.gradient(alt) * 60.0


LANDING = [(150, F + 1500, F + 500, 85, 85), (60, F + 500, F, 70, 50), (30, F, F, 50, 0), (180, F, F, 0, 0)]


def local_flight():
    return build([(90, F, F, 0, 0), (25, F, F, 0, 62), (120, F, F + 1500, 75, 75), (300, F + 1500, F + 1500, 105, 105), *LANDING])


def second_takeoff_flight():
    """A full stop, then a second takeoff whose TAKEOFF window (IAS >= 40 kt and h < 300 ft) is 12 s: fast climb, 25 ft per second."""
    return build(
        [(90, F, F, 0, 0), (25, F, F, 0, 62), (120, F, F + 1500, 75, 75), (300, F + 1500, F + 1500, 105, 105), *LANDING,
         (10, F, F, 0, 39), (12, F, F + 300, 62, 62), (100, F + 300, F + 1500, 75, 75), (100, F + 1500, F + 1500, 100, 100)]
    )


def diag2(flight, **th):
    return d2.diagnose_flight2(*flight, {**TH, **th})


# ------------------------------------------------------------------------------------------ A. where is the late TAXI
def test_a_second_takeoff_with_a_short_window_is_late_only_with_confirm_s_15():
    d = diag2(second_takeoff_flight())
    assert d["late_base"] == 0 and d["late_c15"] == 1
    a = d["anatomy"]
    assert a["first"] is False and a["prev"] == "APPROACH_LANDING" and a["where"] == "TAXI band after APPROACH_LANDING"
    assert 0.3 < a["start_frac"] < 0.7 and a["fast_s"] >= 100 and a["alt_range"] > 1000
    assert a["n_takeoff_bands"] == 1 and a["n_taxi_bands"] == 2  # the first takeoff was confirmed, the second was not
    assert d["case"][0][0] == "TAXI" and d["case"][0][1] == 0 and len(d["case"]) <= d2.CASE_BANDS
    assert all(len(b) == 5 for b in d["case"])


def test_a_normal_flight_has_no_anatomy_and_a_flight_that_never_takes_off_is_in_the_first_band():
    d = diag2(local_flight())
    assert d["late_base"] == 0 and d["late_c15"] == 0 and d["anatomy"] is None and d["case"] is None
    # climb through 300 ft in 12 s on the first takeoff
    alt, ias, vs = build([(90, F, F, 0, 0), (10, F, F, 0, 39), (12, F, F + 300, 62, 62), (200, F + 300, F + 1500, 75, 75)])
    d = diag2((alt, ias, vs))
    assert d["late_base"] == 0 and d["late_c15"] == 1
    assert d["anatomy"]["where"] == "never left the first TAXI band" and d["anatomy"]["first"] is True and d["anatomy"]["prev"] == "start"
    assert d["anatomy"]["start_frac"] == 0.0 and d["anatomy"]["n_takeoff_bands"] == 0


def test_late_anatomy_picks_the_band_with_the_most_fast_seconds():
    n = 300
    phase = np.concatenate([np.full(100, ph.TAXI), np.full(50, ph.TAKEOFF), np.full(50, ph.TAXI), np.full(100, ph.TAKEOFF)]).astype(np.int8)
    ias = np.zeros(n)
    ias[10:40] = 70.0  # 30 fast seconds in the first band
    ias[150:190] = 70.0  # 40 fast seconds in the second TAXI band
    alt = np.full(n, F)
    a = d2.late_anatomy(phase, alt, ias, alt - F)
    assert a["fast_s"] == 40 and a["first"] is False and a["prev"] == "TAKEOFF" and a["len"] == 50 and a["alt_range"] == 0.0
    assert d2.late_anatomy(phase, alt, np.zeros(n), alt - F) is None
    ias2 = np.zeros(n)
    ias2[10:50] = 70.0  # 40 fast seconds in the first band, 30 in the second
    ias2[150:180] = 70.0
    b = d2.late_anatomy(phase, alt, ias2, alt - F)
    assert b["fast_s"] == 40 and b["first"] is True and b["len"] == 100


def test_case_bands_keep_the_first_twelve_bands_with_missing_values_as_none():
    phase = np.tile(np.array([ph.CRUISE, ph.CLIMB], dtype=np.int8).repeat(10), 10)  # 20 bands of 10 s
    ias = np.full(phase.size, 90.0)
    ias[0] = np.nan
    h = np.full(phase.size, 2000.0)
    out = d2.case_bands(phase, ias, h)
    assert len(out) == d2.CASE_BANDS == 12 and out[0] == ["CRUISE", 0, 10, None, 2000.0] and out[1] == ["CLIMB", 10, 10, 90.0, 2000.0]
    assert d2.case_bands(np.zeros(0, dtype=np.int8), np.zeros(0), np.zeros(0)) == []


def test_a_flight_that_is_late_at_the_values_now_has_no_anatomy():
    alt, ias, vs = build([(90, F, F, 0, 0), (10, F, F, 0, 39), (8, F, F + 300, 62, 62), (200, F + 300, F + 1500, 75, 75)])  # window of 8 s: late at 10 and at 15
    d = diag2((alt, ias, vs))
    assert d["late_base"] == 1 and d["late_c15"] == 1 and d["anatomy"] is None and d["case"] is None


# ------------------------------------------------------------------------------------------ B. VSPD_LEVEL_FPM
def test_the_table_agrees_with_the_measures_of_rule_p_for_every_candidate():
    for fl in (local_flight(), second_takeoff_flight()):
        d = diag2(fl)
        cands = d2.candidates(TH)
        cfgs = [ph.PhaseConfig.from_thresholds({**TH, "CONFIRM_S": c, "VSPD_LEVEL_FPM": v}) for c, v in cands]
        ref = wi.measure_flight(*fl, cfgs)
        assert len(d["table"]) == len(cands) == len(ref["cand"])
        for row, r in zip(d["table"], ref["cand"]):
            assert row[:5] == r and len(row) == 5 + len(d2.PRESENT)
        assert d["stopped"] == ref["stopped"]


def test_candidates_include_the_values_now():
    c = d2.candidates({**TH, "CONFIRM_S": 12, "VSPD_LEVEL_FPM": 350})
    assert (12, 350) in c and (10, 300) in c and (15, 800) in c and len(c) == 3 * 6
    assert d2.candidates(TH) == [(cs, v) for cs in (10, 15) for v in (300, 400, 500, 600, 800)]


def test_a_large_vspd_level_removes_the_labels_of_a_normal_descent_and_approach():
    d = diag2(local_flight())
    cands = d2.candidates(TH)
    row = lambda c, v: d["table"][cands.index((c, v))]  # noqa: E731
    names = d2.PRESENT_NAMES
    at300 = dict(zip(names, row(10, 300)[5:]))
    assert all(at300.values())
    at600 = dict(zip(names, row(10, 600)[5:]))
    assert at600["CLIMB"] == 1 and at600["DESCENT"] == 0 and at600["APPROACH_LANDING"] == 0  # 400 and 500 ft/min are level for 600
    assert row(10, 300)[2] == 1 and row(10, 600)[2] == 0  # the flight ends in TAXI at 300, and is stuck in CRUISE at 600


def test_sliver_peaks_look_at_the_confirm_time_before_the_band_and_skip_taxi_and_takeoff():
    phase = np.concatenate([np.full(100, ph.CRUISE), np.full(15, ph.CLIMB), np.full(100, ph.CRUISE), np.full(10, ph.TAKEOFF), np.full(10, ph.TAXI)]).astype(np.int8)
    vs = np.zeros(phase.size)
    vs[95] = 1500.0  # 5 s before the CLIMB band (CONFIRM_S is 10)
    vs[85] = 9000.0  # 15 s before: outside
    vs[220] = 7000.0  # in the TAKEOFF band: not a sliver
    assert d2.sliver_peaks(phase, vs, TH) == [1500.0]


def test_sliver_peaks_are_the_largest_vspd_in_the_band_and_before_it():
    alt, ias, vs = build([(90, F, F, 0, 0), (25, F, F, 0, 62), (120, F, F + 2000, 75, 75), (600, F + 2000, F + 2000, 105, 105), (150, F + 2000, F, 80, 60), (150, F, F, 0, 0)])
    t = np.arange(vs.size)
    seg = slice(300, 800)
    for amp in (60, 500):
        v = vs.copy()
        v[seg] = 300 + amp * np.sin(2 * np.pi * (t[seg] - 300) / 26.0)
        peaks = d2.sliver_peaks(ph.segment_phases(alt, ias, v, ph.PhaseConfig.from_thresholds(TH)), ph._ffill1d(v), TH)
        assert len(peaks) >= 5
        assert all(p <= 300 + amp + 1e-6 for p in peaks) and max(peaks) == pytest.approx(300 + amp, abs=0.05 * amp + 2)
    assert d2.sliver_peaks(np.zeros(0, dtype=np.int8), np.zeros(0), TH) == []


def test_summarize2_counts_the_table_the_anatomy_and_the_peaks():
    cands = d2.candidates(TH)
    k = len(cands)

    def tab(slivers=0, last_taxi=1, late=0, trap=0, has=(1, 1, 1, 1, 1)):
        return [[5, slivers, last_taxi, late, trap, *has] for _ in range(k)]

    an = {"first": False, "start_frac": 0.5, "prev": "APPROACH_LANDING", "len": 200, "fast_s": 100, "h_median_fast": 900.0, "alt_range": 1200.0, "n_bands": 9,
          "n_taxi_bands": 2, "n_takeoff_bands": 1, "where": "TAXI band after APPROACH_LANDING"}
    facts = {
        1: {"rows": 1, "stopped": 1, "table": tab(slivers=6), "late_base": 0, "late_c15": 1, "anatomy": an, "case": [], "peaks": [350.0, 700.0]},
        2: {"rows": 1, "stopped": 1, "table": tab(last_taxi=0, has=(1, 0, 0, 1, 1)), "late_base": 0, "late_c15": 0, "anatomy": None, "case": None, "peaks": [950.0, 450.0, None]},
        3: {"rows": 1, "stopped": 0, "table": tab(last_taxi=0), "late_base": 1, "late_c15": 1, "anatomy": None, "case": None, "peaks": []},
    }
    s = d2.summarize2(facts, [1, 2, 3], TH)
    r = s["table"][0]
    assert (r["n_stopped"], r["end_bad"], r["M_end"]) == (2, 1, 0.5) and r["slivers_mean"] == 2.0 and r["flicker_flights"] == 1
    assert r["has"] == {"CLIMB": 3, "CRUISE": 2, "DESCENT": 2, "APPROACH_LANDING": 3, "TAKEOFF": 3}
    a = s["late_added_by_confirm_s_15"]
    assert a["n"] == 1 and a["with_anatomy"] == 1 and a["where"] == {"TAXI band after APPROACH_LANDING": 1}
    assert a["start_frac_quartiles"] == [0.5, 0.5, 0.5] and a["fast_s_quartiles"] == [100.0, 100.0, 100.0]
    assert s["sliver_peaks"] == {"n": 4, "peak |VSpd| under 400": 1, "400-599": 1, "600-899": 1, "900 or more": 1}
    facts[2]["peaks"] = [400.0, 600.0, 900.0, 399.9]
    assert d2.summarize2(facts, [2], TH)["sliver_peaks"] == {"n": 4, "peak |VSpd| under 400": 1, "400-599": 1, "600-899": 1, "900 or more": 1}


def test_quartiles():
    assert d2._q([1, 2, 3, 4, 5]) == [2.0, 3.0, 4.0] and d2._q([]) == []
    assert d2.fmt_q([0.5, 0.5, 0.5]) == "0.5 / 0.5 / 0.5" and d2.fmt_q([]) == "-"


def test_the_report_has_all_its_parts():
    d = diag2(second_takeoff_flight())
    facts = {1: d}
    s = d2.summarize2(facts, [1], TH)
    lines = []
    d2.report(s, [(1, d["case"])], TH, lines.append)
    text = "\n".join(lines)
    for needle in ("A. Late TAXI added by CONFIRM_S 15: 1 flights", "TAXI band after APPROACH_LANDING", "Case files", "flight 1:", "B. Short bands", "VSPD_LEVEL_FPM x CONFIRM_S",
                   "It chooses nothing"):
        assert needle in text
    assert "* = the values now" in text


# ------------------------------------------------------------------------------------------ robustness
def test_all_missing_flight_is_plain_json_and_inputs_are_not_changed():
    nan = np.full(300, np.nan)
    d = diag2((nan, nan, nan))
    json.dumps(d, allow_nan=False)
    assert d["stopped"] == 0 and d["anatomy"] is None
    alt, ias, vs = local_flight()
    alt[100:110] = np.nan
    ias[:5] = np.nan
    before = [a.copy() for a in (alt, ias, vs)]
    d = diag2((alt, ias, vs))
    json.dumps(d, allow_nan=False)
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip((alt, ias, vs), before))


# ------------------------------------------------------------------------------------------ the run on a fake world
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("diag2world")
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
        out_path=tmp_path / "d2.json", work_path=tmp_path / "work.json", log=NOLOG,
    )
    args.update(kw)
    return d2.run(**args)


def test_run_opens_only_the_dev_flights_of_the_same_draw_and_writes_the_report(world, tmp_path, monkeypatch):
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), real(self, mi))[1])
    lines = []
    out = do_run(world, tmp_path, log=lines.append)
    assert set(opened) == set(out["sample"]["ids"]) and len(opened) == 30 and not set(opened) & set(world.holdout)
    assert out["sample"]["ids"] == wi.sample_ids(world.dev, 20, 30)
    assert json.loads((tmp_path / "d2.json").read_text()) == out
    assert len(out["summary"]["table"]) == len(d2.candidates(TH))
    text = "\n".join(lines)
    assert "A. Late TAXI" in text and "B. Short bands" in text and out["thresholds"] == TH


def test_run_lists_at_most_six_case_files(world, tmp_path, monkeypatch):
    canned = {"rows": 1, "stopped": 1, "table": [[5, 0, 1, 0, 0, 1, 1, 1, 1, 1] for _ in d2.candidates(TH)], "late_base": 0, "late_c15": 1,
              "anatomy": {"first": True, "start_frac": 0.0, "prev": "start", "len": 50, "fast_s": 30, "h_median_fast": 100.0, "alt_range": 400.0, "n_bands": 3,
                          "n_taxi_bands": 1, "n_takeoff_bands": 0, "where": "never left the first TAXI band"},
              "case": [["TAXI", 0, 50, 0.0, 0.0]], "peaks": []}
    monkeypatch.setattr(d2, "diagnose_flight2", lambda alt, ias, vs, th: dict(canned))
    lines = []
    out = do_run(world, tmp_path, log=lines.append)
    assert len(out["cases"]) == d2.N_CASES == 6 and out["cases"][0]["bands"] == [["TAXI", 0, 50, 0.0, 0.0]]
    assert [c["master_index"] for c in out["cases"]] == out["sample"]["ids"][:6]
    assert sum(1 for l in lines if l.strip().startswith("flight ")) == 6
    assert out["summary"]["late_added_by_confirm_s_15"]["n"] == 30


def test_run_resumes_and_gives_the_same_result(world, tmp_path, monkeypatch):
    monkeypatch.setattr(d2, "SAVE_EVERY", 5)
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


def test_a_work_file_of_another_setup_is_not_reused(world, tmp_path, monkeypatch):
    do_run(world, tmp_path)
    loaded = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (loaded.append(int(mi)), real(self, mi))[1])
    do_run(world, tmp_path, n=25)
    assert len(loaded) == 25
    loaded.clear()
    other = tmp_path / "phases.yaml"
    doc = yaml.safe_load(ROUND1_TEXT)
    doc["thresholds"]["VSPD_LEVEL_FPM"] = 350
    other.write_text(yaml.safe_dump(doc), encoding="utf-8")
    do_run(world, tmp_path, n=25, config_path=other)
    assert len(loaded) == 25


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
    assert opened == [] and not (tmp_path / "d2.json").exists()


def test_run_changes_no_setting(world, tmp_path):
    cfg = round1_config(tmp_path, name="cfg_pin.yaml")
    before = cfg.read_bytes()
    do_run(world, tmp_path, config_path=cfg)
    assert cfg.read_bytes() == before
