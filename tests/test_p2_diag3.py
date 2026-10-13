"""P2.14 (DEC-21). scripts/phase_diag3.py: read-only look at the TAXI bands that logic revision 2 makes in the air or that lead to something else than TAKEOFF.
Synthetic flights with a known story, then the run on the fake NGAFID world (only the plumbing: its flights are noise)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from data import ngafid as ng
from data import phases as ph
from scripts import build_ngafid_cache as bc
from scripts import make_phase_plots as mp
from scripts import phase_diag3 as d3
from scripts import phase_rule3 as r3

try:
    from tests.p2_world import make_world
    from tests.test_p2_phases import FE, build_profile
    from tests.test_p2_phases_rev2 import BASE, rev2
    from tests.test_p2_rule3 import FIRST_N, SECOND_N, do_run as rule3_run, round2_config
except ImportError:  # pragma: no cover
    from p2_world import make_world
    from test_p2_phases import FE, build_profile
    from test_p2_phases_rev2 import BASE, rev2
    from test_p2_rule3 import FIRST_N, SECOND_N, do_run as rule3_run, round2_config

REPO = Path(__file__).resolve().parents[1]
CFG = rev2(VSPD_LEVEL_FPM=150, TREND_S=30)
CLIMB_OUT = [(120, 0, 0, 12, 12, 0), (30, 0, 0, 12, 60, 0), (257, 0, 3000, 70, 70, 700)]


def facts(segs, seed=1, edit=None):
    alt, ias, vs = build_profile(segs, seed=seed)
    if edit:
        alt, ias, vs = edit(alt.copy(), ias.copy(), vs.copy())
    return d3.diagnose_flight(alt, ias, vs, CFG)


def test_a_dropout_of_ias_in_level_flight_is_a_level_band_with_dead_ias():
    def drop(a, i, v):
        i[700:790] = 0.0
        return a, i, v

    f = facts(CLIMB_OUT + [(900, 3000, 3000, 105, 105, 0)], edit=drop)
    assert len(f["bands"]) == 1
    b = f["bands"][0]
    assert b["class"] == "level" and (b["T"], b["A"], b["L"]) == (0, 1, 0) and b["dead"] >= 0.9
    assert b["prev"] == "CRUISE" and b["next"] == "CRUISE" and b["h_med"] == pytest.approx(3000, abs=10)
    assert abs(b["pre"]) < 100 and abs(b["post"]) < 100 and b["ias_med"] == 0.0 and b["fast_s"] < 15


def test_a_low_but_real_ias_is_slow_and_not_dead():
    def slow(a, i, v):
        i[700:830] = 25.0
        return a, i, v

    f = facts(CLIMB_OUT + [(900, 3000, 3000, 105, 105, 0)], edit=slow)
    b = f["bands"][0]
    assert b["dead"] == 0.0 and b["ias_med"] == pytest.approx(25.0, abs=1.5) and b["class"] == "level"
    s = d3.summarize({1: f}, [1])
    assert s["slow_by_class"]["level"] == 1 and s["dead_by_class"]["level"] == 0


def test_missing_ias_counts_as_dead():
    def gone(a, i, v):
        i[700:790] = 0.0
        i[700:790:2] = np.nan
        return a, i, v

    assert facts(CLIMB_OUT + [(900, 3000, 3000, 105, 105, 0)], edit=gone)["bands"][0]["dead"] == 1.0


def test_a_stop_at_a_higher_field_and_a_take_off_from_there_is_a_stop_go_band():
    segs = CLIMB_OUT + [
        (300, 3000, 3000, 105, 105, 0), (330, 3000, 900, 90, 90, -382), (30, 900, 900, 65, 30, 0), (200, 900, 900, 10, 10, 0),
        (30, 900, 900, 10, 60, 0), (200, 900, 3400, 70, 70, 750), (300, 3400, 3400, 105, 105, 0),
    ]
    f = facts(segs)
    cls = [b["class"] for b in f["bands"]]
    assert cls == ["stop-go"], cls
    b = f["bands"][0]
    assert b["A"] == 1 and b["T"] == 0 and b["pre"] <= -100 and b["post"] >= 100 and b["dead"] == 0.0 and b["alt_range"] < 50


def test_the_end_of_a_normal_flight_is_not_suspect():
    segs = CLIMB_OUT + [(600, 3000, 3000, 105, 105, 0), (240, 3000, 1000, 95, 95, -500), (120, 1000, 0, 75, 65, -500), (30, 0, 0, 65, 30, 0), (200, 0, 0, 12, 12, 0)]
    f = facts(segs)
    assert f["bands"] == [] and f["case"] is None


def test_a_record_that_leaves_taxi_without_takeoff_is_a_start_band():
    n = 200
    alt = np.where(np.arange(n) < 60, FE, FE + 500.0)
    ias = np.where(np.arange(n) < 60, 0.0, 60.0)
    vs = np.where(np.arange(n) < 60, 0.0, 700.0)
    f = d3.diagnose_flight(alt, ias, vs, rev2(TREND_S=1, VSPD_LEVEL_FPM=300))
    b = f["bands"][0]
    assert [x["class"] for x in f["bands"]] == ["start"] and b["A"] == 1 and b["start_s"] == 0
    assert b["alt_range"] > 300 and b["T"] == 0  # the band at second 0 holds the jump of 500 ft, but T means a TAXI band after the start


def test_a_taxi_band_with_fast_seconds_has_the_flag_L():
    # level at 500 ft above the field (300 <= h < 700): no flight phase fits, so a TAXI band entered by a dropout stays while IAS is 100 kt again
    segs = CLIMB_OUT[:2] + [(150, 0, 500, 70, 70, 200), (300, 500, 500, 100, 100, 0)]
    alt, ias, vs = build_profile(segs, seed=3)
    ias = ias.copy()
    ias[330:400] = 0.0
    f = d3.diagnose_flight(alt, ias, vs, CFG)
    assert any(b["L"] for b in f["bands"]), f["bands"]


def hand_band(pre, post, nxt=ph.CRUISE):
    """One TAXI band at seconds 300 to 399 of a 700 s flight. AltMSL: pre ft of change in the 180 s before the condition began (second 271), post ft in the 180 s after the band."""
    n = 700
    phase = np.full(n, ph.CRUISE, dtype=np.int8)
    phase[300:400] = ph.TAXI
    phase[400:] = nxt
    alt = np.full(n, 3000.0)
    alt[92:] += pre
    alt[580:] += post
    ias = np.where(phase == ph.TAXI, 0.0, 100.0)
    return d3.band_facts(phase, ias, ias, alt, ias, 0.0, CFG)


@pytest.mark.parametrize(
    "pre,post,cls",
    [
        (0.0, 0.0, "level"), (99.9, -99.9, "level"), (-99.9, 99.9, "level"),
        (-100.0, 100.0, "stop-go"), (-150.0, 400.0, "stop-go"), (-100.0, 99.9, "down-level"), (-150.0, 0.0, "down-level"), (-150.0, -300.0, "other"),
        (0.0, 500.0, "other"), (500.0, 0.0, "other"), (100.0, 100.0, "other"), (100.0, 0.0, "other"), (0.0, -500.0, "other"),
    ],
)
def test_the_class_follows_the_altitude_before_and_after_the_band(pre, post, cls):
    (b,) = hand_band(pre, post)
    assert b["class"] == cls and b["pre"] == pytest.approx(pre) and b["post"] == pytest.approx(post)


def test_pre_is_the_change_over_180_s_before_the_condition_began_and_not_over_100_s_or_from_the_band_start():
    # a drop of 150 ft that happened between seconds 92 and 171 only: a window of 100 s before second 271 would see none of it
    (b,) = hand_band(-150.0, 0.0)
    assert b["pre"] == pytest.approx(-150.0)
    n = 700
    phase = np.full(n, ph.CRUISE, dtype=np.int8)
    phase[300:400] = ph.TAXI
    alt = np.full(n, 3000.0)
    alt[:92] += 60.0  # 60 ft higher until second 91: the window from second 271 reaches it (3060 -> 2950 = -110), the window from the band start (300) does not
    alt[270:] -= 50.0
    ias = np.where(phase == ph.TAXI, 0.0, 100.0)
    (b,) = d3.band_facts(phase, ias, ias, alt, ias, 0.0, CFG)
    assert b["pre"] == pytest.approx(alt[271] - alt[91]) and b["pre"] <= -100 and b["class"] == "down-level"


def test_flights_without_data_do_not_break_it():
    nan = np.full(50, np.nan)
    f = d3.diagnose_flight(nan, nan, nan, CFG)
    assert f["bands"] == [] and f["ias_never_40"] == 0 and f["ias_missing_share"] == 1.0
    e = d3.diagnose_flight(np.zeros(0), np.zeros(0), np.zeros(0), CFG)
    assert e["rows"] == 0 and e["bands"] == []
    n = 400
    assert d3.diagnose_flight(np.full(n, 1000.0), np.full(n, 30.0), np.zeros(n), CFG)["ias_never_40"] == 1
    assert d3.diagnose_flight(np.full(n, 1000.0), np.full(n, 100.0), np.zeros(n), CFG)["ias_never_40"] == 0


def test_summarize_counts_flights_once_and_bands_by_class():
    b = lambda cls, t=0, a=0, l=0, dead=1.0, med=0.0: {"T": t, "A": a, "L": l, "class": cls, "len_s": 40, "at": 0.5, "dead": dead, "ias_med": med, "next": "CRUISE", "prev": "CRUISE"}  # noqa: E731
    fa = {1: {"bands": [b("level", a=1), b("level", a=1, t=1)], "ias_never_40": 0, "ias_missing_share": 0.0, "ias_zero_share": 0.0},
          2: {"bands": [b("stop-go", a=1, dead=0.0, med=3.0)], "ias_never_40": 1, "ias_missing_share": 0.8, "ias_zero_share": 0.1},
          3: {"bands": [], "ias_never_40": 0, "ias_missing_share": 0.0, "ias_zero_share": 0.9}}
    s = d3.summarize(fa, [1, 2, 3])
    assert (s["n_flights"], s["flights_with_suspect"], s["flights_A"], s["flights_T"], s["flights_L"], s["flights_T_or_A"], s["n_bands"]) == (3, 2, 2, 1, 0, 2, 3)
    assert s["bands_by_class"] == {"level": 2, "stop-go": 1} and s["flights_by_class"]["level"] == 1 and s["flights_by_class"]["stop-go"] == 1
    assert s["dead_by_class"]["level"] == 2 and s["slow_by_class"]["stop-go"] == 0 and s["flags_by_class"]["level"] == {"T": 1, "A": 2, "L": 0}
    assert (s["ias_never_40"], s["ias_mostly_missing"], s["ias_mostly_zero"]) == (1, 1, 1)
    assert d3.summarize({}, [])["n_bands"] == 0


# ------------------------------------------------------------------------------------------ the run on the fake world
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("diag3world")
    w = make_world(root / "w", n_parts=6, flights_per_part=8, n_extra=2, seed=35, length=(80, 200))
    bc.build(parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path, splits_path=w.splits_path,
             channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0, require_outside_repo=False, log=lambda m: None)
    return w


def args(w, tmp_path, **kw):
    a = dict(cache_dir=w.cache_dir, header_path=w.header_path, splits_path=w.splits_path, channels_path=w.channels_path, config_path=tmp_path / "cfg_round2.yaml",
             constants_path=REPO / "configs/plan_constants.yaml", rule3_path=tmp_path / "rule3.json", out_path=tmp_path / "diag3.json", n=5, first_n=FIRST_N, second_n=SECOND_N,
             log=lambda m="": None)
    a.update(kw)
    return a


def test_run_reads_only_the_rule3_flights_and_writes_a_report(world, tmp_path, monkeypatch):
    rule3_run(world, tmp_path)
    opened = []
    real = ng.NgafidStore.load
    monkeypatch.setattr(ng.NgafidStore, "load", lambda self, mi: (opened.append(int(mi)), real(self, mi))[1])
    lines = []
    cfgp = tmp_path / "cfg_round2.yaml"
    before = cfgp.read_text()
    out = d3.run(**args(world, tmp_path, log=lines.append))
    r = json.loads((tmp_path / "rule3.json").read_text())
    assert sorted(opened) == sorted(r["sample"]["ids"]) and not set(opened) & set(world.holdout)
    assert out["cell"] == {"VSPD_LEVEL_FPM": r["chosen"]["VSPD_LEVEL_FPM"], "TREND_S": r["chosen"]["TREND_S"]}
    assert json.loads((tmp_path / "diag3.json").read_text()) == out and cfgp.read_text() == before
    text = "\n".join(lines)
    assert "Phase diagnosis, part 3" in text and "class" in text and "Written:" in text
    assert out["summary"]["n_flights"] == 5


def test_run_uses_the_cell_that_rule3_chose(world, tmp_path):
    rule3_run(world, tmp_path)
    r = json.loads((tmp_path / "rule3.json").read_text())
    r["chosen"].update({"VSPD_LEVEL_FPM": 200, "TREND_S": 60})
    (tmp_path / "rule3.json").write_text(json.dumps(r))
    out = d3.run(**args(world, tmp_path))
    assert out["cell"] == {"VSPD_LEVEL_FPM": 200, "TREND_S": 60}
    assert out["rule3_sha256"] == __import__("data.stats", fromlist=["x"]).sha256_file(tmp_path / "rule3.json")


def test_run_stops_without_the_rule3_result_or_with_another_sample(world, tmp_path):
    round2_config(tmp_path)
    with pytest.raises(r3.Stop, match="is missing"):
        d3.run(**args(world, tmp_path))
    rule3_run(world, tmp_path)
    r = json.loads((tmp_path / "rule3.json").read_text())
    r["sample"]["ids"] = r["sample"]["ids"][:-1] + [r["sample"]["ids"][0]]
    (tmp_path / "rule3.json").write_text(json.dumps(r))
    with pytest.raises(r3.Stop, match="not the list"):
        d3.run(**args(world, tmp_path))
    (tmp_path / "rule3.json").write_text(json.dumps({**r, "schema": "x"}))
    with pytest.raises(r3.Stop, match="not a Rule P3 result"):
        d3.run(**args(world, tmp_path))


def test_run_stops_on_a_revision_2_file_and_on_a_holdout_flight_in_dev(world, tmp_path):
    rule3_run(world, tmp_path)
    cfgp = tmp_path / "cfg_rev2.yaml"
    cfgp.write_text((tmp_path / "cfg_round2.yaml").read_text().replace("  CONFIRM_S: 15 ", "  LOGIC_REV: 2\n  GROUND_CONFIRM_S: 30\n  TREND_S: 30\n  CONFIRM_S: 15 "), encoding="utf-8")
    with pytest.raises(r3.Stop, match="revision 2 already"):
        d3.run(**args(world, tmp_path, config_path=cfgp))
    bad = tmp_path / "splits.json"
    d = json.loads(Path(world.splits_path).read_text())
    d["dev"] = list(d["dev"]) + [d["holdout"][0]]
    bad.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(Exception):
        d3.run(**args(world, tmp_path, splits_path=bad))
