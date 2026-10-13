"""P2.14, the final check. Tests of scripts/phase_sheet.py (AltMSL sheets of the 20 review flights, with the phase bands) on a fake NGAFID world.

Tested: the split into sheets, what one panel draws (trace, field elevation, the H_CRUISE_MIN_FT line, the bands and their codes), that a sheet shows
nothing but AltMSL and no verdict, the order of the panels, that the sheets use the flights, the phases and the settings of the round
(and stop if they do not), that HOLDOUT flights are never opened, and that nothing is replaced without --force or deleted with it.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from data import ngafid as ng
from data import phases as ph
from data import stats as st
from scripts import build_ngafid_cache as bc
from scripts import make_phase_plots as mp
from scripts import phase_sheet as sh

try:
    from tests.p2_round1 import ROUND1_TH, round1_config
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_round1 import ROUND1_TH, round1_config
    from p2_world import make_world

REPO = Path(__file__).resolve().parents[1]
NOLOG = lambda m: None  # noqa: E731


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("sheetworld")
    w = make_world(root / "w", n_parts=6, flights_per_part=8, n_extra=2, seed=31, length=(60, 160))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=NOLOG,
    )
    return w


@pytest.fixture(autouse=True)
def stub_plot_and_draw(request, monkeypatch):
    """The review plots are stubbed (the sheets only need meta.json). The sheet drawing is stubbed too, unless a test asks for `real_draw`."""
    calls = []
    request.node.sheet_calls = calls
    monkeypatch.setattr(mp, "plot_flight", lambda path, *a, **k: Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + b"p" * 6000))
    if "real_draw" in request.fixturenames:
        return

    class FakeFig:
        def __init__(self, title):
            self.title = title

    def fake_draw(panels, cfg, title):
        calls.append({"panels": panels, "cfg": cfg, "title": title})
        return FakeFig(title)

    monkeypatch.setattr(sh, "draw_sheet", fake_draw)
    monkeypatch.setattr(sh, "png_bytes", lambda fig: b"\x89PNG\r\n\x1a\n" + fig.title.encode().ljust(3000, b"."))  # the same sheet gives the same bytes


@pytest.fixture()
def real_draw():
    return True


def make_round2(world, tmp_path, **cfg_kw):
    """Round 1 and round 2 review plots (stubbed images, real meta.json) in tmp_path/pv. Returns (pv, the round 2 settings file)."""
    pv = tmp_path / "pv"
    base = dict(
        out_base=pv, cache_dir=world.cache_dir, header_path=world.header_path, splits_path=world.splits_path, channels_path=world.channels_path,
        manifest_path=world.manifest_path, constants_path=REPO / "configs/plan_constants.yaml", log=NOLOG,
    )
    mp.run(round_no=1, config_path=round1_config(tmp_path, name="cfg_round1.yaml"), **base)
    cfg2 = round1_config(tmp_path, round_no=2, name="cfg_round2.yaml")
    mp.run(round_no=2, config_path=cfg2, **base)
    return pv, cfg2


def run_sheet(world, pv, cfg, round_no=2, **kw):
    args = dict(
        round_no=round_no, out_base=pv, cache_dir=world.cache_dir, header_path=world.header_path, splits_path=world.splits_path,
        channels_path=world.channels_path, config_path=cfg, log=NOLOG,
    )
    args.update(kw)
    return sh.run(**args)


def cfg_of(**kw):
    th = dict(ROUND1_TH)
    th.update(kw)
    return ph.PhaseConfig.from_thresholds(th)


# ------------------------------------------------------------------------------------------ layout
def test_split_sheets():
    assert sh.split_sheets(20) == [(0, 10), (10, 20)]
    assert sh.split_sheets(13) == [(0, 10), (10, 13)]
    assert sh.split_sheets(10) == [(0, 10)] and sh.split_sheets(1) == [(0, 1)] and sh.split_sheets(0) == []
    assert (sh.COLS, sh.ROWS, sh.PER_SHEET) == (2, 5, 10)
    assert sh.sheet_name(1) == "altmsl_sheet_1.png" and sh.sheet_name(2) == "altmsl_sheet_2.png"


def test_field_elevation_is_the_median_of_the_first_window_and_nan_without_altmsl():
    cfg = cfg_of(FIELD_WINDOW_S=60)
    alt = np.concatenate([np.full(30, 100.0), np.full(30, 120.0), np.full(200, 900.0)])
    assert sh.field_elevation(alt, cfg) == 110.0
    assert sh.field_elevation(alt, cfg_of(FIELD_WINDOW_S=20)) == 100.0  # the window of the settings, not a fixed number
    alt2 = alt.copy()
    alt2[:10] = np.nan
    assert sh.field_elevation(alt2, cfg) == 120.0  # NaN is skipped
    assert np.isnan(sh.field_elevation(np.full(100, np.nan), cfg))


# ------------------------------------------------------------------------------------------ one panel
def synthetic_flight():
    n = 600
    alt = np.concatenate([np.full(100, 850.0), np.linspace(850, 4000, 200), np.full(200, 4000.0), np.linspace(4000, 850, 100)])
    phase = np.concatenate([np.full(100, 0), np.full(20, 1), np.full(160, 2), np.full(200, 3), np.full(100, 4), np.full(20, 5)]).astype(np.int8)
    assert len(alt) == len(phase) == n
    return alt, phase


def test_panel_draws_trace_lines_bands_and_codes():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alt, phase = synthetic_flight()
    cfg = cfg_of(H_CRUISE_MIN_FT=700)
    fig, ax = plt.subplots()
    sh.draw_panel(ax, 7, 12345, alt, phase, cfg)
    lines = ax.get_lines()
    trace = [ln for ln in lines if len(ln.get_xdata()) == len(alt)]
    assert len(trace) == 1 and np.array_equal(trace[0].get_ydata(), alt) and np.allclose(trace[0].get_xdata(), np.arange(len(alt)) / 60.0)
    hl = {round(float(ln.get_ydata()[0])): ln.get_linestyle() for ln in lines if len(ln.get_xdata()) == 2}
    assert hl == {850: "-", 850 + 700: "-."}  # field elevation solid, +H_CRUISE_MIN_FT dash-dot
    runs = ph.phase_segments(phase)
    assert len(ax.patches) == len(runs) == 6
    for patch, (pid, s, e) in zip(ax.patches, runs):
        assert np.isclose(patch.get_x(), s / 60.0) and np.isclose(patch.get_x() + patch.get_width(), e / 60.0)
        assert np.allclose(matplotlib.colors.to_rgb(patch.get_facecolor()[:3]), matplotlib.colors.to_rgb(mp.PHASE_COLOURS[ph.PHASES[pid]]))
    assert ax.get_xlim() == (0.0, len(alt) / 60.0)
    assert ax.get_title(loc="left") == "07   Master Index 12345   10 min"
    codes = sorted(t.get_text() for t in ax.texts)
    # a band gets its code only if it is at least max(30 s, 5% of the flight) long: TAKEOFF (20 s) and APPROACH_LANDING (20 s) do not
    assert codes == sorted(["TAXI", "CLIMB", "CRUISE", "DESC"]) and ax.get_ylabel() == "AltMSL (ft)"
    plt.close(fig)


def test_a_band_gets_its_code_only_from_30_seconds_and_5_percent_of_the_flight():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def codes_of(n, lengths):
        """A flight of n seconds made of bands of the given lengths (phases 0, 1, 2 ...). The codes drawn on the panel."""
        phase = np.concatenate([np.full(m, i) for i, m in enumerate(lengths)]).astype(np.int8)
        assert len(phase) == n
        fig, ax = plt.subplots()
        sh.draw_panel(ax, 1, 1, np.full(n, 900.0), phase, cfg_of())
        out = sorted(t.get_text() for t in ax.texts)
        plt.close(fig)
        return out

    # a short flight (200 s): 5% is 10 s, so the 30 s floor decides. TAKEOFF (20 s) is too short for a code, CLIMB (40 s) is long enough.
    assert codes_of(200, [140, 20, 40]) == sorted([mp.PHASE_CODES["TAXI"], mp.PHASE_CODES["CLIMB"]])
    # a long flight (1200 s): 5% is 60 s, so the 5% decides. TAKEOFF (40 s) is too short for a code, CLIMB (exactly 60 s) is long enough.
    assert codes_of(1200, [1100, 40, 60]) == sorted([mp.PHASE_CODES["TAXI"], mp.PHASE_CODES["CLIMB"]])
    # one second less than the limit: no code
    assert codes_of(1200, [1101, 40, 59]) == [mp.PHASE_CODES["TAXI"]]


def test_panel_line_follows_the_settings_and_survives_a_trace_without_altmsl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alt, phase = synthetic_flight()
    for hcm in (500, 1000):
        fig, ax = plt.subplots()
        sh.draw_panel(ax, 1, 1, alt, phase, cfg_of(H_CRUISE_MIN_FT=hcm))
        ys = sorted(round(float(ln.get_ydata()[0])) for ln in ax.get_lines() if len(ln.get_xdata()) == 2)
        assert ys == [850, 850 + hcm]
        plt.close(fig)
    fig, ax = plt.subplots()
    sh.draw_panel(ax, 2, 2, np.full(len(phase), np.nan), phase, cfg_of())
    assert [ln for ln in ax.get_lines() if len(ln.get_xdata()) == 2] == []  # no field elevation, no lines
    assert len(ax.patches) == 6
    plt.close(fig)


def test_sheet_has_only_altmsl_panels_row_by_row_and_no_verdict(real_draw):
    import matplotlib

    matplotlib.use("Agg")
    alt, phase = synthetic_flight()
    cfg = cfg_of()
    panels = [(k, 1000 + k, alt, phase) for k in range(1, 8)]  # 7 panels: 3 of the 10 places stay empty
    fig = sh.draw_sheet(panels, cfg, "Round 2: AltMSL with the phase bands, flights 1 to 7 of 7")
    assert len(fig.axes) == 10 and [a.get_visible() for a in fig.axes] == [True] * 7 + [False] * 3
    # row by row: place 1 top left, place 2 top right, place 3 second row left ...
    titles = [a.get_title(loc="left") for a in fig.axes[:7]]
    assert [t[:2] for t in titles] == [f"{k:02d}" for k in range(1, 8)]
    pos = [a.get_position() for a in fig.axes[:4]]
    assert pos[0].x0 < pos[1].x0 and np.isclose(pos[0].y0, pos[1].y0) and pos[2].y1 < pos[0].y0 and np.isclose(pos[0].x0, pos[2].x0)
    text = " ".join(t.get_text() for t in fig.texts) + " ".join(a.get_title(loc="left") + a.get_ylabel() + a.get_xlabel() for a in fig.axes)
    assert "PASS" not in text and "FAIL" not in text and "IAS" not in text and "VSpd" not in text and "verdict" not in text.lower()
    assert all(a.get_ylabel() == "AltMSL (ft)" for a in fig.axes[:7])
    assert "H_CRUISE_MIN_FT" in text and "Round 2" in text
    assert fig.get_size_inches().tolist() == list(sh.FIG_INCHES)
    # one legend with the six phases, in the order of ph.PHASES
    assert len(fig.legends) == 1 and [t.get_text() for t in fig.legends[0].get_texts()] == list(ph.PHASES)
    import matplotlib.pyplot as plt

    plt.close(fig)


# ------------------------------------------------------------------------------------------ the run
def test_run_writes_two_sheets_and_a_record(world, tmp_path, real_draw):
    pv, cfg2 = make_round2(world, tmp_path)
    sheets = run_sheet(world, pv, cfg2)
    out = pv / "round2"
    meta = json.loads((out / "meta.json").read_text())
    assert [s["file"] for s in sheets] == ["altmsl_sheet_1.png", "altmsl_sheet_2.png"]
    import matplotlib.image as mpimg

    for s in sheets:
        raw = (out / s["file"]).read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 20000 and st.sha256_file(out / s["file"]) == s["sha256"]
        img = mpimg.imread(out / s["file"])
        assert img.shape[:2] == (1250, 1600) and float(img.std()) > 0.05
    rec = json.loads((out / "altmsl_sheets.json").read_text())
    assert rec["schema"] == "phase_sheet/1" and rec["round"] == 2 and rec["sheets"] == sheets
    assert rec["config_sha256"] == st.sha256_file(cfg2) == meta["config"]["sha256"] and rec["meta_sha256"] == st.sha256_file(out / "meta.json")
    assert [s["plots"] for s in sheets] == [list(range(1, 11)), list(range(11, 21))]
    assert sheets[0]["master_index"] + sheets[1]["master_index"] == meta["selection"]
    assert sorted(p.name for p in out.glob("*.png") if not p.name.startswith("plot_")) == ["altmsl_sheet_1.png", "altmsl_sheet_2.png"]
    assert "PASS" not in (out / "altmsl_sheets.json").read_text()


def test_each_panel_gets_the_raw_altmsl_and_the_phases_a_batch_holds(world, tmp_path, request):
    pv, cfg2 = make_round2(world, tmp_path)
    run_sheet(world, pv, cfg2)
    calls = request.node.sheet_calls
    meta = json.loads((pv / "round2/meta.json").read_text())
    assert len(calls) == 2 and [len(c["panels"]) for c in calls] == [10, 10]
    panels = calls[0]["panels"] + calls[1]["panels"]
    assert [p[0] for p in panels] == list(range(1, 21)) and [p[1] for p in panels] == meta["selection"]
    cfg = ph.load_phase_config(cfg2)
    assert all(c["cfg"] == cfg for c in calls)
    from data import datasets as dsm

    c = world.channels
    d = dsm.NgafidDataset(ng.NgafidStore(world.cache_dir, world.header_path, world.splits_path, world.channels_path), meta["selection"], np.zeros(len(c)), np.ones(len(c)), cfg)
    for k, mi, alt, phase in panels:
        x = world.truth[mi]
        want = np.where(np.isfinite(x[:, c.index("AltMSL")]), x[:, c.index("AltMSL")], np.nan).astype(np.float64)
        assert np.array_equal(alt, want, equal_nan=True) and np.array_equal(phase, d.item(mi)["phase"]), (k, mi)
    assert "flights 1 to 10 of 20" in calls[0]["title"] and "flights 11 to 20 of 20" in calls[1]["title"]
    assert all("Round 2" in c["title"] and st.sha256_file(cfg2)[:12] in c["title"] for c in calls)


def test_a_round_of_13_flights_makes_two_sheets_of_10_and_3(world, tmp_path, request):
    pv, cfg2 = make_round2(world, tmp_path)
    p = pv / "round2/meta.json"
    d = json.loads(p.read_text())
    d["flights"], d["selection"] = d["flights"][:13], d["selection"][:13]
    p.write_text(json.dumps(d))
    sheets = run_sheet(world, pv, cfg2)
    assert [len(s["plots"]) for s in sheets] == [10, 3] and sheets[1]["plots"] == [11, 12, 13]
    assert "flights 11 to 13 of 13" in request.node.sheet_calls[1]["title"]


def test_holdout_flights_are_never_opened(world, tmp_path):
    pv, cfg2 = make_round2(world, tmp_path)
    work = tmp_path / "w"
    shutil.copytree(world.root, work, symlinks=True)
    cache = work / "data/cache/ngafid"
    for mi in world.holdout:
        (cache / f"{mi}.npz").unlink()  # if the script tried to read one, it would fail
    run_sheet(world, pv, cfg2, cache_dir=cache, header_path=work / "data/raw/ngafid/2days/flight_header.csv", splits_path=work / "data/splits/ngafid_splits.json")
    assert (pv / "round2/altmsl_sheet_2.png").is_file()


def test_a_dev_list_with_a_holdout_flight_stops_and_so_does_a_non_dev_flight_in_meta(world, tmp_path):
    pv, cfg2 = make_round2(world, tmp_path)
    work = tmp_path / "w"
    shutil.copytree(world.root, work, symlinks=True)
    sp = work / "data/splits/ngafid_splits.json"
    d = json.loads(sp.read_text())
    d["dev"] = sorted(d["dev"] + d["holdout"][:1])
    sp.write_text(json.dumps(d))
    with pytest.raises(sh.Stop, match="HOLDOUT"):
        run_sheet(world, pv, cfg2, cache_dir=work / "data/cache/ngafid", header_path=work / "data/raw/ngafid/2days/flight_header.csv", splits_path=sp)
    p = pv / "round2/meta.json"
    m = json.loads(p.read_text())
    m["selection"][3] = m["flights"][3]["master_index"] = int(world.holdout[0])
    p.write_text(json.dumps(m))
    with pytest.raises(sh.Stop, match="not DEV flights"):
        run_sheet(world, pv, cfg2)
    assert not list((pv / "round2").glob("altmsl_*"))


# ------------------------------------------------------------------------------------------ the sheets are those of the round
def snapshot(d):
    return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir())}


def test_stops_without_meta_or_with_another_round(world, tmp_path):
    pv, cfg2 = make_round2(world, tmp_path)
    with pytest.raises(sh.Stop, match="meta.json is missing"):
        run_sheet(world, pv, cfg2, round_no=3)
    p = pv / "round2/meta.json"
    m = json.loads(p.read_text())
    m["round"] = 1
    p.write_text(json.dumps(m))
    with pytest.raises(sh.Stop, match="not the meta file of round 2"):
        run_sheet(world, pv, cfg2)
    m["round"], m["schema"] = 2, "other/1"
    p.write_text(json.dumps(m))
    with pytest.raises(sh.Stop, match="not the meta file of round 2"):
        run_sheet(world, pv, cfg2)


def test_stops_if_the_settings_file_is_not_the_one_of_the_plots(world, tmp_path):
    pv, cfg2 = make_round2(world, tmp_path)
    before = snapshot(pv / "round2")
    cfg2.write_text(cfg2.read_text(encoding="utf-8").replace("CONFIRM_S: 10", "CONFIRM_S: 15"), encoding="utf-8")
    with pytest.raises(sh.Stop, match="not the file that the plots of round 2 were made with"):
        run_sheet(world, pv, cfg2)
    assert snapshot(pv / "round2") == before  # nothing written


@pytest.mark.parametrize("what", ["runs", "rows"])
def test_stops_if_the_phases_are_not_the_runs_in_meta(world, tmp_path, what):
    pv, cfg2 = make_round2(world, tmp_path)
    p = pv / "round2/meta.json"
    m = json.loads(p.read_text())
    if what == "runs":
        m["flights"][4]["runs"][0][2] += 1
    else:
        m["flights"][4]["rows"] += 1
    p.write_text(json.dumps(m))
    before = snapshot(pv / "round2")
    with pytest.raises(sh.Stop, match=r"plot 05 \(Master Index \d+\) are not the runs in meta.json"):
        run_sheet(world, pv, cfg2)
    assert snapshot(pv / "round2") == before


def test_stops_if_the_flights_of_meta_are_not_in_order(world, tmp_path):
    pv, cfg2 = make_round2(world, tmp_path)
    p = pv / "round2/meta.json"
    m = json.loads(p.read_text())
    m["flights"][0], m["flights"][1] = m["flights"][1], m["flights"][0]
    p.write_text(json.dumps(m))
    with pytest.raises(sh.Stop, match="not 1 to 20 in the order of the selection"):
        run_sheet(world, pv, cfg2)
    m["flights"][0], m["flights"][1] = m["flights"][1], m["flights"][0]
    m["selection"] = m["selection"][::-1]
    p.write_text(json.dumps(m))
    with pytest.raises(sh.Stop, match="order of the selection"):
        run_sheet(world, pv, cfg2)


# ------------------------------------------------------------------------------------------ nothing of the user's is replaced or deleted
def test_sheets_are_not_made_again_without_force_and_force_deletes_nothing(world, tmp_path):
    pv, cfg2 = make_round2(world, tmp_path)
    out = pv / "round2"
    run_sheet(world, pv, cfg2)
    (out / "notes.txt").write_text("keep me")
    review = out / "review.md"
    review.write_text(review.read_text() + "\nmy own note\n", encoding="utf-8")
    first = snapshot(out)
    with pytest.raises(sh.Stop, match="already holds 3 sheet files. Use --force"):
        run_sheet(world, pv, cfg2)
    assert snapshot(out) == first
    run_sheet(world, pv, cfg2, force=True)
    assert snapshot(out) == first  # same names, same bytes, nothing else touched
    assert (out / "notes.txt").read_text() == "keep me" and "my own note" in review.read_text()
    (out / "altmsl_sheet_2.png").unlink()
    with pytest.raises(sh.Stop, match="already holds 2 sheet files"):
        run_sheet(world, pv, cfg2)  # even a part of the set blocks without --force


def test_the_sheets_do_not_depend_on_the_review_file(world, tmp_path):
    pv, cfg2 = make_round2(world, tmp_path)
    out = pv / "round2"
    r = out / "review.md"
    r.write_text(r.read_text().replace("| |", "| FAIL |", 1), encoding="utf-8")
    run_sheet(world, pv, cfg2)  # works with verdicts in the file
    assert (out / "altmsl_sheet_1.png").is_file()
    r.unlink()
    run_sheet(world, pv, cfg2, force=True)  # and without the file
    assert not r.exists()
