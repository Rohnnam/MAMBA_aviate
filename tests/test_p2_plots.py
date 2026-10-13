"""P2.12 to P2.14 and gate G2.5 (the counting). Tests of scripts/make_phase_plots.py on a fake NGAFID world.

Tested: the selection (seed 0, DEV only, the same flights in round 2), the files (20 plots, review.md, meta.json), the phase runs in
meta.json against an independent computation, that HOLDOUT flights are never opened, that a review with a verdict is never overwritten,
that plots are not replaced without --force, round 2 rules, and the counting of PASS and FAIL.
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

try:
    from tests.p2_round1 import ROUND1_TEXT, round1_config
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_round1 import ROUND1_TEXT, round1_config
    from p2_world import make_world

REPO = Path(__file__).resolve().parents[1]
NOLOG = lambda m: None  # noqa: E731


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("plotworld")
    w = make_world(root / "w", n_parts=6, flights_per_part=8, n_extra=2, seed=31, length=(60, 160))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=NOLOG,
    )
    return w


@pytest.fixture(autouse=True)
def stub_plot(request, monkeypatch):
    """Drawing 20 plots takes seconds. Only the tests that ask for `real_plots` draw; the others record what would be drawn."""
    calls = []
    request.node.plot_calls = calls
    if "real_plots" in request.fixturenames:
        return

    def fake(path, k, mi, meta, alt, ias, vs, phase, cfg):
        calls.append({"k": k, "mi": mi, "alt": alt, "ias": ias, "vs": vs, "phase": phase, "cfg": cfg, "meta": meta})
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + f"{k} {mi} {len(phase)}".encode().ljust(6000, b"."))

    monkeypatch.setattr(mp, "plot_flight", fake)


@pytest.fixture()
def real_plots():
    return True


def run_plots(w, out_base, round_no=1, **kw):
    """The plots are about round 1: the config is the pinned round 1 file (tests/p2_round1.py), not the live file that FB2.1 changes."""
    args = dict(
        round_no=round_no, out_base=out_base, cache_dir=w.cache_dir, header_path=w.header_path, splits_path=w.splits_path,
        channels_path=w.channels_path, config_path=round1_config(Path(out_base).parent, name="cfg_round1.yaml"), manifest_path=w.manifest_path,
        constants_path=REPO / "configs/plan_constants.yaml", log=NOLOG,
    )
    args.update(kw)
    return mp.run(**args)


def fill(review, verdicts):
    """Write verdicts into the table of review.md (the 4th cell of the rows 1..n)."""
    lines = Path(review).read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) >= 4 and cells[0].isdigit():
            k = int(cells[0])
            cells[3] = verdicts[k - 1]
            line = "| " + " | ".join(cells) + " |"
        out.append(line)
    Path(review).write_text("\n".join(out) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------ the selection
def test_selection_is_the_seed_0_draw_from_the_sorted_dev_ids(world):
    sel = mp.select_flights(world.dev, 20)
    want = [int(i) for i in np.random.default_rng(0).choice(np.array(sorted(world.dev)), size=20, replace=False)]
    assert sel == want and len(set(sel)) == 20 and set(sel) <= set(world.dev) and not set(sel) & set(world.holdout)
    assert mp.select_flights(list(reversed(world.dev)), 20) == sel  # the order of the input does not matter
    assert mp.select_flights(world.dev, 20, seed=1) != sel
    with pytest.raises(mp.Stop, match="needed"):
        mp.select_flights(world.dev[:5], 20)


def test_review_constants_come_from_plan_constants():
    assert mp.load_review_constants(REPO / "configs/plan_constants.yaml") == (20, 18, 2)


# ------------------------------------------------------------------------------------------ the files
def test_round_1_writes_20_plots_a_review_template_and_meta(world, tmp_path, real_plots):
    meta = run_plots(world, tmp_path / "pv")
    out = tmp_path / "pv" / "round1"
    plots = sorted(out.glob("plot_*.png"))
    assert [p.name for p in plots] == [f"plot_{k:02d}_{mi}.png" for k, mi in enumerate(meta["selection"], 1)] and len(plots) == 20
    for p in plots:
        b = p.read_bytes()
        assert b[:8] == b"\x89PNG\r\n\x1a\n" and len(b) > 5000
    import matplotlib.image as mpimg

    img = mpimg.imread(plots[0])
    assert img.shape[:2] == (825, 1210) and float(img.std()) > 0.05  # not a blank page
    rows = mp.table_rows(out / "review.md")
    assert [k for k, _ in rows] == list(range(1, 21)) and all(v == "" for _, v in rows)
    text = (out / "review.md").read_text(encoding="utf-8")
    assert "P2.14" in text and all(str(mi) in text for mi in meta["selection"]) and "18 PASS or more of 20" in text
    assert not mp.review_has_verdicts(out / "review.md")  # the words "PASS or FAIL" in the instructions are not verdicts
    assert json.loads((out / "meta.json").read_text()) == meta
    assert meta["round"] == 1 and meta["seed"] == 0 and meta["n_flights"] == 20 and meta["pass_min"] == 18
    assert meta["config"]["sha256"] == st.sha256_file(tmp_path / "cfg_round1.yaml")
    assert meta["config"]["thresholds"]["CONFIRM_S"] == 10
    assert meta["cache_manifest_sha256"] == st.sha256_file(world.manifest_path)


def test_the_plot_gets_the_raw_traces_and_the_phases_a_batch_holds(world, tmp_path, request):
    meta = run_plots(world, tmp_path / "pv")
    calls = request.node.plot_calls
    assert [c["mi"] for c in calls] == meta["selection"] and [c["k"] for c in calls] == list(range(1, 21))
    cfg = ph.load_phase_config(round1_config(tmp_path, name="cfg_round1.yaml"))
    c = world.channels
    mean, std = np.zeros(len(c)), np.ones(len(c))
    from data import datasets as dsm

    d = dsm.NgafidDataset(ng.NgafidStore(world.cache_dir, world.header_path, world.splits_path, world.channels_path), meta["selection"], mean, std, cfg)
    for call in calls:
        x = world.truth[call["mi"]]
        for key, name in (("alt", "AltMSL"), ("ias", "IAS"), ("vs", "VSpd")):
            want = np.where(np.isfinite(x[:, c.index(name)]), x[:, c.index(name)], np.nan).astype(np.float64)
            assert np.array_equal(call[key], want, equal_nan=True), (call["mi"], name)
        assert np.array_equal(call["phase"], d.item(call["mi"])["phase"]) and call["cfg"] == cfg
        assert call["meta"].master_index == call["mi"]


def test_meta_phase_runs_equal_an_independent_computation(world, tmp_path):
    meta = run_plots(world, tmp_path / "pv")
    cfg = ph.load_phase_config(round1_config(tmp_path, name="cfg_round1.yaml"))
    c = world.channels
    for f in meta["flights"]:
        x = world.truth[f["master_index"]]
        cols = [np.where(np.isfinite(x[:, c.index(n)]), x[:, c.index(n)], np.nan) for n in ("AltMSL", "IAS", "VSpd")]
        want = ph.segment_phases(*cols, cfg)
        assert f["rows"] == len(x)
        assert f["runs"] == [[ph.PHASES[p], s, e] for p, s, e in ph.phase_segments(want)], f["master_index"]
        assert f["runs"][0][1] == 0 and f["runs"][-1][2] == len(x) and all(a[2] == b[1] for a, b in zip(f["runs"], f["runs"][1:]))


def test_holdout_flights_are_never_opened(world, tmp_path):
    work = tmp_path / "w"
    shutil.copytree(world.root, work, symlinks=True)
    cache = work / "data/cache/ngafid"
    for mi in world.holdout:
        (cache / f"{mi}.npz").unlink()  # if the script tried to read one, it would fail
    run_plots(world, tmp_path / "pv", cache_dir=cache, header_path=work / "data/raw/ngafid/2days/flight_header.csv", splits_path=work / "data/splits/ngafid_splits.json")
    assert len(list((tmp_path / "pv/round1").glob("plot_*.png"))) == 20


# ------------------------------------------------------------------------------------------ nothing of the user's is replaced
def test_plots_are_not_made_again_without_force_and_the_review_is_kept(world, tmp_path):
    run_plots(world, tmp_path / "pv")
    out = tmp_path / "pv/round1"
    review = out / "review.md"
    review.write_text(review.read_text() + "\nmy own note\n", encoding="utf-8")
    with pytest.raises(mp.Stop, match="--force"):
        run_plots(world, tmp_path / "pv")
    first = {p.name: p.read_bytes() for p in out.glob("plot_*.png")}
    run_plots(world, tmp_path / "pv", force=True)
    assert {p.name: p.read_bytes() for p in out.glob("plot_*.png")} == first  # same plots again
    assert "my own note" in review.read_text()  # the review file was not touched


def test_a_review_with_a_verdict_blocks_everything_even_with_force(world, tmp_path):
    run_plots(world, tmp_path / "pv")
    out = tmp_path / "pv/round1"
    fill(out / "review.md", ["PASS"] * 20)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    for force in (False, True):
        with pytest.raises(mp.Stop, match="already holds PASS or FAIL"):
            run_plots(world, tmp_path / "pv", force=force)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_force_deletes_nothing(world, tmp_path):
    run_plots(world, tmp_path / "pv")
    out = tmp_path / "pv/round1"
    (out / "notes.txt").write_text("keep me")
    (out / "plot_99_other.png").write_bytes(b"x")
    before = sorted(p.name for p in out.iterdir())
    run_plots(world, tmp_path / "pv", force=True)
    assert (out / "notes.txt").read_text() == "keep me" and (out / "plot_99_other.png").read_bytes() == b"x"
    assert sorted(p.name for p in out.iterdir()) == before


# ------------------------------------------------------------------------------------------ rounds
def phases_yaml_round(tmp_path, n):
    p = tmp_path / "phases.yaml"
    p.write_text(ROUND1_TEXT.replace("round: 1", f"round: {n}", 1), encoding="utf-8")
    return p


def test_round_must_match_the_round_in_phases_yaml(world, tmp_path):
    with pytest.raises(mp.Stop, match="says round 1"):
        run_plots(world, tmp_path / "pv", round_no=2)
    with pytest.raises(mp.Stop, match="says round 2"):
        run_plots(world, tmp_path / "pv", round_no=1, config_path=phases_yaml_round(tmp_path, 2))
    with pytest.raises(mp.Stop, match="1 to 2"):
        run_plots(world, tmp_path / "pv", round_no=3)
    with pytest.raises(mp.Stop, match="1 to 2"):
        run_plots(world, tmp_path / "pv", round_no=0)


def test_round_2_needs_round_1_and_shows_the_same_flights(world, tmp_path):
    cfg2 = phases_yaml_round(tmp_path, 2)
    with pytest.raises(mp.Stop, match="round1"):
        run_plots(world, tmp_path / "pv", round_no=2, config_path=cfg2)
    m1 = run_plots(world, tmp_path / "pv")
    m2 = run_plots(world, tmp_path / "pv", round_no=2, config_path=cfg2)
    assert m1["selection"] == m2["selection"] and m2["round"] == 2
    assert (tmp_path / "pv/round2/review.md").is_file() and (tmp_path / "pv/round1/review.md").is_file()
    # a round 1 that shows other flights stops round 2
    p = tmp_path / "pv/round1/meta.json"
    d = json.loads(p.read_text())
    d["selection"] = d["selection"][::-1]
    p.write_text(json.dumps(d))
    with pytest.raises(mp.Stop, match="differ from round 1"):
        run_plots(world, tmp_path / "pv", round_no=2, config_path=cfg2, force=True)


def test_dev_list_with_a_holdout_flight_stops(world, tmp_path):
    work = tmp_path / "w"
    shutil.copytree(world.root, work, symlinks=True)
    sp = work / "data/splits/ngafid_splits.json"
    d = json.loads(sp.read_text())
    d["dev"] = sorted(d["dev"] + d["holdout"][:1])
    sp.write_text(json.dumps(d))
    with pytest.raises(mp.Stop, match="HOLDOUT"):
        run_plots(world, tmp_path / "pv", cache_dir=work / "data/cache/ngafid", header_path=work / "data/raw/ngafid/2days/flight_header.csv", splits_path=sp)


# ------------------------------------------------------------------------------------------ G2.5: counting
def test_count_review(world, tmp_path):
    run_plots(world, tmp_path / "pv")
    out = tmp_path / "pv/round1"
    consts = REPO / "configs/plan_constants.yaml"
    with pytest.raises(mp.Stop, match="no PASS or FAIL: 01 \\(''\\), 02"):
        mp.count_review(round_no=1, out_base=tmp_path / "pv", constants_path=consts, log=NOLOG)
    fill(out / "review.md", ["PASS"] * 18 + ["FAIL"] * 2)
    r = mp.count_review(round_no=1, out_base=tmp_path / "pv", constants_path=consts, write=True, log=NOLOG)
    assert (r["n_pass"], r["n_fail"], r["g2_5"], r["pass_min"]) == (18, 2, "PASS", 18)
    assert json.loads((out / "result.json").read_text()) == r and r["review_md_sha256"] == st.sha256_file(out / "review.md")
    assert r["verdicts"]["19"] == "FAIL" and r["verdicts"]["18"] == "PASS"
    fill(out / "review.md", ["PASS"] * 17 + ["FAIL"] * 3)
    r = mp.count_review(round_no=1, out_base=tmp_path / "pv", constants_path=consts, log=NOLOG)
    assert (r["n_pass"], r["g2_5"]) == (17, "FAIL")
    fill(out / "review.md", ["pass"] * 3 + ["**PASS**"] * 2 + ["FAIL"] * 15)
    assert mp.count_review(round_no=1, out_base=tmp_path / "pv", constants_path=consts, log=NOLOG)["n_pass"] == 5  # case and bold are fine
    fill(out / "review.md", ["PASS"] * 19 + ["maybe"])
    with pytest.raises(mp.Stop, match="20 \\('maybe'\\)"):
        mp.count_review(round_no=1, out_base=tmp_path / "pv", constants_path=consts, log=NOLOG)


def test_count_review_stops_for_missing_or_doubled_rows(tmp_path):
    out = tmp_path / "pv/round1"
    out.mkdir(parents=True)
    consts = REPO / "configs/plan_constants.yaml"
    with pytest.raises(mp.Stop, match="missing"):
        mp.count_review(round_no=1, out_base=tmp_path / "pv", constants_path=consts, log=NOLOG)
    rows = "\n".join(f"| {k:02d} | f | 1 | PASS | |" for k in range(1, 20))
    (out / "review.md").write_text("| # | File | Master Index | PASS or FAIL | Note |\n|---|---|---|---|---|\n" + rows + "\n", encoding="utf-8")
    with pytest.raises(mp.Stop, match="expected the rows 1 to 20"):
        mp.count_review(round_no=1, out_base=tmp_path / "pv", constants_path=consts, log=NOLOG)
    (out / "review.md").write_text((out / "review.md").read_text() + "| 19 | f | 1 | FAIL | |\n| 20 | f | 1 | PASS | |\n", encoding="utf-8")
    with pytest.raises(mp.Stop, match="listed twice"):
        mp.count_review(round_no=1, out_base=tmp_path / "pv", constants_path=consts, log=NOLOG)


# ------------------------------------------------------------------------------------------ added after mutation testing
def test_table_rows_ignore_other_lines_and_accept_a_table_without_the_note_column(tmp_path):
    p = tmp_path / "review.md"
    rows = [f"| {k:02d} | f | {k} | PASS |" for k in range(1, 21)]  # four cells only
    p.write_text("# t\n\n| # | File | Master Index | PASS or FAIL |\n|---|---|---|---|\n" + "\n".join(rows) + "\n| | a stray row | | |\nsome text | with a bar\n", encoding="utf-8")
    assert [k for k, _ in mp.table_rows(p)] == list(range(1, 21))
    assert mp.read_verdicts(p, 20) == {k: "PASS" for k in range(1, 21)}


def test_one_verdict_is_enough_to_protect_the_review(world, tmp_path):
    run_plots(world, tmp_path / "pv")
    out = tmp_path / "pv/round1"
    text = (out / "review.md").read_text(encoding="utf-8").splitlines()
    i = next(n for n, line in enumerate(text) if line.startswith("| 07 |"))
    cells = [c.strip() for c in text[i].strip().strip("|").split("|")]
    cells[3] = "FAIL"
    text[i] = "| " + " | ".join(cells) + " |"
    (out / "review.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    assert mp.review_has_verdicts(out / "review.md")
    with pytest.raises(mp.Stop, match="already holds PASS or FAIL"):
        run_plots(world, tmp_path / "pv", force=True)


def test_an_infinite_value_is_a_gap_in_the_trace(world, tmp_path):
    work = tmp_path / "w"
    shutil.copytree(world.root, work, symlinks=True)
    cache = work / "data/cache/ngafid"
    store = ng.NgafidStore(cache, work / "data/raw/ngafid/2days/flight_header.csv", work / "data/splits/ngafid_splits.json", work / "configs/channels_ngafid.yaml")
    mi = sorted(store.dev)[0]
    x, ts = ng.read_cache_file(ng.cache_path(mi, cache))
    x = x.copy()
    c = store.channels
    x[5, c.index("AltMSL")] = np.inf
    x[6, c.index("IAS")] = -np.inf
    ng.write_bytes_atomic(ng.cache_path(mi, cache), ng.npz_bytes(x, ts))
    alt, ias, vs, phase = mp.flight_traces(store, mi, np.zeros(len(c)), np.ones(len(c)), ph.load_phase_config(round1_config(tmp_path, name="cfg_round1.yaml")))
    assert np.isnan(alt[5]) and np.isnan(ias[6]) and np.isfinite(alt[4]) and not np.isinf(np.concatenate([alt, ias, vs])).any()


def test_the_review_template_names_the_heights_of_its_round(tmp_path):
    sel, files = [11, 22], ["plot_01_11.png", "plot_02_22.png"]
    plan = mp.review_template(1, sel, files, {"round": 1, "sha256": "a" * 64, "pass_min": 18})
    assert "until about 300 ft above the field" in plan and "higher than 1000 ft above the field" in plan and "descends above 1000 ft" in plan
    same = mp.review_template(1, sel, files, {"round": 1, "sha256": "a" * 64, "pass_min": 18, "thresholds": {"H_TAKEOFF_MAX_FT": 300, "H_CRUISE_MIN_FT": 1000}})
    assert same == plan  # with the PLAN 4.4 values the text does not change
    r2 = mp.review_template(2, sel, files, {"round": 2, "sha256": "b" * 64, "pass_min": 18, "thresholds": {"H_TAKEOFF_MAX_FT": 300, "H_CRUISE_MIN_FT": 500}})
    assert "higher than 500 ft above the field" in r2 and "descends above 500 ft" in r2 and "1000 ft" not in r2 and "until about 300 ft" in r2
    (tmp_path / "review.md").write_text(r2, encoding="utf-8")
    assert mp.table_rows(tmp_path / "review.md") == [(1, ""), (2, "")] and not mp.review_has_verdicts(tmp_path / "review.md")
