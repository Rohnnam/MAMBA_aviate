"""P2.7 to P2.9 and gate G2.7. Tests of data/ncmapss.py, data/ncmapss_analysis.py, and scripts/build_ncmapss_cache.py.

A fake DS02 file (tests/p2_ncworld.py) has the layout of the real file. No real data is read.

G2.7  The N-CMAPSS segment count equals the number of unique (unit, cycle) pairs.
      Model inputs do not contain theta or X_v.
Also tested: the block mean (the last block holds the remaining rows), the order of segments, the statistics come from
TRAIN units only (a change in an EVAL unit does not change them), the build resumes after a stop, and the build stops
for each condition that its docstring lists.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from data import ncmapss as nc
from data import ncmapss_analysis as na
from data import stats as st
from scripts import build_ncmapss_cache as bn

try:
    from tests.p2_ncworld import T_VAR, W_VAR, XS_VAR, XV_VAR, make_nc_world
except ImportError:  # pragma: no cover
    from p2_ncworld import T_VAR, W_VAR, XS_VAR, XV_VAR, make_nc_world

REPO = Path(__file__).resolve().parents[1]


def run_build(w, **kw):
    args = dict(
        h5_path=w.h5_path, splits_path=w.splits_path, constants_path=w.constants_path, cache_dir=w.cache_dir,
        manifest_path=w.manifest_path, stats_path=w.stats_path, root=w.root, require_outside_repo=False, log=lambda m: None,
    )
    args.update(kw)
    return bn.build(**args)


def blocks_ref(x, f=10):
    """Block mean written as a plain loop. The last block holds the remaining rows."""
    return np.array([x[i : i + f].mean(axis=0) for i in range(0, len(x), f)])


def rewrite_h5(w, fn):
    """Change the H5 file, then bring the splits file's checksum up to date."""
    with h5py.File(w.h5_path, "r+") as f:
        fn(f)
    import hashlib

    sp = json.loads(w.splits_path.read_text())
    sp["sha256"] = hashlib.sha256(w.h5_path.read_bytes()).hexdigest()
    w.splits_path.write_text(json.dumps(sp))


@pytest.fixture()
def world(tmp_path):
    return make_nc_world(tmp_path / "w", seed=3)


# ------------------------------------------------------------------------------------------ small functions
def test_block_mean_matches_a_loop_for_every_remainder():
    rng = np.random.default_rng(0)
    for f in (1, 3, 10):
        for t in (1, 2, 9, 10, 11, 19, 20, 21, 57):
            x = rng.normal(size=(t, 3))
            got = nc.block_mean(x, f)
            assert got.shape == (nc.n_blocks(t, f), 3) == (-(-t // f), 3)
            assert np.allclose(got, blocks_ref(x, f), rtol=1e-12, atol=1e-12)
    assert nc.block_mean(np.zeros((0, 4)), 10).shape == (0, 4)
    assert nc.block_mean(np.arange(30.0).reshape(30, 1), 10).ravel().tolist() == [4.5, 14.5, 24.5]
    with pytest.raises(ValueError):
        nc.block_mean(np.zeros((3, 1)), 0)
    with pytest.raises(ValueError):
        nc.block_mean(np.zeros(3), 2)


def test_downsample_constant_comes_from_the_plan_constants(constants):
    assert nc.load_downsample() == constants["NCMAPSS_DOWNSAMPLE"] == 10


def test_segment_runs():
    unit = np.array([1, 1, 1, 1, 2, 2, 1, 3])
    cycle = np.array([1, 1, 2, 2, 1, 1, 7, 1])
    s, e, u, c = nc.segment_runs(unit, cycle)
    assert s.tolist() == [0, 2, 4, 6, 7] and e.tolist() == [2, 4, 6, 7, 8]
    assert u.tolist() == [1, 1, 2, 1, 3] and c.tolist() == [1, 2, 1, 7, 1]
    with pytest.raises(ValueError, match="two separate runs"):
        nc.segment_runs([1, 1, 2, 1], [1, 1, 2, 1])
    with pytest.raises(ValueError):
        nc.segment_runs([1, 1], [1])
    with pytest.raises(ValueError, match="outside"):
        nc.segment_runs([1], [nc.MAX_CYCLE])
    assert nc.segment_runs([], [])[0].size == 0


def test_normalize_is_float32_and_floors_the_std():
    x = np.array([[1.0, 5.0], [3.0, 5.0]])
    z = nc.normalize(x, [2.0, 5.0], [1.0, 0.0])
    assert z.dtype == np.float32 and np.isfinite(z).all()
    assert np.allclose(z[:, 0], [-1.0, 1.0]) and np.all(z[:, 1] == 0.0)


def test_load_splits_checks_the_units(tmp_path):
    p = tmp_path / "s.json"
    good = {"subset": "DS02", "file": "f", "sha256": "0", "dev_units": [1, 2, 3], "train_units": [1, 2], "val_units": [3], "eval_units": [9]}
    p.write_text(json.dumps(good))
    assert nc.load_splits(p)["subset"] == "DS02"
    p.write_text(json.dumps({**good, "eval_units": [3]}))
    with pytest.raises(ValueError, match="disjoint"):
        nc.load_splits(p)
    p.write_text(json.dumps({**good, "dev_units": [1, 2]}))
    with pytest.raises(ValueError, match="dev_units"):
        nc.load_splits(p)
    p.write_text(json.dumps({k: v for k, v in good.items() if k != "sha256"}))
    with pytest.raises(KeyError):
        nc.load_splits(p)
    assert nc.split_of_unit(good) == {1: 0, 2: 0, 3: 1, 9: 2}


# ------------------------------------------------------------------------------------------ G2.7
def test_g27_segment_count_equals_the_number_of_unique_unit_cycle_pairs(world):
    m = run_build(world)
    with h5py.File(world.h5_path, "r") as f:
        pairs = set()
        for part in ("dev", "test"):
            a = np.asarray(f[f"A_{part}"][()]).astype(np.int64)
            pairs |= set(map(tuple, a[:, :2].tolist()))
    store = nc.NcmapssStore(world.cache_dir, world.splits_path)
    assert store.n_segments == len(pairs) == m["n_segments"] == m["n_unique_unit_cycle_pairs"] == world.n_unique
    got = set(zip(store.arrays["unit"].tolist(), store.arrays["cycle"].tolist()))
    assert got == pairs and len(got) == store.n_segments  # no pair twice


def test_g27_model_inputs_do_not_contain_theta_or_xv(world):
    run_build(world)
    store = nc.NcmapssStore(world.cache_dir, world.splits_path)
    assert set(store.arrays) == set(nc.MODEL_KEYS)
    assert not any("theta" in k or k in ("x_v", "t") for k in store.arrays)
    assert store.w_names == ["alt", "Mach", "TRA", "T2"] and len(store.x_s_names) == 14
    assert not set(store.channels) & (set(["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod"]) | set(["T40", "P30", "P45", "W21", "phi"]))
    # by value: no column of the model arrays equals a column of theta or X_v (the fake data are random, so no chance match)
    an = na.load_analysis(world.cache_dir, world.splits_path)
    model_cols = np.concatenate([store.arrays["w"], store.arrays["x_s"]], axis=1).T
    other_cols = np.concatenate([an["theta"], an["x_v"]], axis=1).T
    for mc in model_cols:
        for oc in other_cols:
            assert not np.allclose(mc, oc)
    # and in every batch the dataset code makes: see tests/test_p2_datasets.py


def test_g27_model_loader_does_not_import_or_open_the_analysis_file(world):
    run_build(world)
    code = (
        "import sys, builtins, numpy as np\n"
        "from data import ncmapss as nc\n"
        "assert 'data.ncmapss_analysis' not in sys.modules\n"
        "opened = []\n"
        "ro = builtins.open\n"
        "def spy(f, *a, **k):\n"
        "    opened.append(str(f)); return ro(f, *a, **k)\n"
        "builtins.open = spy\n"
        f"s = nc.NcmapssStore({str(world.cache_dir)!r}, {str(world.splits_path)!r})\n"
        "[s.segment(i) for i in range(s.n_segments)]\n"
        "assert not [p for p in opened if 'analysis' in p], opened\n"
        "assert 'data.ncmapss_analysis' not in sys.modules\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
    # the store works with no analysis file present
    (world.cache_dir / nc.file_names("DS02")[1]).unlink()
    assert nc.NcmapssStore(world.cache_dir, world.splits_path).n_segments == world.n_unique


# ------------------------------------------------------------------------------------------ contents
def test_segments_equal_the_independent_block_means_of_the_raw_rows(world):
    run_build(world)
    store = nc.NcmapssStore(world.cache_dir, world.splits_path)
    order = sorted(world.truth)
    assert [(int(store.arrays["unit"][i]), int(store.arrays["cycle"][i])) for i in range(store.n_segments)] == order  # unit, then cycle
    split = nc.split_of_unit(world.splits)
    for i, key in enumerate(order):
        t = world.truth[key]
        s = store.segment(i)
        assert s.w.dtype == np.float32 and s.x_s.dtype == np.float32
        assert s.w.shape == (-(-t["n"] // 10), 4) and s.x_s.shape == (-(-t["n"] // 10), 14)
        assert np.array_equal(s.w, blocks_ref(t["w"]).astype(np.float32))
        assert np.array_equal(s.x_s, blocks_ref(t["x_s"]).astype(np.float32))
        assert (s.unit, s.cycle, s.fc, s.hs, s.y, s.n_raw) == (key[0], key[1], t["fc"], t["hs"], t["y"], t["n"])
        assert s.split == split[key[0]]
        assert store.key(i) == key[0] * nc.MAX_CYCLE + key[1]


def test_unit_order_in_the_file_does_not_change_the_cache(tmp_path):
    w = make_nc_world(tmp_path / "w", seed=8, shuffle_units=True)
    run_build(w)
    store = nc.NcmapssStore(w.cache_dir, w.splits_path)
    assert [(int(u), int(c)) for u, c in zip(store.arrays["unit"], store.arrays["cycle"])] == sorted(w.truth)
    for i, key in enumerate(sorted(w.truth)):
        assert np.array_equal(store.segment(i).w, blocks_ref(w.truth[key]["w"]).astype(np.float32))


@pytest.mark.parametrize("layout", ["cycle_major", "shuffled_cycles"])
@pytest.mark.parametrize("chunk_rows", [500_000, 15])
def test_row_layout_in_the_file_does_not_change_the_cache(tmp_path, layout, chunk_rows):
    """Units interleaved, cycles out of order, and reads cut into small pieces give the same segments."""
    w = make_nc_world(tmp_path / "w", seed=9, layout=layout)
    run_build(w, chunk_rows=chunk_rows)
    store = nc.NcmapssStore(w.cache_dir, w.splits_path)
    assert [(int(u), int(c)) for u, c in zip(store.arrays["unit"], store.arrays["cycle"])] == sorted(w.truth)
    for i, key in enumerate(sorted(w.truth)):
        t = w.truth[key]
        s = store.segment(i)
        assert np.array_equal(s.w, blocks_ref(t["w"]).astype(np.float32)) and np.array_equal(s.x_s, blocks_ref(t["x_s"]).astype(np.float32))
        assert (s.y, s.fc, s.hs, s.n_raw) == (t["y"], t["fc"], t["hs"], t["n"])
    an = na.load_analysis(w.cache_dir, w.splits_path)
    for i, key in enumerate(sorted(w.truth)):
        assert np.array_equal(an["theta_cycle_mean"][i], w.truth[key]["theta"].mean(axis=0))


def test_store_api(world):
    run_build(world)
    store = nc.NcmapssStore(world.cache_dir, world.splits_path)
    assert store.units("train") == [2, 5, 18, 20] and store.units("val") == [10, 16] and store.units("eval") == [11, 14, 15]
    tr, va, ev = (store.indices(s) for s in ("train", "val", "eval"))
    assert len(tr) + len(va) + len(ev) == store.n_segments
    assert not set(tr) & set(va) and not set(tr) & set(ev) and not set(va) & set(ev)
    assert store.downsample == 10


def test_analysis_file_has_theta_and_xv_on_the_same_blocks(world):
    run_build(world)
    an = na.load_analysis(world.cache_dir, world.splits_path)
    store = nc.NcmapssStore(world.cache_dir, world.splits_path)
    assert np.array_equal(an["offsets"], store.offsets) and np.array_equal(an["unit"], store.arrays["unit"])
    assert np.array_equal(an["cycle"], store.arrays["cycle"])
    for i, key in enumerate(sorted(world.truth)):
        t = world.truth[key]
        s, e = int(an["offsets"][i]), int(an["offsets"][i + 1])
        assert np.array_equal(an["x_v"][s:e], blocks_ref(t["x_v"]).astype(np.float32))
        assert np.array_equal(an["theta"][s:e], blocks_ref(t["theta"]).astype(np.float32))
        assert np.array_equal(an["theta_cycle_mean"][i], t["theta"].mean(axis=0))  # mean of the raw rows
    assert [str(v) for v in an["theta_names"]][:2] == ["fan_eff_mod", "fan_flow_mod"]


def test_analysis_loader_errors(world, tmp_path):
    with pytest.raises(FileNotFoundError):
        na.load_analysis(world.cache_dir, world.splits_path)
    with pytest.raises(FileNotFoundError):
        nc.NcmapssStore(world.cache_dir, world.splits_path)
    run_build(world)
    p = world.cache_dir / nc.file_names("DS02")[0]
    with np.load(p) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["theta"] = np.zeros((2, 2))  # an array that must not be in the model file
    nc.write_bytes_atomic(p, nc.npz_bytes_arrays(arrays))
    with pytest.raises(ValueError, match="unexpected arrays"):
        nc.NcmapssStore(world.cache_dir, world.splits_path)


# ------------------------------------------------------------------------------------------ statistics (TRAIN units only)
def test_stats_come_from_train_units_only(world):
    run_build(world)
    r = st.read_stats(world.stats_path)
    store = nc.NcmapssStore(world.cache_dir, world.splits_path)
    assert r["kind"] == "ncmapss_train" and r["train_groups"] == [2, 5, 18, 20]
    keys = {u * nc.MAX_CYCLE + c for (u, c) in world.truth if u in (2, 5, 18, 20)}
    assert set(r["train_flight_ids"]) == keys
    assert all(k // nc.MAX_CYCLE in (2, 5, 18, 20) for k in r["train_flight_ids"])
    assert r["channels"] == store.channels
    x = np.concatenate([np.concatenate([store.segment(i).w, store.segment(i).x_s], axis=1) for i in store.indices("train")]).astype(np.float64)
    assert r["n_valid"] == [x.shape[0]] * 18
    assert np.allclose(r["mean"], x.mean(axis=0), rtol=1e-10, atol=1e-9)
    assert np.allclose(r["std"], x.std(axis=0), rtol=1e-9, atol=1e-9)


def test_r15_changing_val_or_eval_data_does_not_change_the_statistics(tmp_path):
    w = make_nc_world(tmp_path / "w", seed=4)
    run_build(w)
    ref = st.read_stats(w.stats_path)
    ref_model = (w.cache_dir / nc.file_names("DS02")[0]).read_bytes()

    def change(f):
        for part, units in (("dev", (10, 16)), ("test", (11, 14, 15))):
            a = np.asarray(f[f"A_{part}"][()])
            rows = np.isin(a[:, 0], units)
            for k in ("W", "X_s"):
                d = f[f"{k}_{part}"]
                x = d[()]
                x[rows] += 123.0
                d[...] = x

    rewrite_h5(w, change)
    for p in (w.cache_dir / "_parts").glob("*.npz"):
        p.unlink()
    run_build(w, force_stats=True)  # --force: the source checksums in the file differ now
    new = st.read_stats(w.stats_path)
    for k in ("mean", "std"):
        assert np.array_equal(new[k], ref[k])  # the numbers did not move
    assert new["n_valid"] == ref["n_valid"] and new["train_flight_ids"] == ref["train_flight_ids"]
    assert (w.cache_dir / nc.file_names("DS02")[0]).read_bytes() != ref_model  # while the cache did


def test_existing_different_stats_file_is_kept_without_force(world):
    run_build(world)
    d = json.loads(world.stats_path.read_text())
    d["mean"][0] += 1
    world.stats_path.write_text(json.dumps(d, indent=1) + "\n")
    before = world.stats_path.read_bytes()
    with pytest.raises(bn.Stop, match="--force"):
        run_build(world)
    assert world.stats_path.read_bytes() == before
    run_build(world, force_stats=True)
    assert st.read_stats(world.stats_path)["mean"][0] != pytest.approx(d["mean"][0])


# ------------------------------------------------------------------------------------------ manifest
def test_manifest(world):
    m = run_build(world)
    assert json.loads(world.manifest_path.read_text()) == m
    assert m["schema"] == nc.MANIFEST_SCHEMA and m["subset"] == "DS02" and m["downsample"] == 10
    for key in ("model", "analysis"):
        f = m["files"][key]
        p = world.cache_dir / f["name"]
        assert f["bytes"] == p.stat().st_size and f["sha256"] == nc.sha256_file(p)
    assert m["h5"]["sha256"] == world.splits["sha256"] and m["splits"]["sha256"] == nc.sha256_file(world.splits_path)
    assert m["n_raw_rows"] == sum(t["n"] for t in world.truth.values())
    assert m["n_steps"] == sum(-(-t["n"] // 10) for t in world.truth.values())
    ps = m["per_split"]
    assert ps["train"]["units"] == [2, 5, 18, 20] and ps["val"]["units"] == [10, 16] and ps["eval"]["units"] == [11, 14, 15]
    assert sum(v["n_segments"] for v in ps.values()) == m["n_segments"]
    assert m["checks"]["max_abs_theta_deviation_from_cycle_mean"] < 1e-12  # theta is constant in a cycle (up to rounding of the mean)
    assert m["stats"]["sha256"] == nc.sha256_file(world.stats_path)
    assert m["names"]["T"][0] == "fan_eff_mod"
    assert m["units"]["10"]["split"] == "val" and m["units"]["11"]["split"] == "eval"
    assert any("segments" in ln for ln in bn.summary_lines(m))


def test_files_are_the_same_after_a_second_run(world):
    m1 = run_build(world)
    before = {p.name: p.read_bytes() for p in world.cache_dir.glob("*.npz")}
    m2 = run_build(world)
    assert m1 == m2
    assert before == {p.name: p.read_bytes() for p in world.cache_dir.glob("*.npz")}
    assert not list(world.cache_dir.rglob("*.tmp"))


# ------------------------------------------------------------------------------------------ resume
def test_resume_after_a_stop_does_the_remaining_units_only_and_gives_the_same_files(tmp_path):
    a = make_nc_world(tmp_path / "a", seed=5)
    b = make_nc_world(tmp_path / "b", seed=5)
    real = bn.process_unit
    calls = []

    def stopper(f, part, unit, *args, **kw):
        calls.append(unit)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return real(f, part, unit, *args, **kw)

    bn.process_unit = stopper
    try:
        with pytest.raises(KeyboardInterrupt):
            run_build(a)
    finally:
        bn.process_unit = real
    assert not a.manifest_path.exists()
    done = sorted(p.stem for p in (a.cache_dir / "_parts").glob("*.npz"))
    assert len(done) == 4

    again = []

    def counter(f, part, unit, *args, **kw):
        again.append(unit)
        return real(f, part, unit, *args, **kw)

    bn.process_unit = counter
    try:
        ma = run_build(a)
    finally:
        bn.process_unit = real
    assert len(again) == 9 - 4 and not set(f"unit{u}" for u in again) & set(done)  # the finished units were not read again
    mb = run_build(b)
    assert ma["files"] == mb["files"] and ma["n_segments"] == mb["n_segments"]
    for name in (nc.file_names("DS02")):
        assert (a.cache_dir / name).read_bytes() == (b.cache_dir / name).read_bytes()
    assert a.stats_path.read_bytes() == b.stats_path.read_bytes()


def test_a_work_file_of_another_h5_file_is_not_used(world):
    run_build(world)
    ref = (world.cache_dir / nc.file_names("DS02")[0]).read_bytes()
    p = bn.part_path(world.cache_dir, 2)
    got = bn.load_part(p, "wrong signature")
    assert got is None
    # damage a work file: it is made again
    p.write_bytes(b"not a zip")
    assert bn.load_part(p, "x") is None
    run_build(world)
    assert (world.cache_dir / nc.file_names("DS02")[0]).read_bytes() == ref


def test_cache_files_appear_only_through_the_temp_name(world, monkeypatch):
    def boom(src, dst):
        raise OSError("stop between write and rename")

    monkeypatch.setattr(nc.__dict__["write_bytes_atomic"].__globals__["os"], "replace", boom)
    with pytest.raises(OSError):
        run_build(world)
    assert not list(world.cache_dir.rglob("*.npz"))
    monkeypatch.undo()
    assert run_build(world)["n_segments"] == world.n_unique


# ------------------------------------------------------------------------------------------ stops
def test_stop_when_the_h5_checksum_differs(world):
    sp = json.loads(world.splits_path.read_text())
    sp["sha256"] = "0" * 64
    world.splits_path.write_text(json.dumps(sp))
    with pytest.raises(bn.Stop, match="sha256"):
        run_build(world)
    assert not list(world.cache_dir.rglob("*.npz"))
    # the check can be skipped on request
    assert run_build(world, check_h5_sha=False)["n_segments"] == world.n_unique


def test_stop_when_the_h5_file_is_missing(world):
    world.h5_path.unlink()
    with pytest.raises(bn.Stop, match="missing"):
        run_build(world)


def test_stop_when_the_units_differ_from_the_splits_file(world):
    sp = json.loads(world.splits_path.read_text())
    sp["eval_units"] = [11, 14]
    world.splits_path.write_text(json.dumps(sp))
    with pytest.raises(bn.Stop, match="eval_units"):
        run_build(world)
    sp["eval_units"] = [11, 14, 15]
    sp["dev_units"] = [2, 5, 10, 16, 18]
    sp["train_units"] = [2, 5, 18]
    world.splits_path.write_text(json.dumps(sp))
    with pytest.raises(bn.Stop, match="dev_units"):
        run_build(world)


def test_stop_when_the_rows_of_a_cycle_are_not_together(world):
    def scramble(f):
        a = f["A_dev"][()]
        u = a[0, 0]
        c3 = np.flatnonzero((a[:, 0] == u) & (a[:, 1] == 3))
        a[c3[0], 1] = 1  # one row of cycle 3 now says cycle 1: cycle 1 is in two separate runs
        f["A_dev"][...] = a

    rewrite_h5(world, scramble)
    with pytest.raises(bn.Stop, match="separate runs"):
        run_build(world)


@pytest.mark.parametrize("what,match", [("Y", "Y changes"), ("Fc", "Fc or hs"), ("hs", "Fc or hs")])
def test_stop_when_a_label_changes_inside_a_cycle(world, what, match):
    dev_units = set(world.splits["dev_units"])
    u, c = next(k for k in sorted(world.truth) if k[0] in dev_units and world.truth[k]["n"] >= 2)  # a cycle with two rows or more

    def change(f):
        a = f["A_dev"][()]
        last = np.flatnonzero((a[:, 0] == u) & (a[:, 1] == c))[-1]
        if what == "Y":
            y = f["Y_dev"][()]
            y[last] += 1
            f["Y_dev"][...] = y
        else:
            col = {"Fc": 2, "hs": 3}[what]
            a[last, col] += 2
            f["A_dev"][...] = a

    rewrite_h5(world, change)
    with pytest.raises(bn.Stop, match=match):
        run_build(world)


@pytest.mark.parametrize("name", ["W_dev", "X_s_dev", "X_v_dev", "T_dev", "Y_dev", "X_s_test"])
def test_stop_when_a_value_is_not_finite(world, name):
    def poison(f):
        x = f[name][()]
        x[0, 0] = np.nan
        f[name][...] = x

    rewrite_h5(world, poison)
    with pytest.raises(bn.Stop, match="not finite"):
        run_build(world)


def test_stop_when_a_model_name_is_also_a_theta_name(world):
    def rename(f):
        names = [v.decode() for v in f["X_s_var"][()]]
        names[0] = "fan_eff_mod"
        del f["X_s_var"]
        f.create_dataset("X_s_var", data=np.array([v.encode() for v in names]))

    rewrite_h5(world, rename)
    with pytest.raises(bn.Stop, match="theta or X_v"):
        run_build(world)


def test_stop_when_a_var_is_missing_or_a_var_is_wrong(world):
    def wrong(f):
        del f["A_var"]
        f.create_dataset("A_var", data=np.array([b"unit", b"cyc", b"Fc", b"hs"]))

    rewrite_h5(world, wrong)
    with pytest.raises(bn.Stop, match="A_var"):
        run_build(world)

    def drop(f):
        del f["W_var"]

    rewrite_h5(world, drop)
    with pytest.raises(bn.Stop, match="W_var"):
        run_build(world)


def test_stop_when_a_has_the_wrong_shape_or_non_integer_values(world):
    def frac(f):
        a = f["A_dev"][()]
        a[3, 1] += 0.5
        f["A_dev"][...] = a

    rewrite_h5(world, frac)
    with pytest.raises(bn.Stop, match="whole numbers"):
        run_build(world)


def test_cache_directory_guards(world, tmp_path):
    missing = tmp_path / "nowhere" / "ncmapss"
    with pytest.raises(bn.Stop, match="does not exist"):
        run_build(world, cache_dir=missing, require_outside_repo=True)
    inside = world.root / "data/cache/ncmapss"
    with pytest.raises(bn.Stop, match="inside the repository"):
        run_build(world, cache_dir=inside, require_outside_repo=True)


# ------------------------------------------------------------------------------------------ added after mutation testing
def replace_dataset(f, name, data):
    del f[name]
    f.create_dataset(name, data=data)


def rewrite_model_file(w, fn):
    p = w.cache_dir / nc.file_names("DS02")[0]
    with np.load(p) as z:
        arrays = {k: z[k] for k in z.files}
    fn(arrays)
    nc.write_bytes_atomic(p, nc.npz_bytes_arrays(arrays))


def test_segment_runs_rejects_a_negative_cycle():
    with pytest.raises(ValueError, match="outside"):
        nc.segment_runs([1, 1], [-1, -1])


@pytest.mark.parametrize("tr,va,ev,dev", [([1, 2], [2], [9], [1, 2]), ([1, 2], [3], [2], [1, 2, 3]), ([1, 2], [3], [3], [1, 2, 3])])
def test_every_pair_of_unit_lists_must_be_disjoint(tmp_path, tr, va, ev, dev):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"subset": "DS02", "file": "f", "sha256": "0", "dev_units": dev, "train_units": tr, "val_units": va, "eval_units": ev}))
    with pytest.raises(ValueError, match="disjoint"):
        nc.load_splits(p)


def test_normalize_divides_by_the_std():
    z = nc.normalize(np.array([[1.0], [3.0]]), [2.0], [2.0])
    assert z.ravel().tolist() == [-0.5, 0.5]


def test_store_and_analysis_loaders_say_what_is_wrong(world):
    with pytest.raises(FileNotFoundError, match="build_ncmapss_cache"):
        na.load_analysis(world.cache_dir, world.splits_path)
    with pytest.raises(FileNotFoundError, match="build_ncmapss_cache"):
        nc.NcmapssStore(world.cache_dir, world.splits_path)
    run_build(world)
    # a missing array
    rewrite_model_file(world, lambda a: a.pop("hs"))
    with pytest.raises(ValueError, match="missing arrays"):
        nc.NcmapssStore(world.cache_dir, world.splits_path)
    # the analysis file: a missing array, then an extra array
    p = world.cache_dir / nc.file_names("DS02")[1]
    with np.load(p) as z:
        arrays = {k: z[k] for k in z.files}
    nc.write_bytes_atomic(p, nc.npz_bytes_arrays({k: v for k, v in arrays.items() if k != "theta"}))
    with pytest.raises(ValueError, match="missing arrays"):
        na.load_analysis(world.cache_dir, world.splits_path)
    nc.write_bytes_atomic(p, nc.npz_bytes_arrays({**arrays, "extra": np.zeros(2)}))
    with pytest.raises(ValueError, match="unexpected arrays"):
        na.load_analysis(world.cache_dir, world.splits_path)


@pytest.mark.parametrize(
    "what",
    ["offsets_longer", "offsets_not_from_zero", "offsets_short_at_the_end", "x_s_has_fewer_steps"],
)
def test_store_stops_when_the_offsets_or_the_arrays_do_not_fit(world, what):
    run_build(world)

    def damage(a):
        if what == "offsets_longer":
            a["offsets"] = np.append(a["offsets"], a["offsets"][-1])
        elif what == "offsets_not_from_zero":
            a["offsets"] = a["offsets"].copy()
            a["offsets"][0] = 1
        elif what == "offsets_short_at_the_end":
            a["offsets"] = a["offsets"].copy()
            a["offsets"][-1] -= 1
        else:
            a["x_s"] = a["x_s"][:-1]

    rewrite_model_file(world, damage)
    with pytest.raises(ValueError, match="do not match|different numbers"):
        nc.NcmapssStore(world.cache_dir, world.splits_path)


@pytest.mark.parametrize("var", ["W_var", "X_s_var"])
@pytest.mark.parametrize("other", ["X_v_var", "T_var"])
def test_stop_when_a_model_name_is_also_a_theta_or_xv_name(world, var, other):
    def rename(f):
        names = [v.decode() for v in f[var][()]]
        names[1] = [v.decode() for v in f[other][()]][2]
        replace_dataset(f, var, np.array([v.encode() for v in names]))

    rewrite_h5(world, rename)
    with pytest.raises(bn.Stop, match="theta or X_v"):
        run_build(world)


@pytest.mark.parametrize("bad", ["five_columns", "one_dimension"])
def test_stop_when_a_has_the_wrong_shape(world, bad):
    def change(f):
        a = f["A_dev"][()]
        replace_dataset(f, "A_dev", np.hstack([a, a[:, :1]]) if bad == "five_columns" else a[:, 0])

    rewrite_h5(world, change)
    with pytest.raises(bn.Stop, match=r"expected \(rows, 4\)"):
        run_build(world)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_stop_when_a_has_a_value_that_is_not_finite(world, value):
    def poison(f):
        a = f["A_dev"][()]
        a[3, 1] = value
        f["A_dev"][...] = a

    rewrite_h5(world, poison)
    with pytest.raises(bn.Stop, match="A_dev has values that are not finite"):
        run_build(world)


def test_stop_when_y_has_two_columns(world):
    def two(f):
        y = f["Y_dev"][()]
        replace_dataset(f, "Y_dev", np.hstack([y, y]))

    rewrite_h5(world, two)
    with pytest.raises(bn.Stop, match="Y has shape"):
        run_build(world)


def test_a_y_with_one_dimension_is_accepted(world):
    ref = run_build(world)
    ref_bytes = (world.cache_dir / nc.file_names("DS02")[0]).read_bytes()
    for f in world.cache_dir.glob("*.npz"):
        f.unlink()
    import shutil

    shutil.rmtree(world.cache_dir / bn.PARTS_DIR)

    def flat(f):
        replace_dataset(f, "Y_dev", f["Y_dev"][()][:, 0])
        replace_dataset(f, "Y_test", f["Y_test"][()][:, 0])

    rewrite_h5(world, flat)
    m = run_build(world, force_stats=True)
    assert (world.cache_dir / nc.file_names("DS02")[0]).read_bytes() == ref_bytes
    assert m["n_segments"] == ref["n_segments"]


def test_theta_deviation_inside_a_cycle_is_measured_and_recorded(world):
    dev_units = set(world.splits["dev_units"])
    u, c = next(k for k in sorted(world.truth) if k[0] in dev_units and world.truth[k]["n"] >= 2)
    n = world.truth[(u, c)]["n"]

    def bump(f):
        a = f["A_dev"][()]
        rows = np.flatnonzero((a[:, 0] == u) & (a[:, 1] == c))
        t = f["T_dev"][()]
        t[rows[0], 4] += 0.25
        f["T_dev"][...] = t

    rewrite_h5(world, bump)
    m = run_build(world)
    assert m["checks"]["max_abs_theta_deviation_from_cycle_mean"] == pytest.approx(0.25 * (1 - 1 / n), rel=1e-9)
    an = na.load_analysis(world.cache_dir, world.splits_path)
    i = sorted(world.truth).index((u, c))
    assert an["theta_cycle_mean"][i, 4] == pytest.approx(world.truth[(u, c)]["theta"][:, 4].mean() + 0.25 / n, rel=1e-12, abs=1e-12)


def test_manifest_numbers_equal_an_independent_count(world):
    m = run_build(world)
    sp = world.splits
    for name in ("train", "val", "eval"):
        keys = [k for k in world.truth if k[0] in sp[f"{name}_units"]]
        assert m["per_split"][name]["n_segments"] == len(keys)
        assert m["per_split"][name]["n_steps"] == sum(-(-world.truth[k]["n"] // 10) for k in keys)
    for u in sorted({k[0] for k in world.truth}):
        ks = [k for k in world.truth if k[0] == u]
        info = m["units"][str(u)]
        assert info["n_cycles"] == len(ks)
        assert info["cycle_min"] == min(c for _, c in ks) and info["cycle_max"] == max(c for _, c in ks)
        assert info["y_min"] == min(world.truth[k]["y"] for k in ks) and info["y_max"] == max(world.truth[k]["y"] for k in ks)
        assert info["fc_values"] == sorted({world.truth[k]["fc"] for k in ks}) and info["hs_values"] == sorted({world.truth[k]["hs"] for k in ks})
    assert info["y_min"] != info["y_max"] and info["cycle_min"] != info["cycle_max"]  # the last unit is a real test of min against max


def test_names_in_the_files_are_the_names_in_the_h5_file(world):
    run_build(world)
    store = nc.NcmapssStore(world.cache_dir, world.splits_path)
    an = na.load_analysis(world.cache_dir, world.splits_path)
    assert store.w_names == W_VAR and store.x_s_names == XS_VAR and store.channels == W_VAR + XS_VAR
    assert [str(v) for v in an["x_v_names"]] == XV_VAR and [str(v) for v in an["theta_names"]] == T_VAR


def test_adjacent_groups_cut_where_rows_are_not_touching_or_the_chunk_is_full():
    runs = [(0, 5, 1), (5, 10, 2), (12, 15, 3), (15, 20, 4)]
    assert bn.adjacent_groups(runs, 100) == [[(0, 5, 1), (5, 10, 2)], [(12, 15, 3), (15, 20, 4)]]
    assert bn.adjacent_groups(runs, 5) == [[(0, 5, 1)], [(5, 10, 2)], [(12, 15, 3), (15, 20, 4)]]
    assert bn.adjacent_groups([(5, 10, 2), (0, 5, 1)], 100) == [[(0, 5, 1), (5, 10, 2)]]  # file order, whatever the input order
    assert bn.adjacent_groups([], 10) == []


def test_part_signature_depends_on_everything_the_part_depends_on():
    base = bn.part_signature("h", 10, 2, "dev")
    assert base == bn.part_signature("h", 10, 2, "dev")
    for other in (("h2", 10, 2, "dev"), ("h", 5, 2, "dev"), ("h", 10, 3, "dev"), ("h", 10, 2, "test")):
        assert bn.part_signature(*other) != base


def test_load_part_ignores_every_kind_of_damaged_work_file(world):
    run_build(world)
    p = bn.part_path(world.cache_dir, 2)
    sig = bn.part_signature(world.splits["sha256"], 10, 2, "dev")
    good = p.read_bytes()
    assert bn.load_part(p, sig) is not None
    p.write_bytes(good[: len(good) // 2])  # a zip cut in half
    assert bn.load_part(p, sig) is None
    p.write_bytes(nc.npz_bytes_arrays({"cycle": np.arange(3)}))  # a zip without the signature
    assert bn.load_part(p, sig) is None
    assert bn.load_part(world.cache_dir / "nowhere.npz", sig) is None


def test_a_new_downsample_does_not_reuse_the_old_work_files(world):
    run_build(world)
    c = world.constants_path
    c.write_text(c.read_text(encoding="utf-8").replace("NCMAPSS_DOWNSAMPLE: 10", "NCMAPSS_DOWNSAMPLE: 5"), encoding="utf-8")
    m = run_build(world, force_stats=True)
    assert m["downsample"] == 5
    store = nc.NcmapssStore(world.cache_dir, world.splits_path)
    assert store.downsample == 5
    for i, key in enumerate(sorted(world.truth)):
        assert np.array_equal(store.segment(i).w, blocks_ref(world.truth[key]["w"], 5).astype(np.float32))


def test_stop_when_a_unit_loses_a_segment(world, monkeypatch):
    real = bn.process_unit

    def lossy(*a, **k):
        got = real(*a, **k)
        got["unit"] = got["unit"][:-1]
        return got

    monkeypatch.setattr(bn, "process_unit", lossy)
    with pytest.raises(bn.Stop, match="segments made"):
        run_build(world)
