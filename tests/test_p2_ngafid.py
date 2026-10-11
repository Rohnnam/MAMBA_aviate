"""P2.1, P2.2, P2.6 and the gates G2.1, G2.2. Tests of data/ngafid.py and scripts/build_ngafid_cache.py.

A fake NGAFID world (tests/p2_world.py) has the real layout and the real column names. No real data is read.

G2.1  The array from parquet equals the array from the cache (exact). Tested on every flight of the fake world.
G2.2  The model input has no NaN. The mask equals the original NaN positions.
Also tested: the build resumes after a stop and does not start again from the first part, the files and the manifest are
the same after a stop and a resume as after an uninterrupted build, damaged progress files are handled, the disk and
directory guards stop the script, and HOLDOUT flights get no sensor statistics (R14).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from data import ngafid as ng
from data.stats import STD_FLOOR
from scripts import build_ngafid_cache as bc

try:
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_world import make_world


def run_build(w, **kw):
    args = dict(
        parquet_dir=w.parquet_dir,
        cache_dir=w.cache_dir,
        manifest_path=w.manifest_path,
        header_path=w.header_path,
        splits_path=w.splits_path,
        channels_path=w.channels_path,
        root=w.root,
        min_free_start_gb=0.0,
        stop_free_gb=0.0,
        require_outside_repo=False,
        log=lambda m: None,
    )
    args.update(kw)
    return bc.build(**args)


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)


@pytest.fixture()
def world(tmp_path):
    return make_world(tmp_path / "w", n_parts=4, flights_per_part=6, n_extra=3, seed=1)


# ------------------------------------------------------------------------------------------ channels, splits, header
def test_channels_come_in_file_order_and_groups_cover_them():
    names, groups = ng.load_channels()
    assert len(names) == 23 and len(set(names)) == 23
    assert names[0] == "volt1" and names[-1] == "AltMSL"
    flat = sorted(i for v in groups.values() for i in v)
    assert flat == list(range(23))
    assert set(groups) == {"monitoring", "mixed", "operational"}
    assert "cluster" not in names and "timestep" not in names and "Master Index" not in names


def test_fold_split_is_train_plus_val_and_has_no_holdout(world):
    for kind in ("dev", "random"):
        for k in range(4):
            tr, va = ng.fold_split(world.splits, kind, k)
            assert set(tr) | set(va) == set(world.dev)
            assert not set(tr) & set(va)
            assert not (set(tr) | set(va)) & set(world.holdout)
    with pytest.raises(ValueError):
        ng.fold_split(world.splits, "other", 0)
    # the predefined folds and the RANDOM folds are not the same partition of DEV
    assert [ng.fold_split(world.splits, "dev", k)[1] for k in range(4)] != [ng.fold_split(world.splits, "random", k)[1] for k in range(4)]


def test_fold_split_stops_when_a_holdout_flight_is_in_a_fold(world):
    sp = json.loads(json.dumps(world.splits))
    sp["dev_folds"]["0"].append(sp["holdout"][0])
    with pytest.raises(AssertionError, match="HOLDOUT"):
        ng.fold_split(sp, "dev", 0)
    with pytest.raises(KeyError):
        ng.fold_split(world.splits, "dev", 9)


def test_header_checksum_is_checked(world):
    ng.load_header(world.header_path, world.splits)  # fine
    text = world.header_path.read_text()
    world.header_path.write_text(text.replace("issue 1", "issue 9", 1))
    with pytest.raises(ValueError, match="sha256"):
        ng.load_header(world.header_path, world.splits)


def test_header_gives_meta(world):
    h = ng.load_header(world.header_path, world.splits)
    assert set(h) == set(world.bench)
    for mi, m in h.items():
        assert m.master_index == mi and m.group_key == "predefined" and m.group_id == m.fold
        assert m.length == len(world.truth[mi])
        assert m.target_class == (m.class_id if m.before_after == 1 else 0)
        assert m.binary_label == m.before_after
        assert m.label == f"issue {m.class_id}"


# ------------------------------------------------------------------------------------------ parquet reading
def test_read_part_flights_matches_truth_including_shuffled_parts(world):
    seen = set()
    for part in ng.list_parts(world.parquet_dir):
        got = ng.read_part_flights(part, world.channels)
        for mi, (x, ts, info) in got.items():
            seen.add(mi)
            assert same(x, world.truth[mi]), mi
            assert np.array_equal(ts, world.truth_ts[mi])
            assert x.dtype == np.float32 and ts.dtype == np.int64
            assert info["ts_contiguous"] and not info["ts_duplicate"] and info["ts_first"] == 0
    assert seen == set(world.bench) | set(world.extra)


def test_read_part_flights_wanted_filter(world):
    part = ng.list_parts(world.parquet_dir)[1]
    all_ids = set(ng.read_part_flights(part, world.channels))
    pick = sorted(all_ids)[:2]
    got = ng.read_part_flights(part, world.channels, wanted=set(pick))
    assert set(got) == set(pick)
    assert ng.read_part_flights(part, world.channels, wanted={-5}) == {}
    assert set(int(i) for i in ng.part_flight_ids(part)) == all_ids


def test_missing_channel_column_is_an_error(world):
    part = ng.list_parts(world.parquet_dir)[0]
    with pytest.raises(Exception):
        ng.read_part_flights(part, world.channels + ["no such channel"])


def test_list_parts_is_natural_order(tmp_path):
    for n in (10, 2, 1):
        (tmp_path / f"part.{n}.parquet").write_bytes(b"")
    assert [p.name for p in ng.list_parts(tmp_path)] == ["part.1.parquet", "part.2.parquet", "part.10.parquet"]


def test_timestep_quirks_are_flagged_and_rows_sorted(tmp_path):
    w = make_world(tmp_path / "q", quirks={"gap": 1, "dup": 5}, seed=2)
    flags = {}
    for part in ng.list_parts(w.parquet_dir):
        for mi, (x, ts, info) in ng.read_part_flights(part, w.channels).items():
            flags[mi] = info
            assert same(x, w.truth[mi])
            assert np.all(np.diff(ts) >= 0)
    assert not flags[w.quirk_ids["gap"]]["ts_contiguous"]
    assert flags[w.quirk_ids["dup"]]["ts_duplicate"]
    assert not flags[w.quirk_ids["dup"]]["ts_contiguous"]


# ------------------------------------------------------------------------------------------ cache files
def test_npz_bytes_are_deterministic_and_loadable(tmp_path):
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    x[1, 1] = np.nan
    ts = np.arange(4, dtype=np.int64)
    a, b = ng.npz_bytes(x, ts), ng.npz_bytes(x.copy(), ts.copy())
    assert a == b
    p = tmp_path / "f.npz"
    ng.write_bytes_atomic(p, a)
    x2, ts2 = ng.read_cache_file(p)
    assert same(x2, x) and np.array_equal(ts2, ts)
    assert not list(tmp_path.glob("*.tmp"))
    with np.load(p, allow_pickle=False) as z:
        assert sorted(z.files) == ["timestep", "x"]


# ------------------------------------------------------------------------------------------ P2.2 and G2.2
def ffill_reference(x):
    out = x.copy()
    for c in range(x.shape[1]):
        last = np.nan
        for t in range(x.shape[0]):
            if np.isnan(out[t, c]):
                out[t, c] = last
            else:
                last = out[t, c]
    return out


def test_causal_ffill_matches_a_loop_and_is_causal():
    rng = np.random.default_rng(0)
    for _ in range(50):
        t, c = int(rng.integers(1, 40)), int(rng.integers(1, 6))
        x = rng.standard_normal((t, c)).astype(np.float32)
        x[rng.random((t, c)) < 0.4] = np.nan
        y = ng.causal_ffill(x)
        assert same(y, ffill_reference(x))
        k = int(rng.integers(1, t + 1))
        assert same(ng.causal_ffill(x[:k]), y[:k])  # a prefix gives the same prefix: no future value is used
    assert ng.causal_ffill(np.zeros((0, 3), dtype=np.float32)).shape == (0, 3)


def test_prepare_input_g22_no_nan_and_mask_equals_original_nan_positions(world):
    mean = np.arange(23, dtype=np.float64) * 10 + 3
    std = np.arange(23, dtype=np.float64) + 1
    n_with_nan = 0
    for mi in world.bench:
        raw = world.truth[mi]
        z, miss = ng.prepare_input(raw, mean, std)
        assert z.dtype == np.float32 and z.shape == raw.shape
        assert not np.isnan(z).any() and np.isfinite(z).all()
        assert miss.dtype == bool and np.array_equal(miss, np.isnan(raw))
        n_with_nan += int(np.isnan(raw).any())
    assert n_with_nan > 0  # the test world does have missing values


def test_prepare_input_values():
    x = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, 5.0], [4.0, np.nan]], dtype=np.float32)
    z, miss = ng.prepare_input(x, mean=[1.0, 2.0], std=[2.0, 4.0])
    # channel 0: missing, 2, 2 (filled), 4  ->  (v - 1) / 2, leading NaN -> 0
    assert np.allclose(z[:, 0], [0.0, 0.5, 0.5, 1.5])
    # channel 1: 1, 1 (filled), 5, 5 (filled)  ->  (v - 2) / 4
    assert np.allclose(z[:, 1], [-0.25, -0.25, 0.75, 0.75])
    assert np.array_equal(miss, np.isnan(x))


def test_prepare_input_all_missing_channel_is_zero_and_inf_is_missing():
    x = np.full((5, 2), np.nan, dtype=np.float32)
    x[:, 1] = [1.0, np.inf, 3.0, -np.inf, 5.0]
    z, miss = ng.prepare_input(x, mean=[7.0, 1.0], std=[3.0, 2.0])
    assert np.all(z[:, 0] == 0.0)
    assert np.allclose(z[:, 1], [0.0, 0.0, 1.0, 1.0, 2.0])
    assert miss[:, 0].all() and list(miss[:, 1]) == [False, True, False, True, False]
    assert np.isfinite(z).all()


def test_prepare_input_std_floor_and_dtype():
    x = np.array([[1.0], [2.0]], dtype=np.float32)
    z, _ = ng.prepare_input(x, mean=[1.0], std=[0.0])
    assert np.isfinite(z).all() and z.dtype == np.float32
    assert abs(z[1, 0] - 1.0 / STD_FLOOR) / (1.0 / STD_FLOOR) < 1e-6
    z64, _ = ng.prepare_input(x.astype(np.float64), mean=np.float64(1.0) * np.ones(1), std=np.ones(1))
    assert z64.dtype == np.float32


def test_prepare_input_is_causal_on_the_model_input():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((60, 4)).astype(np.float32)
    x[rng.random(x.shape) < 0.3] = np.nan
    mean, std = np.zeros(4), np.ones(4)
    full, fm = ng.prepare_input(x, mean, std)
    for k in (1, 7, 33, 60):
        part, pm = ng.prepare_input(x[:k], mean, std)
        assert same(part, full[:k]) and np.array_equal(pm, fm[:k])


# ------------------------------------------------------------------------------------------ the build: G2.1
def test_build_g21_cache_equals_parquet_exactly(world):
    m = run_build(world)
    assert m["schema"] == ng.MANIFEST_SCHEMA and m["n_flights"] == len(world.bench)
    files = sorted(p.name for p in world.cache_dir.glob("*.npz"))
    assert files == sorted(f"{mi}.npz" for mi in world.bench)  # benchmark flights only; the extra flights are not cached
    for mi in world.bench:
        with np.load(world.cache_dir / f"{mi}.npz", allow_pickle=False) as z:
            assert same(z["x"], world.truth[mi]), mi
            assert np.array_equal(z["timestep"], world.truth_ts[mi])
        rows, nbytes, sha, pidx = m["flights"][str(mi)]
        assert rows == len(world.truth[mi])
        assert nbytes == (world.cache_dir / f"{mi}.npz").stat().st_size
        assert sha == ng.sha256_file(world.cache_dir / f"{mi}.npz")
        assert m["parts"][pidx] == world.part_of[mi]
    assert not list(world.cache_dir.glob("*.tmp"))
    assert json.loads(world.manifest_path.read_text()) == m


def test_manifest_contents(world):
    m = run_build(world)
    assert m["channels"] == world.channels
    assert m["header"]["sha256"] == ng.sha256_file(world.header_path)
    assert m["splits"]["sha256"] == ng.sha256_file(world.splits_path)
    assert m["channels_yaml_sha256"] == ng.sha256_file(world.channels_path)
    assert m["n_dev"] == len(world.dev) and m["n_holdout"] == len(world.holdout)
    assert m["n_rows"] == sum(len(world.truth[i]) for i in world.bench)
    assert m["bytes"] == sum((world.cache_dir / f"{i}.npz").stat().st_size for i in world.bench)
    s = m["structure"]
    assert s["n_ts_not_contiguous"] == 0 and s["n_ts_duplicate"] == 0 and s["n_rows_differ_from_header_length"] == 0
    assert s["ts_first_value_counts"] == {"0": len(world.bench)}
    # DEV sensor statistics equal the counts from the truth arrays; HOLDOUT is not in them (R14)
    nan_expected = sum(np.isnan(world.truth[i]).sum(axis=0) for i in world.dev)
    d = m["dev_sensor_stats"]
    assert d["n_missing_per_channel"] == [int(v) for v in nan_expected]
    assert d["n_rows"] == sum(len(world.truth[i]) for i in world.dev)
    assert d["n_inf"] == 0
    assert any(v > 0 for v in d["n_missing_per_channel"])


def test_r14_holdout_flights_get_no_sensor_statistics(world):
    run_build(world)
    recs = bc.read_progress(world.cache_dir)
    assert set(recs) == set(world.bench)
    for mi in world.holdout:
        assert "nan" not in recs[mi] and "inf" not in recs[mi] and recs[mi]["dev"] is False
    for mi in world.dev:
        assert recs[mi]["dev"] is True and len(recs[mi]["nan"]) == 23


def test_quirks_are_recorded_not_repaired(tmp_path):
    w = make_world(tmp_path / "q", quirks={"gap": 0, "dup": 1, "inf": 2, "short_header": 3}, n_extra=0, seed=4)
    m = run_build(w)
    s = m["structure"]
    n_gap_dup = len({w.quirk_ids["gap"], w.quirk_ids["dup"]})
    assert s["n_ts_not_contiguous"] == n_gap_dup  # the gap flight and the dup flight (both are not contiguous)
    assert s["n_ts_duplicate"] == 1
    assert s["n_rows_differ_from_header_length"] == 1
    assert s["rows_differ_from_header_length_first_ids"] == [w.quirk_ids["short_header"]]
    inf_id = w.quirk_ids["inf"]
    assert m["dev_sensor_stats"]["n_inf"] == (1 if inf_id in w.dev else 0)
    x, _ = ng.read_cache_file(w.cache_dir / f"{inf_id}.npz")
    assert np.isinf(x).sum() == 1  # the cache keeps the raw value
    z, miss = ng.prepare_input(x, np.zeros(23), np.ones(23))
    assert np.isfinite(z).all() and miss[3, 2]
    store = ng.NgafidStore(w.cache_dir, w.header_path, w.splits_path, w.channels_path)
    f = store.load(inf_id)
    assert f.nan_mask[3, 2] and f.nan_mask.sum() == np.isnan(w.truth[inf_id]).sum() + 1  # inf counts as missing in the mask


def test_store_loads_flights_and_meta(world):
    run_build(world)
    store = ng.NgafidStore(world.cache_dir, world.header_path, world.splits_path, world.channels_path)
    assert store.n_channels == 23 and store.channels == world.channels
    assert store.holdout == frozenset(world.holdout)
    for mi in world.bench:
        f = store.load(mi)
        assert same(f.x, world.truth[mi])
        assert f.nan_mask.dtype == bool and np.array_equal(f.nan_mask, np.isnan(world.truth[mi]))
        assert f.meta.master_index == mi and f.meta.length == f.x.shape[0]
        z, miss = f.model_input(np.zeros(23), np.ones(23))
        assert np.isfinite(z).all() and np.array_equal(miss, f.nan_mask)
    with pytest.raises(KeyError):
        store.meta(world.extra[0])


def test_store_missing_file_message(world):
    store = ng.NgafidStore(world.cache_dir, world.header_path, world.splits_path, world.channels_path)
    with pytest.raises(FileNotFoundError, match="build_ngafid_cache"):
        store.load(world.bench[0])


def test_store_rejects_header_and_splits_that_disagree(world):
    sp = json.loads(world.splits_path.read_text())
    sp["dev"] = sp["dev"][:-1]
    bad = world.root / "bad_splits.json"
    bad.write_text(json.dumps(sp))
    with pytest.raises(ValueError, match="different flights"):
        ng.NgafidStore(world.cache_dir, world.header_path, bad, world.channels_path)


# ------------------------------------------------------------------------------------------ resume
def test_resume_after_a_stop_continues_and_gives_the_same_result(tmp_path):
    a = make_world(tmp_path / "a", seed=5)
    b = make_world(tmp_path / "b", seed=5)
    assert a.bench == b.bench

    # world a: stop in the middle of the third part that has work, then resume
    real = ng.read_part_flights
    calls = []

    def stopper(part, channels, wanted=None):
        calls.append(Path(part).name)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(part, channels, wanted)

    ng.read_part_flights = stopper
    try:
        with pytest.raises(bc.Stop, match="Progress is saved"):
            run_build(a)
    finally:
        ng.read_part_flights = real
    assert not a.manifest_path.exists()
    prog = bc.read_progress(a.cache_dir)
    assert 0 < len(prog) < len(a.bench)
    first_done = set(prog)

    calls2 = []

    def counter(part, channels, wanted=None):
        calls2.append((Path(part).name, set(wanted or [])))
        return real(part, channels, wanted)

    ng.read_part_flights = counter
    try:
        ma = run_build(a)
    finally:
        ng.read_part_flights = real
    # the resumed run reads only flights that were not done before: it did not start from the first part again
    seen = set().union(*[w for _, w in calls2])
    assert not (seen & first_done)
    assert seen | first_done == set(a.bench)

    # world b: no stop. The files and the manifest are the same.
    mb = run_build(b)
    assert ma == mb
    for mi in a.bench:
        assert (a.cache_dir / f"{mi}.npz").read_bytes() == (b.cache_dir / f"{mi}.npz").read_bytes()


def test_second_run_does_no_work_and_keeps_the_manifest(world):
    m1 = run_build(world)
    before = world.manifest_path.read_bytes()
    real = ng.read_part_flights
    ng.read_part_flights = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a finished build must not read a part"))
    try:
        m2 = run_build(world)
    finally:
        ng.read_part_flights = real
    assert m1 == m2 and world.manifest_path.read_bytes() == before


def test_torn_last_progress_line_is_dropped(world):
    real = ng.read_part_flights
    n = []

    def stopper(part, channels, wanted=None):
        n.append(1)
        if len(n) == 2:
            raise KeyboardInterrupt
        return real(part, channels, wanted)

    ng.read_part_flights = stopper
    try:
        with pytest.raises(bc.Stop):
            run_build(world)
    finally:
        ng.read_part_flights = real
    p = world.cache_dir / bc.PROGRESS
    good = bc.read_progress(world.cache_dir)
    with open(p, "a") as f:
        f.write('{"id": 99999, "par')  # a stop in the middle of an append
    assert set(bc.read_progress(world.cache_dir)) == set(good)
    assert p.read_text().endswith("\n")
    m = run_build(world)
    assert m["n_flights"] == len(world.bench)


def test_bad_line_in_the_middle_of_progress_stops_and_changes_nothing(world):
    run_build(world, )
    p = world.cache_dir / bc.PROGRESS
    lines = p.read_text().split("\n")
    lines[1] = "not json"
    p.write_text("\n".join(lines))
    before = p.read_bytes()
    with pytest.raises(bc.Stop, match="not the last line"):
        run_build(world)
    assert p.read_bytes() == before


def test_missing_or_short_cache_file_is_written_again(world):
    run_build(world)
    victim, short = world.bench[0], world.bench[1]
    (world.cache_dir / f"{victim}.npz").unlink()
    f = world.cache_dir / f"{short}.npz"
    f.write_bytes(f.read_bytes()[:-10])
    m = run_build(world)
    for mi in (victim, short):
        with np.load(world.cache_dir / f"{mi}.npz", allow_pickle=False) as z:
            assert same(z["x"], world.truth[mi])
    assert m["n_flights"] == len(world.bench)


def test_same_size_damage_is_caught_by_the_final_check_and_repaired_on_rerun(world):
    run_build(world)
    victim = world.bench[2]
    f = world.cache_dir / f"{victim}.npz"
    raw = bytearray(f.read_bytes())
    raw[-3] ^= 0xFF  # the size does not change
    f.write_bytes(bytes(raw))
    world.manifest_path.unlink()
    with pytest.raises(bc.Stop, match="checksum"):
        run_build(world)
    assert victim not in bc.read_progress(world.cache_dir)
    m = run_build(world)
    with np.load(f, allow_pickle=False) as z:
        assert same(z["x"], world.truth[victim])
    assert m["flights"][str(victim)][2] == ng.sha256_file(f)


# ------------------------------------------------------------------------------------------ stops
def test_flight_in_two_parts_stops(world):
    import shutil

    src = world.parquet_dir / "part.0.parquet"
    shutil.copy(src, world.parquet_dir / "part.9.parquet")
    with pytest.raises(bc.Stop, match="must be in one part"):
        run_build(world)
    assert not world.manifest_path.exists()


def test_flight_in_no_part_stops_and_writes_no_manifest(world):
    (world.parquet_dir / "part.2.parquet").rename(world.root / "moved.parquet")
    with pytest.raises(bc.Stop, match="in no parquet part"):
        run_build(world)
    assert not world.manifest_path.exists()
    (world.root / "moved.parquet").rename(world.parquet_dir / "part.2.parquet")
    m = run_build(world)  # the same cache directory is resumed
    assert m["n_flights"] == len(world.bench)


def test_progress_from_another_dataset_stops(world):
    run_build(world)
    p = world.cache_dir / bc.PROGRESS
    rec = json.loads(p.read_text().split("\n")[0])
    rec["id"] = 7
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")
    (world.cache_dir / "7.npz").write_bytes(b"x" * rec["bytes"])
    with pytest.raises(bc.Stop, match="not benchmark flights"):
        run_build(world)


def test_cache_dir_missing_gives_the_commands(tmp_path):
    root = tmp_path / "repo"
    (root / "data/raw").mkdir(parents=True)
    (tmp_path / "store").mkdir()
    os.symlink(tmp_path / "store" / "ngafid", root / "data/raw/ngafid")
    with pytest.raises(bc.Stop) as e:
        bc.check_cache_dir(root / "data/cache/ngafid", root)
    msg = str(e.value)
    assert "mkdir -p" in msg and "ln -s" in msg and str(tmp_path / "store" / "cache" / "ngafid") in msg


def test_cache_dir_inside_repo_stops_unless_allowed(tmp_path):
    root = tmp_path / "repo"
    (root / "data/cache/ngafid").mkdir(parents=True)
    with pytest.raises(bc.Stop, match="inside the repository"):
        bc.check_cache_dir(root / "data/cache/ngafid", root)
    assert bc.check_cache_dir(root / "data/cache/ngafid", root, require_outside_repo=False).is_dir()


def test_cache_symlink_to_outside_is_accepted_and_a_dangling_target_is_made(tmp_path):
    root = tmp_path / "repo"
    (root / "data/cache").mkdir(parents=True)
    target = tmp_path / "store" / "cache" / "ngafid"  # does not exist yet
    os.symlink(target, root / "data/cache/ngafid")
    real = bc.check_cache_dir(root / "data/cache/ngafid", root)
    assert real == target.resolve() and target.is_dir()


def test_not_enough_free_disk_at_start_stops(world):
    with pytest.raises(bc.Stop, match="free"):
        run_build(world, min_free_start_gb=1e9)
    assert not list(world.cache_dir.glob("*.npz"))


def test_disk_guard_in_the_middle_stops_with_progress_saved(world, monkeypatch):
    calls = {"n": 0}
    real_free = bc.free_bytes

    def fake_free(path):
        calls["n"] += 1
        return real_free(path) if calls["n"] <= 3 else 0  # start check, then two parts, then the disk is full

    monkeypatch.setattr(bc, "free_bytes", fake_free)
    with pytest.raises(bc.Stop, match="less than"):
        run_build(world, stop_free_gb=1.0)
    saved = bc.read_progress(world.cache_dir)
    assert 0 < len(saved) < len(world.bench)
    monkeypatch.setattr(bc, "free_bytes", real_free)
    assert run_build(world)["n_flights"] == len(world.bench)


def test_changed_header_stops_the_build(world):
    world.header_path.write_text(world.header_path.read_text() + "\n")
    with pytest.raises(ValueError, match="sha256"):
        run_build(world)


def test_a_cache_file_appears_only_through_the_temp_name_and_rename(world, monkeypatch):
    """A stop between the write and the rename must not leave a half file under the real name."""
    def boom(src, dst):
        raise OSError("stop between write and rename")

    monkeypatch.setattr(ng.os, "replace", boom)
    with pytest.raises(OSError):
        run_build(world)
    assert not list(world.cache_dir.glob("*.npz"))
    assert list(world.cache_dir.glob("*.npz.tmp"))  # the whole file is under the temp name
    monkeypatch.undo()
    m = run_build(world)  # the next run writes over the temp names
    assert m["n_flights"] == len(world.bench)
    assert not list(world.cache_dir.glob("*.tmp"))


def test_cache_files_are_written_before_their_progress_lines(world, monkeypatch):
    """If the progress file cannot be written, the flights of that part are not recorded as done."""
    def boom(cache_dir, records):
        raise OSError("disk full")

    monkeypatch.setattr(bc, "append_progress", boom)
    with pytest.raises(OSError):
        run_build(world)
    assert bc.read_progress(world.cache_dir) == {}
    monkeypatch.undo()
    m = run_build(world)
    assert m["n_flights"] == len(world.bench)
