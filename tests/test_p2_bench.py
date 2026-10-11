"""R2.1. Tests of scripts/bench_ngafid_loader.py on a fake NGAFID world (the numbers are not tested, their shape and the rules are)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from data import datasets as ds
from data import ngafid as ng
from scripts import bench_ngafid_loader as bb
from scripts import build_ngafid_cache as bc
from scripts import make_stats_ngafid as ms

try:
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_world import make_world

NOLOG = lambda m: None  # noqa: E731


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = make_world(tmp_path_factory.mktemp("bw") / "w", n_parts=4, flights_per_part=8, n_extra=1, seed=41, length=(30, 60))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=NOLOG,
    )
    ms.run(
        cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path, splits_path=w.splits_path,
        channels_path=w.channels_path, out_dir=w.root / "data/stats", log=NOLOG,
    )
    return w


def run_bench(w, **kw):
    args = dict(
        cache_dir=w.cache_dir, header_path=w.header_path, splits_path=w.splits_path, channels_path=w.channels_path,
        stats_dir=w.root / "data/stats", log=NOLOG, n=10, batch_size=4, workers=(0, 2), repeats=2,
    )
    args.update(kw)
    return bb.run(**args)


def test_choose_is_the_seed_0_draw():
    ids = list(range(100, 140))
    assert bb.choose(ids, 7) == [int(i) for i in np.random.default_rng(0).choice(np.array(ids), size=7, replace=False)]
    assert len(bb.choose(ids, 1000)) == 40 and bb.choose(list(reversed(ids)), 7) == bb.choose(ids, 7)


def test_the_result_has_the_headline_and_the_split_of_the_time(world):
    r = run_bench(world)
    assert r["n_flights"] == 10 and r["batch_size"] == 4 and r["repeats"] == 2
    assert set(r["by_workers"]) == {"0", "2"} and all(len(v["flights_per_s"]) == 2 and v["median"] > 0 for v in r["by_workers"].values())
    assert r["headline_flights_per_s"] == r["by_workers"]["0"]["median"] and "num_workers 0" in r["headline_definition"]
    s = r["step_split"]
    assert s["flights"] == 10 and s["rows"] > 0 and s["array_bytes"] > 0
    assert sum(s["share"].values()) == pytest.approx(1.0) and s["seconds"]["total"] == pytest.approx(sum(v for k, v in s["seconds"].items() if k != "total"))
    assert all(v > 0 for v in s["seconds"].values())
    json.dumps(r)  # it can be written


def test_only_train_flights_of_dev_fold_0_are_read_and_the_holdout_is_never_opened(world, tmp_path, monkeypatch):
    seen = []
    real = ng.NgafidStore.load

    def spy(self, mi):
        seen.append(int(mi))
        return real(self, mi)

    monkeypatch.setattr(ng.NgafidStore, "load", spy)
    run_bench(world, workers=(0,), repeats=1, n=12)
    store = ng.NgafidStore(world.cache_dir, world.header_path, world.splits_path, world.channels_path)
    train, val = ng.fold_split(store.splits, "dev", 0)
    assert seen and set(seen) <= set(train) and not set(seen) & (set(val) | store.holdout)


def test_the_headline_needs_workers_0_and_n_is_capped(world):
    with pytest.raises(bb.Stop, match="include 0"):
        run_bench(world, workers=(2,))
    store = ng.NgafidStore(world.cache_dir, world.header_path, world.splits_path, world.channels_path)
    n_train = len(ng.fold_split(store.splits, "dev", 0)[0])
    assert run_bench(world, n=10_000, workers=(0,), repeats=1)["n_flights"] == n_train


# ------------------------------------------------------------------------------------------ added after mutation testing
def test_flights_per_second_is_flights_over_seconds_and_every_flight_must_arrive(world, monkeypatch):
    monkeypatch.setattr(bb, "time_pass", lambda loader: (10, 2.0))
    r = run_bench(world, workers=(0,), repeats=2)
    assert r["by_workers"]["0"]["flights_per_s"] == [5.0, 5.0] and r["headline_flights_per_s"] == 5.0
    monkeypatch.setattr(bb, "time_pass", lambda loader: (9, 2.0))
    with pytest.raises(bb.Stop, match="gave 9 flights"):
        run_bench(world, workers=(0,), repeats=1)


def test_each_worker_count_is_used_and_a_holdout_flight_stops_the_run(world, monkeypatch):
    seen = []
    real = ds.make_loader

    def spy(dataset, batch_size, **kw):
        seen.append(kw.get("num_workers"))
        return real(dataset, batch_size, **kw)

    monkeypatch.setattr(ds, "make_loader", spy)
    run_bench(world, workers=(0, 2), repeats=1)
    assert seen == [0, 2]
    store = ng.NgafidStore(world.cache_dir, world.header_path, world.splits_path, world.channels_path)
    monkeypatch.setattr(bb, "choose", lambda ids, n, seed=0: sorted(store.holdout)[:3])
    with pytest.raises(bb.Stop, match="HOLDOUT"):
        run_bench(world, workers=(0,), repeats=1)
