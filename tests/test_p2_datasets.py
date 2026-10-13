"""P2.11 and gates G2.2 (on batches) and G2.7 (on batches). Tests of data/datasets.py.

Fake worlds (tests/p2_world.py, tests/p2_ncworld.py) have the layout of the real data. No real data is read.

G2.2  The model input has no NaN. The mask equals the original NaN positions. Tested on whole batches, padded steps included.
G2.7  N-CMAPSS batches hold W and X_s only. The module never imports the analysis reader.
Also tested: right padding and the length mask, phase ids from the right columns (a synthetic flight with all six phases),
the HOLDOUT and EVAL guards (R14, R15), the statistics check of fold_datasets (G2.3 at run time), the channel groups of P3.5,
and the loader (seeded order, workers give the same batches).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from data import datasets as ds
from data import ncmapss as nc
from data import ngafid as ng
from data import phases as ph
from data import stats as st
from scripts import build_ncmapss_cache as bn
from scripts import build_ngafid_cache as bc
from scripts import make_stats_ngafid as ms

try:
    from tests.p2_ncworld import make_nc_world
    from tests.p2_round1 import round1_config
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_ncworld import make_nc_world
    from p2_round1 import round1_config
    from p2_world import make_world

REPO = Path(__file__).resolve().parents[1]
NOLOG = lambda m: None  # noqa: E731


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    """A fake world with the cache built and the statistics made."""
    root = tmp_path_factory.mktemp("dsworld")
    w = make_world(root / "w", n_parts=5, flights_per_part=8, n_extra=2, seed=21, length=(30, 80))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=NOLOG,
    )
    ms.run(
        cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path, splits_path=w.splits_path,
        channels_path=w.channels_path, out_dir=w.root / "data/stats", log=NOLOG,
    )
    w.store = ng.NgafidStore(w.cache_dir, w.header_path, w.splits_path, w.channels_path)
    w.stats_dir = w.root / "data/stats"
    return w


def ref_input(raw, mean, std):
    """The model input written as plain loops: a non-finite value is missing, forward fill, z-score, still missing = 0."""
    x = raw.astype(np.float64).copy()
    x[~np.isfinite(x)] = np.nan
    out = np.zeros_like(x)
    for c in range(x.shape[1]):
        last = np.nan
        for t in range(x.shape[0]):
            if not np.isnan(x[t, c]):
                last = x[t, c]
            out[t, c] = 0.0 if np.isnan(last) else (last - mean[c]) / max(std[c], st.STD_FLOOR)
    return out


def alldev_stats(w):
    return st.read_stats(w.stats_dir / "ngafid_alldev.json")


def make_dataset(w, ids, phase_config=None):
    s = alldev_stats(w)
    return ds.NgafidDataset(w.store, ids, s["mean"], s["std"], phase_config)


def profile_flight(n_channels, channels, field=500.0, seed=0):
    """A synthetic flight with the six phases (1 Hz): taxi, takeoff, climb, cruise, descent, approach and landing, taxi."""
    seg = [  # (seconds, IAS kt, altitude at the start, altitude at the end, VSpd fpm)
        (120, 10, field, field, 0),  # taxi
        (25, 70, field, field + 208, 500),  # takeoff roll and rotation (h < 300)
        (240, 90, field + 300, field + 2700, 600),  # climb
        (200, 110, field + 2700, field + 2700, 0),  # cruise
        (108, 100, field + 2700, field + 900, -1000),  # descent (h >= 1000), then h < 1000 at the end
        (48, 70, field + 880, field + 80, -1000),  # approach (h < 1000)
        (60, 25, field, field, 0),  # landing roll and taxi
    ]
    ias = np.concatenate([np.full(s[0], s[1], dtype=float) for s in seg])
    alt = np.concatenate([np.linspace(s[2], s[3], s[0]) for s in seg])
    vs = np.concatenate([np.full(s[0], s[4], dtype=float) for s in seg])
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(ias), n_channels)).astype(np.float64)
    x[:, channels.index("IAS")] = ias
    x[:, channels.index("AltMSL")] = alt
    x[:, channels.index("VSpd")] = vs
    return x.astype(np.float32)


def put_in_cache(w, mi, x):
    ng.write_bytes_atomic(ng.cache_path(mi, w.cache_dir), ng.npz_bytes(x, np.arange(len(x), dtype=np.int64)))


@pytest.fixture()
def own_world(tmp_path):
    """A world that a test may change."""
    w = make_world(tmp_path / "w", n_parts=3, flights_per_part=6, n_extra=1, seed=5, length=(30, 60))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=NOLOG,
    )
    ms.run(
        cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path, splits_path=w.splits_path,
        channels_path=w.channels_path, out_dir=w.root / "data/stats", log=NOLOG,
    )
    w.store = ng.NgafidStore(w.cache_dir, w.header_path, w.splits_path, w.channels_path)
    w.stats_dir = w.root / "data/stats"
    return w


# ------------------------------------------------------------------------------------------ padding
def test_pad_stack_pads_on_the_right_and_checks_shapes():
    a, b = np.ones((2, 3), dtype=np.float32), 2 * np.ones((4, 3), dtype=np.float32)
    out, lengths = ds.pad_stack([a, b], -1.0, np.float32)
    assert out.shape == (2, 4, 3) and lengths.tolist() == [2, 4]
    assert np.array_equal(out[0, :2], a) and np.all(out[0, 2:] == -1.0) and np.array_equal(out[1], b)
    with pytest.raises(ValueError, match="empty"):
        ds.pad_stack([], 0.0, np.float32)
    with pytest.raises(ValueError, match=r"expected \(T,\)"):
        ds.pad_stack([a, np.ones((2, 4), dtype=np.float32)], 0.0, np.float32)
    one, l1 = ds.pad_stack([np.zeros(3, dtype=np.int64), np.zeros(5, dtype=np.int64)], 7, np.int64)
    assert one.shape == (2, 5) and l1.tolist() == [3, 5] and one[0, 3:].tolist() == [7, 7]


def test_length_mask():
    m = ds.length_mask([2, 4, 0])
    assert m.shape == (3, 4) and m.sum(axis=1).tolist() == [2, 4, 0]
    assert m[0].tolist() == [True, True, False, False] and not m[2].any()
    assert ds.length_mask([2, 1], t_max=5).shape == (2, 5)


# ------------------------------------------------------------------------------------------ NGAFID items and batches (G2.2)
def test_item_is_the_independent_model_input_for_every_dev_flight(ready):
    s = alldev_stats(ready)
    d = make_dataset(ready, ready.dev)
    for i, mi in enumerate(d.ids):
        it = d[i]
        raw = ready.truth[mi]
        assert it["x"].dtype == np.float32 and it["x"].shape == raw.shape and np.isfinite(it["x"]).all()
        assert np.allclose(it["x"], ref_input(raw, s["mean"], s["std"]), rtol=1e-4, atol=1e-4), mi
        assert np.array_equal(it["miss"], ~np.isfinite(raw)), mi
        assert it["phase"].dtype == np.int64 and it["phase"].shape == (raw.shape[0],)


def test_g22_batch_has_no_nan_and_the_mask_is_the_original_nan_positions(ready):
    d = make_dataset(ready, ready.dev)
    b = ds.collate_ngafid([d[i] for i in range(len(d))])
    x, miss, mask = b["x"].numpy(), b["miss"].numpy(), b["length_mask"].numpy()
    assert np.isfinite(x).all()
    n_nan_in_truth = 0
    for row, mi in enumerate(d.ids):
        raw = ready.truth[mi]
        t = raw.shape[0]
        assert np.array_equal(miss[row, :t], ~np.isfinite(raw))
        assert not miss[row, t:].any() and np.all(x[row, t:] == 0.0)  # padded steps
        assert mask[row, :t].all() and not mask[row, t:].any()
        n_nan_in_truth += int((~np.isfinite(raw)).sum())
    assert n_nan_in_truth > 0  # the test has missing values to look at
    assert int(miss.sum()) == n_nan_in_truth


def test_batch_shapes_lengths_and_right_alignment(ready):
    d = make_dataset(ready, ready.dev[:7])
    items = [d[i] for i in range(len(d))]
    b = ds.collate_ngafid(items)
    lengths = [len(ready.truth[mi]) for mi in d.ids]
    t_max, c = max(lengths), ready.store.n_channels
    assert len(set(lengths)) > 1  # flights of different lengths
    assert tuple(b["x"].shape) == (7, t_max, c) and tuple(b["miss"].shape) == (7, t_max, c)
    assert tuple(b["phase"].shape) == (7, t_max) and tuple(b["length_mask"].shape) == (7, t_max)
    assert b["length"].tolist() == lengths and b["length_mask"].sum(dim=1).tolist() == lengths
    assert b["x"].dtype == torch.float32 and b["miss"].dtype == torch.bool and b["phase"].dtype == torch.int64
    assert b["length_mask"].dtype == torch.bool and b["length"].dtype == torch.int64
    for r, it in enumerate(items):
        t = lengths[r]
        assert np.array_equal(b["x"][r, :t].numpy(), it["x"])  # flight starts at step 0
        assert np.array_equal(b["phase"][r, :t].numpy(), it["phase"])
        assert np.all(b["phase"][r, t:].numpy() == ds.PAD_PHASE)


def test_labels_ids_and_folds_in_a_batch_come_from_the_header(ready):
    d = make_dataset(ready, ready.dev)
    b = ds.collate_ngafid([d[i] for i in range(len(d))])
    for r, mi in enumerate(d.ids):
        m = ready.store.meta(mi)
        assert b["master_index"][r].item() == mi and b["fold"][r].item() == m.fold
        assert b["y_binary"][r].item() == m.before_after and b["y_class"][r].item() == m.target_class
    assert set(b["y_binary"].tolist()) == {0, 1}
    assert all(c == 0 for c, y in zip(b["y_class"].tolist(), b["y_binary"].tolist()) if y == 0)
    assert set(b) == {"x", "miss", "phase", "length", "length_mask", "y_binary", "y_class", "master_index", "fold"}


def test_the_item_does_not_change_what_is_in_the_cache(ready):
    mi = ready.dev[0]
    d = make_dataset(ready, [mi])
    before = ng.cache_path(mi, ready.cache_dir).read_bytes()
    a, b = d[0], d[0]
    assert np.array_equal(a["x"], b["x"]) and np.array_equal(a["phase"], b["phase"])
    assert ng.cache_path(mi, ready.cache_dir).read_bytes() == before


def test_collate_stops_for_an_empty_batch_or_items_of_different_lengths(ready):
    with pytest.raises(ValueError, match="empty"):
        ds.collate_ngafid([])
    it = make_dataset(ready, ready.dev[:1])[0]
    for key in ("phase", "miss"):
        bad = {**it, key: it[key][:-1]}
        with pytest.raises(ValueError, match="different lengths"):
            ds.collate_ngafid([bad])


# ------------------------------------------------------------------------------------------ phase ids
def test_phase_ids_follow_the_right_columns_on_a_flight_with_all_six_phases(own_world, tmp_path):
    w = own_world
    mi = w.dev[0]
    x = profile_flight(w.store.n_channels, w.store.channels)
    put_in_cache(w, mi, x)
    cfg1 = ph.load_phase_config(round1_config(tmp_path))  # the profile is made for the PLAN 4.4 values; the live file changes with FB2.1
    d = make_dataset(w, [mi], cfg1)
    p = d[0]["phase"]
    seq = [pid for pid, _, _ in ph.phase_segments(p)]
    assert seq == [ph.PHASE_ID[n] for n in ("TAXI", "TAKEOFF", "CLIMB", "CRUISE", "DESCENT", "APPROACH_LANDING", "TAXI")]
    c = w.store.channels
    assert np.array_equal(p, ph.segment_phases(x[:, c.index("AltMSL")], x[:, c.index("IAS")], x[:, c.index("VSpd")], cfg1))
    # the same answer, one second at a time (the dataset is causal)
    m = ph.PhaseMachine(cfg1)
    step = [m.step(float(x[t, c.index("AltMSL")]), float(x[t, c.index("IAS")]), float(x[t, c.index("VSpd")])) for t in range(len(x))]
    assert [int(v) for v in step] == p.tolist()


def test_phase_config_is_used(own_world, tmp_path):
    w = own_world
    mi = w.dev[0]
    put_in_cache(w, mi, profile_flight(w.store.n_channels, w.store.channels))
    s = alldev_stats(w)
    base = ph.load_phase_config(round1_config(tmp_path))
    wild = ph.PhaseConfig.from_thresholds({**{k: v for k, v in zip(ph.THRESHOLD_KEYS, [60, 40, 100, 300, 1000, 300, 10])}, "CONFIRM_S": 1000})
    a = ds.NgafidDataset(w.store, [mi], s["mean"], s["std"], base)[0]["phase"]
    b = ds.NgafidDataset(w.store, [mi], s["mean"], s["std"], wild)[0]["phase"]
    assert not np.array_equal(a, b) and set(b.tolist()) == {0}  # nothing is confirmed in 1000 s


def test_the_dataset_stops_when_the_channel_file_has_no_phase_channel():
    import types

    store = types.SimpleNamespace(headers={1: None}, holdout=frozenset(), n_channels=3, channels=["IAS", "VSpd", "x"])
    with pytest.raises(KeyError, match="AltMSL"):
        ds.NgafidDataset(store, [1], np.zeros(3), np.ones(3))


def test_missing_phase_channels_do_not_stop_the_dataset(own_world):
    w = own_world
    mi = w.dev[0]
    x = profile_flight(w.store.n_channels, w.store.channels)
    x[:, w.store.channels.index("AltMSL")] = np.nan  # no altitude at all
    x[5, w.store.channels.index("IAS")] = np.inf  # a non-finite value is missing here too
    put_in_cache(w, mi, x)
    it = make_dataset(w, [mi])[0]
    assert it["phase"].shape == (len(x),) and set(it["phase"].tolist()) == {0}
    assert np.isfinite(it["x"]).all() and it["miss"][:, w.store.channels.index("AltMSL")].all() and it["miss"][5, w.store.channels.index("IAS")]


def test_phase_machine_is_given_nan_for_inf(own_world):
    w = own_world
    mi = w.dev[0]
    x = profile_flight(w.store.n_channels, w.store.channels)
    c = w.store.channels
    x[20:40, c.index("IAS")] = np.inf  # 20 s of "infinite" speed while taxiing: as a value it would start the takeoff
    put_in_cache(w, mi, x)
    got = make_dataset(w, [mi])[0]["phase"]
    y = x.copy()
    y[20:40, c.index("IAS")] = np.nan
    assert set(got[:120].tolist()) == {0}  # it is missing: the last good speed (10 kt) is carried
    assert np.array_equal(got, ph.segment_phases(y[:, c.index("AltMSL")], y[:, c.index("IAS")], y[:, c.index("VSpd")]))


# ------------------------------------------------------------------------------------------ guards (R14) and statistics (G2.3)
def test_r14_holdout_flights_are_refused_unless_holdout_ok(ready):
    s = alldev_stats(ready)
    hold = ready.holdout
    assert len(hold) > 0
    with pytest.raises(PermissionError, match="HOLDOUT"):
        ds.NgafidDataset(ready.store, [ready.dev[0], hold[0]], s["mean"], s["std"])
    d = ds.NgafidDataset(ready.store, hold[:2], s["mean"], s["std"], holdout_ok=True)
    assert len(d) == 2 and d[0]["master_index"] == hold[0]
    with pytest.raises(PermissionError):
        ds.alldev_dataset(ready.store, hold[:1], ready.stats_dir)
    assert len(ds.alldev_dataset(ready.store, hold[:1], ready.stats_dir, holdout_ok=True)) == 1


def test_ids_must_be_benchmark_flights_and_unique(ready):
    s = alldev_stats(ready)
    with pytest.raises(KeyError, match="not in the benchmark"):
        ds.NgafidDataset(ready.store, [ready.extra[0]], s["mean"], s["std"])
    with pytest.raises(ValueError, match="twice"):
        ds.NgafidDataset(ready.store, [ready.dev[0], ready.dev[0]], s["mean"], s["std"])
    for mean, std in ((s["mean"][:-1], s["std"][:-1]), (s["mean"][:-1], s["std"]), (s["mean"], s["std"][:-1])):
        with pytest.raises(ValueError, match="mean and std"):
            ds.NgafidDataset(ready.store, ready.dev[:1], mean, std)


@pytest.mark.parametrize("kind", ["dev", "random"])
def test_fold_datasets_use_the_train_statistics_of_the_fold(ready, kind):
    for k in range(4):
        tr, va = ds.fold_datasets(ready.store, kind, k, ready.stats_dir)
        want_tr, want_va = ng.fold_split(ready.store.splits, kind, k)
        assert tr.ids == want_tr and va.ids == want_va and not set(tr.ids) & set(va.ids)
        assert not set(tr.ids + va.ids) & ready.store.holdout
        name = {"dev": f"ngafid_fold{k}.json", "random": f"ngafid_randfold{k}.json"}[kind]
        s = st.read_stats(ready.stats_dir / name)
        assert np.array_equal(tr.mean, s["mean"]) and np.array_equal(va.mean, s["mean"])  # the VAL part is scaled with TRAIN statistics
        assert np.array_equal(tr.std, s["std"]) and np.array_equal(va.std, s["std"])
    a = ds.fold_datasets(ready.store, "dev", 0, ready.stats_dir)[0]
    b = ds.fold_datasets(ready.store, "dev", 1, ready.stats_dir)[0]
    assert not np.array_equal(a.mean, b.mean)  # the folds have different statistics


def test_the_phase_config_reaches_every_dataset_that_is_made_for_a_fold_or_for_all_dev(ready):
    wild = ph.load_phase_config()
    tr, va = ds.fold_datasets(ready.store, "dev", 0, ready.stats_dir, phase_config=wild)
    assert tr.phase_config is wild and va.phase_config is wild
    assert ds.alldev_dataset(ready.store, ready.dev[:2], ready.stats_dir, phase_config=wild).phase_config is wild


def test_fold_datasets_stop_when_the_statistics_file_lists_another_set_of_flights(own_world):
    w = own_world
    p = w.stats_dir / "ngafid_fold1.json"
    rec = json.loads(p.read_text())
    val = ng.fold_split(w.store.splits, "dev", 1)[1]
    rec["train_flight_ids"] = sorted(rec["train_flight_ids"] + val[:1])  # one VAL flight in the TRAIN statistics
    p.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="TRAIN flights"):
        ds.fold_datasets(w.store, "dev", 1, w.stats_dir)
    rec["train_flight_ids"] = rec["train_flight_ids"][1:]
    p.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="TRAIN flights"):
        ds.fold_datasets(w.store, "dev", 1, w.stats_dir)
    ds.fold_datasets(w.store, "dev", 2, w.stats_dir)  # the other folds are fine


def test_statistics_with_other_channels_are_refused_and_alldev_must_list_all_dev(own_world):
    w = own_world
    p = w.stats_dir / "ngafid_alldev.json"
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "channels": rec["channels"][::-1]}))
    with pytest.raises(ValueError, match="channels differ"):
        ds.alldev_dataset(w.store, w.dev[:2], w.stats_dir)
    p.write_text(json.dumps({**rec, "train_flight_ids": rec["train_flight_ids"][1:]}))
    with pytest.raises(ValueError, match="DEV flights"):
        ds.alldev_dataset(w.store, w.dev[:2], w.stats_dir)
    p.write_text(json.dumps(rec))
    assert len(ds.alldev_dataset(w.store, w.dev[:2], w.stats_dir)) == 2


def test_stats_path_names_and_errors(tmp_path):
    assert ds.stats_path("dev", 2, tmp_path) == tmp_path / "ngafid_fold2.json"
    assert ds.stats_path("random", 3, tmp_path) == tmp_path / "ngafid_randfold3.json"
    assert ds.stats_path("alldev", stats_dir=tmp_path) == tmp_path / "ngafid_alldev.json"
    with pytest.raises(ValueError):
        ds.stats_path("holdout", 0, tmp_path)


# ------------------------------------------------------------------------------------------ channel groups (P3.5)
def test_channel_groups_cover_every_channel_once_and_split_channels_slices_them(ready):
    groups = ds.channel_groups(ready.store)
    assert list(groups) == ["operational", "monitoring", "mixed"]
    names = ready.store.channels
    by_name = {g: [names[i] for i in idx.tolist()] for g, idx in groups.items()}
    assert {"IAS", "VSpd", "AltMSL", "OAT", "NormAc"} <= set(by_name["operational"])
    assert {"E1 FFlow", "E1 RPM"} <= set(by_name["mixed"]) and "E1 OilT" in by_name["monitoring"]
    assert sorted(i for idx in groups.values() for i in idx.tolist()) == list(range(len(names)))
    d = make_dataset(ready, ready.dev[:4])
    b = ds.collate_ngafid([d[i] for i in range(4)])
    parts = ds.split_channels(b, groups)
    assert set(parts) == {f"{p}_{g}" for p in ("x", "m") for g in groups} | {"phase", "length_mask", "length"}
    for g, idx in groups.items():
        assert torch.equal(parts[f"x_{g}"], b["x"][:, :, idx.tolist()]) and torch.equal(parts[f"m_{g}"], b["miss"][:, :, idx.tolist()])
        assert parts[f"x_{g}"].shape[2] == len(by_name[g])
    assert sum(parts[f"x_{g}"].shape[2] for g in groups) == len(names)
    assert parts["phase"] is b["phase"] and parts["length_mask"] is b["length_mask"]


def test_channel_groups_stop_for_a_missing_group(ready):
    class Fake:
        groups = {"operational": [0, 1], "monitoring": [2]}
        n_channels = 3

    with pytest.raises(KeyError, match="channel group 'mixed' is not in the channel file"):
        ds.channel_groups(Fake())

    class Short:
        groups = {"operational": [0], "monitoring": [1], "mixed": [2]}
        n_channels = 4

    with pytest.raises(ValueError, match="exactly once"):
        ds.channel_groups(Short())


# ------------------------------------------------------------------------------------------ the loader
def order_of(loader):
    return [m for b in loader for m in b["master_index"].tolist()]


def test_loader_order_is_seeded_and_covers_every_flight_once(ready):
    d = make_dataset(ready, ready.dev)
    a = order_of(ds.make_loader(d, 4, shuffle=True, seed=3))
    b = order_of(ds.make_loader(d, 4, shuffle=True, seed=3))
    c = order_of(ds.make_loader(d, 4, shuffle=True, seed=4))
    plain = order_of(ds.make_loader(d, 4))
    assert a == b and a != c and sorted(a) == sorted(c) == sorted(plain) == sorted(d.ids)
    assert plain == d.ids
    assert len(ds.make_loader(d, 4, drop_last=True)) == len(d) // 4


def test_loader_with_workers_gives_the_same_batches(ready):
    d = make_dataset(ready, ready.dev[:12])
    one = list(ds.make_loader(d, 5))
    loader = ds.make_loader(d, 5, num_workers=2)
    assert loader.num_workers == 2 and ds.make_loader(d, 5).num_workers == 0
    two = list(loader)
    assert len(one) == len(two) == 3
    for x, y in zip(one, two):
        assert set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


# ------------------------------------------------------------------------------------------ N-CMAPSS
@pytest.fixture()
def ncready(tmp_path):
    w = make_nc_world(tmp_path / "w", seed=3)
    bn.build(
        h5_path=w.h5_path, splits_path=w.splits_path, constants_path=w.constants_path, cache_dir=w.cache_dir, manifest_path=w.manifest_path,
        stats_path=w.stats_path, root=w.root, require_outside_repo=False, log=NOLOG,
    )
    w.store = nc.NcmapssStore(w.cache_dir, w.splits_path)
    return w


def blocks_ref(x, f=10):
    return np.array([x[i : i + f].mean(axis=0) for i in range(0, len(x), f)])


def test_ncmapss_items_are_normalized_w_then_xs_of_the_block_means(ncready):
    w = ncready
    s = ds.ncmapss_stats(w.store, w.stats_path)
    tr, va = ds.ncmapss_datasets(w.store, w.stats_path)
    assert len(tr) == len(w.store.indices("train")) and len(va) == len(w.store.indices("val"))
    for d in (tr, va):
        for i in range(len(d)):
            it = d[i]
            key = (it["unit"], it["cycle"])
            t = w.truth[key]
            raw = np.concatenate([blocks_ref(t["w"]), blocks_ref(t["x_s"])], axis=1).astype(np.float32).astype(np.float64)
            want = (raw - s["mean"]) / np.maximum(s["std"], st.STD_FLOOR)
            assert it["x"].dtype == np.float32 and it["x"].shape == want.shape == (-(-t["n"] // 10), 18)
            assert np.allclose(it["x"], want, rtol=1e-4, atol=1e-4)
            assert it["y"] == t["y"] and it["fc"] == t["fc"] and it["hs"] == t["hs"]


def test_g27_ncmapss_batches_hold_w_and_xs_only(ncready):
    w = ncready
    tr, _ = ds.ncmapss_datasets(w.store, w.stats_path)
    b = ds.collate_ncmapss([tr[i] for i in range(len(tr))])
    assert set(b) == {"x", "length", "length_mask", "y", "unit", "cycle", "fc", "hs"}
    assert b["x"].shape[2] == 18 == len(w.store.channels)
    lengths = [-(-w.truth[(u, c)]["n"] // 10) for u, c in zip(b["unit"].tolist(), b["cycle"].tolist())]
    assert b["length"].tolist() == lengths and b["length_mask"].sum(dim=1).tolist() == lengths
    for r, t in enumerate(lengths):
        assert np.all(b["x"][r, t:].numpy() == 0.0) and np.isfinite(b["x"][r].numpy()).all()
    assert b["y"].dtype == torch.float32 and b["x"].dtype == torch.float32
    # no column of the batch is a theta or X_v column: every column is the normalized W or X_s column, in that order
    u, c = b["unit"][0].item(), b["cycle"][0].item()
    s = ds.ncmapss_stats(w.store, w.stats_path)
    t = w.truth[(u, c)]
    for j, name in enumerate(w.store.channels):
        col = (np.concatenate([blocks_ref(t["w"]), blocks_ref(t["x_s"])], axis=1)[:, j] - s["mean"][j]) / s["std"][j]
        assert np.allclose(b["x"][0, : lengths[0], j].numpy(), col, rtol=1e-4, atol=1e-4), name


def test_r15_eval_segments_are_refused_unless_eval_ok(ncready):
    w = ncready
    s = ds.ncmapss_stats(w.store, w.stats_path)
    with pytest.raises(PermissionError, match="EVAL"):
        ds.NcmapssDataset(w.store, "eval", s["mean"], s["std"])
    e = ds.NcmapssDataset(w.store, "eval", s["mean"], s["std"], eval_ok=True)
    assert len(e) == len(w.store.indices("eval")) and {e[i]["unit"] for i in range(len(e))} == {11, 14, 15}
    with pytest.raises(ValueError, match="split"):
        ds.NcmapssDataset(w.store, "test", s["mean"], s["std"])
    for mean, std in ((s["mean"][:3], s["std"][:3]), (s["mean"][:3], s["std"]), (s["mean"], s["std"][:3])):
        with pytest.raises(ValueError, match="mean and std"):
            ds.NcmapssDataset(w.store, "train", mean, std)


def test_ncmapss_statistics_must_be_the_train_unit_statistics(ncready):
    w = ncready
    rec = json.loads(w.stats_path.read_text())
    out = w.root / "other_stats.json"
    for change, match in (
        ({"kind": "alldev"}, "kind"),
        ({"channels": rec["channels"][::-1]}, "channels"),
        ({"train_groups": sorted(rec["train_groups"] + [10])}, "TRAIN units"),
        ({"train_flight_ids": rec["train_flight_ids"][1:]}, "TRAIN segments"),
    ):
        out.write_text(json.dumps({**rec, **change}))
        with pytest.raises(ValueError, match=match):
            ds.ncmapss_stats(w.store, out)
    out.write_text(json.dumps(rec))
    assert ds.ncmapss_stats(w.store, out)["kind"] == "ncmapss_train"


def test_ncmapss_loader(ncready):
    w = ncready
    tr, _ = ds.ncmapss_datasets(w.store, w.stats_path)
    a = order_of_nc(ds.make_loader(tr, 3, shuffle=True, seed=1))
    b = order_of_nc(ds.make_loader(tr, 3, shuffle=True, seed=1))
    assert a == b and sorted(a) == sorted((tr[i]["unit"], tr[i]["cycle"]) for i in range(len(tr)))


def order_of_nc(loader):
    return [(u, c) for b in loader for u, c in zip(b["unit"].tolist(), b["cycle"].tolist())]


# ------------------------------------------------------------------------------------------ G2.7, structural
def test_g27_the_dataset_side_has_no_path_to_theta_and_xv(ncready):
    w = ncready
    (w.cache_dir / nc.file_names("DS02")[1]).unlink()  # no analysis file at all: the datasets still work
    code = (
        "import sys, builtins\n"
        "from data import datasets as ds, ncmapss as nc\n"
        "opened = []\n"
        "ro = builtins.open\n"
        "def spy(f, *a, **k):\n"
        "    opened.append(str(f)); return ro(f, *a, **k)\n"
        "builtins.open = spy\n"
        f"store = nc.NcmapssStore({str(w.cache_dir)!r}, {str(w.splits_path)!r})\n"
        f"tr, va = ds.ncmapss_datasets(store, {str(w.stats_path)!r})\n"
        "b = ds.collate_ncmapss([tr[i] for i in range(len(tr))])\n"
        "assert b['x'].shape[2] == 18\n"
        "assert not [p for p in opened if 'analysis' in p], opened\n"
        "bad = [m for m in sys.modules if m.endswith('ncmapss_analysis')]\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
