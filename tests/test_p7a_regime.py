"""P7.5. k-means, the regime normalizer, the regime dataset. Made-up numbers; the EVAL units are never read by a fit (R15)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

from audit import erasure
from data.datasets import NcmapssDataset, collate_ncmapss
from models import p7_models
from p7_synth import make_store2


def blobs(k=3, n=300, seed=0, sep=6.0):
    rng = np.random.default_rng(seed)
    centers = np.array([[sep * i, -sep * i, 0.5 * sep * i, 0.0] for i in range(k)])
    x = np.concatenate([c + rng.standard_normal((n, 4)) for c in centers])
    return x, np.repeat(np.arange(k), n), centers


def test_kmeans_finds_separated_blobs_and_is_deterministic():
    x, true, centers = blobs()
    c1, lab1, in1 = erasure.kmeans(x, 3, seed=0)
    c2, lab2, in2 = erasure.kmeans(x, 3, seed=0)
    assert np.array_equal(c1, c2) and np.array_equal(lab1, lab2) and in1 == in2
    order = np.argsort(c1[:, 0])
    assert np.allclose(c1[order], centers, atol=0.3)
    # every true blob is one cluster
    for j in range(3):
        assert len(set(lab1[true == j].tolist())) == 1


def test_kmeans_handles_fewer_distinct_points_than_clusters_without_failing():
    x = np.repeat(np.array([[0.0, 0, 0, 0], [5.0, 5, 5, 5]]), 50, axis=0)
    c, lab, inertia = erasure.kmeans(x, 3, seed=0, n_init=2)
    assert c.shape == (3, 4) and lab.shape == (100,) and np.isfinite(inertia)


def test_kmeans_needs_at_least_k_points():
    with pytest.raises(ValueError):
        erasure.kmeans(np.zeros((2, 4)), 3)


def regime_data(k=3, n=400, seed=1):
    w, true, _ = blobs(k, n, seed)
    rng = np.random.default_rng(seed + 1)
    xs = rng.standard_normal((w.shape[0], 14)) * (1 + true)[:, None] + 10.0 * true[:, None]  # each regime has its own mean and spread of X_s
    return w, xs, true


def test_regime_normalizer_gives_zero_mean_and_unit_deviation_in_every_regime():
    w, xs, true = regime_data()
    rn = erasure.RegimeNormalizer.fit(w, xs, 3, seed=0)
    out = rn.transform(w, xs)
    lab = rn.assign(w)
    assert out.dtype == np.float32 and out.shape == xs.shape
    for j in range(3):
        sel = out[lab == j].astype(np.float64)
        assert np.allclose(sel.mean(axis=0), 0, atol=1e-4) and np.allclose(sel.std(axis=0), 1, atol=1e-4)
    assert rn.counts.sum() == w.shape[0] and rn.k == 3


def test_regime_normalizer_uses_the_dev_statistics_for_new_steps():
    w, xs, true = regime_data()
    rn = erasure.RegimeNormalizer.fit(w, xs, 3, seed=0)
    w2 = w[:50] + 0.01
    xs2 = xs[:50] + 100.0
    out = rn.transform(w2, xs2)
    lab = rn.assign(w2)
    want = (xs2 - rn.means[lab]) / rn.stds[lab]
    assert np.allclose(out, want, atol=1e-4)


def test_regime_fit_stops_on_a_tiny_regime():
    w, xs, _ = regime_data()
    with pytest.raises(erasure.RegimeFitError, match="dev steps"):
        erasure.RegimeNormalizer.fit(w, xs, 3, seed=0, min_steps=10_000)


def test_regime_fit_stops_on_a_constant_channel_in_a_regime():
    w, xs, true = regime_data()
    xs[true == 1, 4] = 7.0
    with pytest.raises(erasure.RegimeFitError, match="standard deviation"):
        erasure.RegimeNormalizer.fit(w, xs, 3, seed=0)


def test_regime_normalizer_save_and_load(tmp_path):
    w, xs, _ = regime_data()
    rn = erasure.RegimeNormalizer.fit(w, xs, 3, seed=0)
    rn.save(tmp_path / "r.npz")
    rn2 = erasure.RegimeNormalizer.load(tmp_path / "r.npz")
    assert np.array_equal(rn.centers, rn2.centers) and np.array_equal(rn.means, rn2.means) and np.array_equal(rn.stds, rn2.stds) and np.array_equal(rn.counts, rn2.counts)
    assert np.array_equal(rn.transform(w[:20], xs[:20]), rn2.transform(w[:20], xs[:20])) and rn2.inertia == pytest.approx(rn.inertia)


def test_fit_regime_normalizer_reads_the_dev_segments_only(tmp_path):
    store, stats = make_store2(tmp_path)
    dev_index = {int(i) for s in ("train", "val") for i in store.indices(s)}
    seen = []
    orig = store.segment

    def spy(i):
        seen.append(int(i))
        return orig(i)

    store.segment = spy
    rn = p7_models.fit_regime_normalizer(store, stats, k=3, seed=0, min_steps=20)
    assert set(seen) == dev_index and not set(seen) & {int(i) for i in store.indices("eval")}
    off = store.offsets
    assert rn.k == 3 and int(rn.counts.sum()) == int(sum(off[i + 1] - off[i] for i in dev_index))


def test_regime_dataset_layout_w_part_and_eval_guard(tmp_path):
    store, stats = make_store2(tmp_path)
    rn = p7_models.fit_regime_normalizer(store, stats, k=3, seed=0, min_steps=20)
    ds = p7_models.RegimeDataset(store, "train", stats["mean"], stats["std"], rn)
    ref = NcmapssDataset(store, "train", stats["mean"], stats["std"])
    a, b = ds[3], ref[3]
    assert a["x"].shape == b["x"].shape == (b["x"].shape[0], 18) and a["x"].dtype == np.float32
    assert np.array_equal(a["x"][:, :4], b["x"][:, :4])  # W as in F*-N
    assert not np.allclose(a["x"][:, 4:], b["x"][:, 4:])  # X_s is regime-normalized
    assert (a["y"], a["unit"], a["cycle"], a["fc"]) == (b["y"], b["unit"], b["cycle"], b["fc"])
    batch = collate_ncmapss([ds[0], ds[1], ds[2]])
    assert batch["x"].shape[-1] == 18
    with pytest.raises(PermissionError):
        p7_models.RegimeDataset(store, "eval", stats["mean"], stats["std"], rn)
    ev = p7_models.RegimeDataset(store, "eval", stats["mean"], stats["std"], rn, eval_ok=True)
    assert len(ev) == int(store.indices("eval").size)


def test_planned_runs_and_run_ids():
    runs = p7_models.planned_runs()
    assert [r[0] for r in runs] == ["GRL_l0.01_ds02_s0", "GRL_l0.1_ds02_s0", "GRL_l0.3_ds02_s0", "GRL_l1_ds02_s0", "GRL_l3_ds02_s0", "F4_ds02_s0", "REGN_ds02_s0"]
    assert [r[2] for r in runs] == [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, None]
    assert len({r[0] for r in runs}) == 7
    with pytest.raises(ValueError):
        p7_models.run_id("grl")
    with pytest.raises(ValueError):
        p7_models.run_id("nope")
