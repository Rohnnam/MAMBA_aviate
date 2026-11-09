"""P7.1. The W-summary file as the target of the adversary: loading checks, z-scoring with the TRAIN cycles only, lookup by (unit, cycle)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

from audit import erasure, targets
from p7_synth import make_store2, make_wsum


@pytest.fixture()
def setup(tmp_path):
    store, stats = make_store2(tmp_path / "data")
    wsum, path, manifest = make_wsum(store, tmp_path)
    return store, wsum, path, manifest


def test_load_wsummaries_with_manifest(setup):
    store, wsum, path, manifest = setup
    w = erasure.load_wsummaries(store, manifest=manifest)
    assert w["wsum"].shape == (store.n_segments, 6) and w["names"] == list(erasure.W_SUMMARIES) and w["file"] == path.name
    assert np.array_equal(w["wsum"], wsum)


def test_load_wsummaries_stops_on_a_changed_file(setup):
    store, wsum, path, manifest = setup
    manifest.write_text("0" * 64 + f"  data/cache/ncmapss/{path.name}\n", encoding="utf-8")
    with pytest.raises(targets.InputMismatch, match="differs"):
        erasure.load_wsummaries(store, manifest=manifest)


def test_load_wsummaries_stops_on_other_units_or_names(setup, tmp_path):
    store, wsum, path, manifest = setup
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    bad = dict(d, unit=d["unit"] + 1)
    np.savez(path, **bad)
    with pytest.raises(targets.InputMismatch, match="'unit'"):
        erasure.load_wsummaries(store)
    bad = dict(d, names=np.array(["a", "b", "c", "d", "e", "f"]))
    np.savez(path, **bad)
    with pytest.raises(targets.InputMismatch, match="summaries"):
        erasure.load_wsummaries(store)
    np.savez(path, **dict(d, wsum=np.where(np.arange(d["wsum"].size).reshape(d["wsum"].shape) == 3, np.nan, d["wsum"])))
    with pytest.raises(targets.InputMismatch, match="finite"):
        erasure.load_wsummaries(store)


def test_load_wsummaries_stops_when_the_file_is_missing(setup):
    store, wsum, path, manifest = setup
    path.unlink()
    with pytest.raises(targets.InputMismatch, match="missing"):
        erasure.load_wsummaries(store)


def test_wtargets_zscore_with_the_fit_rows_only(setup):
    store, wsum, path, manifest = setup
    train = store.indices("train")
    wt = erasure.WTargets(store, wsum, train)
    assert np.allclose(wt.mean, wsum[train].mean(axis=0)) and np.allclose(wt.std, wsum[train].std(axis=0))
    z = wt.z[train].astype(np.float64)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-5) and np.allclose(z.std(axis=0), 1, atol=1e-5)
    assert wt.fit_units == store.units("train")
    # an EVAL value does not move the statistics
    wsum2 = wsum.copy()
    wsum2[store.indices("eval")] += 1000.0
    wt2 = erasure.WTargets(store, wsum2, train)
    assert np.array_equal(wt.mean, wt2.mean) and np.array_equal(wt.std, wt2.std)


def test_wtargets_lookup_by_unit_and_cycle_in_any_order(setup):
    store, wsum, path, manifest = setup
    wt = erasure.WTargets(store, wsum, store.indices("train"))
    idx = np.array([40, 3, 120, 7])
    unit, cycle = store.arrays["unit"][idx], store.arrays["cycle"][idx]
    assert np.array_equal(wt.rows(unit, cycle), wt.z[idx])
    with pytest.raises(KeyError):
        wt.rows(np.array([2]), np.array([9999]))


def test_wtargets_stops_on_a_constant_summary(setup):
    store, wsum, path, manifest = setup
    wsum = wsum.copy()
    wsum[:, 2] = 4.0
    with pytest.raises(ValueError, match="constant"):
        erasure.WTargets(store, wsum, store.indices("train"))
