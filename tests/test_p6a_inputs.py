"""P6.1, P6.2. The inputs of F1 and F2 (DEC-50 c). Synthetic data only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

from data import ncmapss as nc
from data.datasets import NcmapssDataset, collate_ncmapss
from models.ncmapss_models import N_W, N_XS, ncmapss_inputs
from models.p6_models import N_HEALTH, P6Dataset, c_max_of, extra_channels
from p6_synth import UNITS, X_S_OFFSET, make_store


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_store(tmp_path_factory.mktemp("p6a"))


def test_c_max_is_the_largest_train_cycle(world):
    store, _ = world
    assert c_max_of(store) == max(n for sp, _, n in UNITS.values() if sp == "train") == 8


def test_f1_has_one_health_channel_that_is_c_over_cmax(world):
    store, stats = world
    ds = P6Dataset(store, "val", stats["mean"], stats["std"], "f1")
    assert len(ds) == UNITS[10][2]
    for i in range(len(ds)):
        item, seg = ds[i], store.segment(int(ds.index[i]))
        x = item["x"]
        assert x.dtype == np.float32 and x.shape == (seg.w.shape[0], N_W + N_HEALTH["f1"]) and x.shape[1] == 5
        assert np.all(x[:, N_W] == np.float32(seg.cycle / 8.0))
        assert np.allclose(x[:, :N_W], nc.normalize(seg.w, stats["mean"][:N_W], stats["std"][:N_W]))
        assert x[:, N_W:].max() <= 1.0 + 1e-6 and x[:, N_W:].min() > 0.0


def test_f2_health_channels_are_zero(world):
    store, stats = world
    ds = P6Dataset(store, "train", stats["mean"], stats["std"], "f2")
    for i in range(len(ds)):
        x = ds[i]["x"]
        assert x.shape[1] == N_W + N_XS == 18
        assert np.all(x[:, N_W:] == 0.0)


@pytest.mark.parametrize("variant", ["f1", "f2"])
def test_no_x_s_value_reaches_the_input(world, variant):
    store, stats = world
    ds = P6Dataset(store, "train", stats["mean"], stats["std"], variant)
    allx = np.concatenate([ds[i]["x"] for i in range(len(ds))])
    assert np.abs(allx).max() < X_S_OFFSET / 2  # X_s sits near 100 in the synthetic file. W is z-scored, c / c_max is in (0, 1]


@pytest.mark.parametrize("variant", ["f1", "f2"])
def test_batches_have_the_f_star_n_layout(world, variant):
    store, stats = world
    ds = P6Dataset(store, "train", stats["mean"], stats["std"], variant)
    b = collate_ncmapss([ds[0], ds[1], ds[2]])
    inp = ncmapss_inputs(b)
    assert inp["x_operational"].shape[-1] == N_W
    assert inp["x_monitoring"].shape[-1] == N_HEALTH[variant]
    assert inp["x_mixed"].shape[-1] == 0
    assert not inp["m_monitoring"].any() and not inp["m_operational"].any()


def test_eval_is_refused_without_the_flag(world):
    store, stats = world
    with pytest.raises(PermissionError):
        P6Dataset(store, "eval", stats["mean"], stats["std"], "f1")
    P6Dataset(store, "eval", stats["mean"], stats["std"], "f1", eval_ok=True)  # extraction (P6B) uses the flag


def test_the_class_is_an_ncmapss_dataset_and_unknown_variants_stop(world):
    store, stats = world
    assert issubclass(P6Dataset, NcmapssDataset)  # make_loader picks the N-CMAPSS collate with isinstance
    with pytest.raises(ValueError):
        P6Dataset(store, "train", stats["mean"], stats["std"], "f3")
    with pytest.raises(ValueError):
        extra_channels("f3", 3, 1, 8)
