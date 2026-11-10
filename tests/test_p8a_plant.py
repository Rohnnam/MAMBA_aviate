"""P8.2, P8.3, P8.9, P8.11. Planted conditions, control masks, per-flight summaries. Made-up flights only."""
import numpy as np
import pytest

from audit import p8_constants as pc
from audit import p8_flights as pf
from audit import p8_plant as pp

STD_FLOOR = 1e-6


def prepare_input(x_raw, mean, std):  # the function of data/ngafid.py (P2.2), written out for the comparison
    x = np.asarray(x_raw, dtype=np.float32)
    miss = ~np.isfinite(x)
    xs = np.where(miss, np.float32(np.nan), x)
    t = xs.shape[0]
    ok = ~np.isnan(xs)
    idx = np.where(ok, np.arange(t)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    filled = np.take_along_axis(xs, idx, axis=0)
    std32 = np.maximum(np.asarray(std, dtype=np.float64), STD_FLOOR).astype(np.float32)
    z = (filled - np.asarray(mean, dtype=np.float32)) / std32
    return np.where(np.isnan(z), np.float32(0.0), z).astype(np.float32), miss


def raw_flight(t=60, c=5, seed=0, lead_nan=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(t, c)).astype(np.float32) * np.arange(1, c + 1, dtype=np.float32) + 10.0
    x[:lead_nan, 2] = np.nan  # the OAT-like column starts with a gap
    x[20:25, 2] = np.nan
    return x


MEAN = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
STD = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def item_of(x_raw, y):
    z, miss = prepare_input(x_raw, MEAN, STD)
    return {"x": z, "miss": miss, "phase": np.arange(z.shape[0]) % 6, "y_binary": y, "y_class": 3 * y, "master_index": 1, "fold": 1}


def test_oat_shift_equals_shifting_the_raw_values_before_prepare_input():
    raw = raw_flight()
    sigma_dev = 3.3  # DEV sigma; the fold sigma is STD[2] = 3.0
    it = item_of(raw, 1)
    out = pp.plant_oat(it, 1.0, sigma_dev, STD[2], oat_col=2)
    raw2 = raw.copy()
    raw2[:, 2] += np.float32(1.0 * sigma_dev)  # the NaN positions stay NaN
    ref, _ = prepare_input(raw2, MEAN, STD)
    assert np.allclose(out["x"], ref, atol=1e-4)
    assert np.array_equal(out["miss"], it["miss"])
    assert np.all(out["x"][:3, 2] == 0.0)  # no value yet: stays 0


def test_after_flights_and_other_channels_are_not_touched_and_the_input_item_is_not_changed():
    raw = raw_flight()
    after = item_of(raw, 0)
    out = pp.plant_oat(after, 2.0, 3.0, 3.0, 2)
    assert np.array_equal(out["x"], after["x"])
    before = item_of(raw, 1)
    keep = before["x"].copy()
    out = pp.plant_oat(before, 2.0, 3.0, 3.0, 2)
    assert np.array_equal(before["x"], keep)  # the original is unchanged
    other = [c for c in range(5) if c != 2]
    assert np.array_equal(out["x"][:, other], before["x"][:, other])


@pytest.mark.parametrize("k", [0.5, 1.0, 2.0])
def test_f5_shift_size_in_sigma_units(k):
    raw = raw_flight()
    out = pp.plant_oat(item_of(raw, 1), k, 3.0, 3.0, 2)
    base = item_of(raw, 1)
    d = (out["x"][:, 2] - base["x"][:, 2])[5:20]
    assert np.allclose(d, k, atol=1e-5)


def test_drift_is_linear_from_0_to_sigma_over_the_flight():
    raw = raw_flight(t=101, lead_nan=0)
    sigma_dev, std_fold = 2.0, STD[1]
    out = pp.plant_drift(item_of(raw, 1), 1.0, sigma_dev, std_fold, col=1)
    base = item_of(raw, 1)
    d = out["x"][:, 1] - base["x"][:, 1]
    assert d[0] == pytest.approx(0.0, abs=1e-6) and d[-1] == pytest.approx(sigma_dev / std_fold, abs=1e-5)
    assert np.allclose(np.diff(d), (sigma_dev / std_fold) / 100.0, atol=1e-5)
    assert np.array_equal(out["x"][:, [0, 2, 3, 4]], base["x"][:, [0, 2, 3, 4]])
    assert np.array_equal(pp.plant_drift(item_of(raw, 0), 1.0, 2.0, 2.0, 1)["x"], item_of(raw, 0)["x"])


def test_f6_keeps_long_before_and_short_after():
    y = np.array([1, 1, 0, 0, 1, 0])
    d = np.array([100.0, 300.0, 100.0, 300.0, 200.0, 200.0])
    keep = pp.keep_f6(y, d, 200.0)
    assert list(keep) == [False, True, True, False, True, True]  # a flight at exactly the median stays


def test_mask_channels_op_only_and_mon_only():
    it = item_of(raw_flight(), 1)
    out = pp.mask_channels(it, [0, 1, 3, 4])  # "op-only": the non-operational channels (here 0, 1, 3, 4) are zero and masked
    assert np.all(out["x"][:, [0, 1, 3, 4]] == 0.0) and np.all(out["miss"][:, [0, 1, 3, 4]])
    assert np.array_equal(out["x"][:, 2], it["x"][:, 2]) and np.array_equal(out["miss"][:, 2], it["miss"][:, 2])
    assert np.array_equal(out["phase"], it["phase"])
    mon = pp.mask_channels(it, [2], zero_phase=True)
    assert np.all(mon["x"][:, 2] == 0.0) and np.all(mon["miss"][:, 2]) and np.all(mon["phase"] == 0)
    assert np.any(it["phase"] != 0)  # the original keeps its phase


class FakeBase:
    def __init__(self, n=6):
        self.ids = [100 + i for i in range(n)]

    def item(self, mi):
        return item_of(raw_flight(seed=mi), int(mi) % 2)

    def __len__(self):
        return len(self.ids)


def test_transformed_dataset_subset_and_function():
    base = FakeBase()
    ds = pp.TransformedDataset(base, lambda it: pp.mask_channels(it, [0]), ids=[101, 103, 105])
    assert len(ds) == 3 and ds.ids == [101, 103, 105]
    assert np.all(ds[1]["x"][:, 0] == 0.0) and ds[1]["master_index"] == 1  # item_of sets master_index 1; the id picks the flight
    with pytest.raises(KeyError):
        pp.TransformedDataset(base, None, ids=[999])
    assert np.array_equal(pp.TransformedDataset(base)[0]["x"], base.item(100)["x"])


# ------------------------------------------------------------------------------------------------ summaries
COLS = {"OAT": 0, "IAS": 1, "VSpd": 2, "AltMSL": 3}
DM = {"AltMSL": 1000.0, "IAS": 80.0}
DS = {"AltMSL": 500.0, "IAS": 20.0}


def test_summary_names_are_the_plan_order():
    assert list(pf.SUMMARY_NAMES) == pc.constants()["OP_SUMMARIES"]


def test_flight_summary_values_and_gaps():
    x = np.zeros((10, 4))
    x[:, 0] = [10, 10, np.nan, 20, 20, 20, 20, 20, 20, 20]
    x[:, 1] = np.arange(10)
    x[:, 2] = [1, -1, 1, -1, 1, -1, 1, -1, 1, np.inf]
    x[:, 3] = 1000.0
    s = pf.flight_summary(x, COLS, 8, DM, DS)
    assert s["duration"] == 10.0
    assert s["oat_mean"] == pytest.approx(np.mean([10, 10, 20, 20, 20, 20, 20, 20, 20]))
    assert s["ias_mean"] == pytest.approx(4.5)
    assert s["vspd_std"] == pytest.approx(np.std([1, -1, 1, -1, 1, -1, 1, -1, 1]))  # inf is not a valid value
    assert s["profile"].shape == (8, 2) and np.allclose(s["profile"][:, 0], 0.0)


def test_flight_without_a_channel_has_nan_summary_and_no_profile():
    x = np.full((6, 4), np.nan)
    x[:, 0] = 5.0
    s = pf.flight_summary(x, COLS, 4, DM, DS)
    assert np.isnan(s["alt_mean"]) and s["profile"] is None and s["oat_mean"] == 5.0


def test_build_table_alignment_and_op_matrix():
    flights = {7: np.tile(np.arange(4.0), (5, 1)) + 1, 3: np.tile(np.arange(4.0), (9, 1)) + 2}
    t = pf.build_table([7, 3], lambda mi: flights[mi], COLS, 4, DM, DS)
    assert list(t["ids"]) == [7, 3] and list(t["duration"]) == [5.0, 9.0] and t["ok_profile"].all()
    m = pf.op_matrix(t)
    assert m.shape == (2, 5) and list(m[:, 3]) == [5.0, 9.0]
    m2 = pf.op_matrix(t, rows=[1], oat_shift=[2.5])
    assert m2[0, 2] == pytest.approx(t["oat_mean"][1] + 2.5)


def test_sigmas():
    s = pf.sigmas([100.0, 200.0, 300.0], 4.0)
    assert s["sigma_oat"] == 4.0 and s["sigma_duration"] == pytest.approx(np.std([100.0, 200.0, 300.0]))
    with pytest.raises(ValueError):
        pf.sigmas([5.0, 5.0], 4.0)
