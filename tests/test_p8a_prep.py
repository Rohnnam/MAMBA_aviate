"""The flight table, its record, the before/after split and the files, on made-up flights."""
import numpy as np
import pytest

from audit import matched_pairs as mp
from audit import p8_flights as pf
from audit import p8_prep as pp

COLS = {"OAT": 18, "IAS": 19, "VSpd": 20, "AltMSL": 22}
MEAN = {"OAT": 15.0, "IAS": 90.0, "VSpd": 0.0, "AltMSL": 3000.0}
STD = {"OAT": 8.0, "IAS": 30.0, "VSpd": 500.0, "AltMSL": 1500.0}


def fake_flights(n=12, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        t = int(rng.integers(80, 160))
        x = np.full((t, 23), np.nan)
        ph = np.linspace(0, np.pi, t)
        x[:, 22] = 3000 + 2000 * np.sin(ph) + rng.normal(0, 30, t)
        x[:, 19] = 90 + 30 * np.sin(ph) + rng.normal(0, 2, t)
        x[:, 18] = 15 + rng.normal(0, 3) + rng.normal(0, 0.1, t)
        x[:, 20] = np.gradient(x[:, 22]) * 60
        out[1000 + i] = x
    if 1011 in out:
        out[1011][:, 22] = np.nan  # no altitude at all: no profile
    return out


def test_table_record_and_split_and_dtw():
    fl = fake_flights()
    ids = sorted(fl)
    t = pf.build_table(ids, lambda mi: fl[mi], COLS, 32, MEAN, STD)
    sig = pf.sigmas(t["duration"], STD["OAT"])
    rec = pp.table_record(t, sig, 32)
    assert rec["n_flights"] == 12 and rec["n_with_profile"] == 11 and rec["n_without_profile"] == 1
    assert rec["summaries"]["alt_mean"]["n_nan"] == 1 and rec["summaries"]["duration"]["n_nan"] == 0
    assert rec["sigma_oat"] == 8.0 and rec["sigma_duration"] > 0 and len(rec["sha256_profile"]) == 64
    label = {mi: (i % 2) for i, mi in enumerate(ids)}  # 1000 after, 1001 before, ...
    rb, ra, ib, ia = pp.split_before_after(t, ids, lambda mi: label[mi])
    assert 1011 not in set(ib) | set(ia)  # no profile: not a pair member
    assert set(ib) | set(ia) == set(ids) - {1011}
    assert all(label[int(m)] == 1 for m in ib) and all(label[int(m)] == 0 for m in ia)
    assert np.array_equal(t["ids"][rb], ib) and np.array_equal(t["ids"][ra], ia)
    d = mp.dtw_table(t["profile"][rb], t["profile"][ra])
    assert d.shape == (ib.size, ia.size) and np.isfinite(d).all() and (d >= 0).all()


def test_save_and_load_round_trip(tmp_path):
    fl = fake_flights(6)
    ids = sorted(fl)
    t = pf.build_table(ids, lambda mi: fl[mi], COLS, 16, MEAN, STD)
    pp.save_npz_atomic(tmp_path / "runs" / "P8_cache" / pp.TABLE_NPZ, **t)
    back = pp.load_table(tmp_path, "runs/P8_cache")
    for k in t:
        assert np.array_equal(np.asarray(t[k]), back[k], equal_nan=True) if back[k].dtype.kind == "f" else np.array_equal(t[k], back[k])
    assert not list((tmp_path / "runs" / "P8_cache").glob("*.tmp*"))


def test_write_json_atomic(tmp_path):
    pp.write_json_atomic(tmp_path / "a" / "b.json", {"z": 1, "a": [1, 2]})
    assert (tmp_path / "a" / "b.json").read_text().startswith("{")
    assert not list((tmp_path / "a").glob("*.tmp"))


def test_sha256_array_changes_with_a_value():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = a.copy()
    b[1, 2] += 1
    assert pp.sha256_array(a) == pp.sha256_array(a.copy()) and pp.sha256_array(a) != pp.sha256_array(b)
