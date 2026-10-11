"""G2.1 on the fake world: scripts/verify_ngafid_cache.py passes on a good cache and finds each kind of damage.

The damage is made in a way that gets past the cheaper checks, so that the parquet comparison itself is tested:
the cache file is changed AND the manifest is updated to the new file, so size and checksum still agree.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from data import ngafid as ng
from scripts import build_ngafid_cache as bc
from scripts import verify_ngafid_cache as vf

try:
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_world import make_world


@pytest.fixture()
def built(tmp_path):
    w = make_world(tmp_path / "w", n_parts=4, flights_per_part=6, n_extra=2, seed=21)
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=lambda m: None,
    )
    return w


def run_verify(w, **kw):
    args = dict(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, log=lambda m: None,
    )
    args.update(kw)
    return vf.verify(**args)


def rewrite(w, mi, x=None, ts=None):
    """Replace a cache file and make the manifest agree with the new file."""
    m = json.loads(w.manifest_path.read_text())
    x0, ts0 = ng.read_cache_file(ng.cache_path(mi, w.cache_dir))
    data = ng.npz_bytes(x0 if x is None else x, ts0 if ts is None else ts)
    ng.write_bytes_atomic(ng.cache_path(mi, w.cache_dir), data)
    rows, _, _, part = m["flights"][str(mi)]
    m["flights"][str(mi)] = [rows, len(data), ng.sha256_bytes(data), part]
    w.manifest_path.write_text(json.dumps(m))


def test_good_cache_passes_g21(built):
    r = run_verify(built)
    assert r["ok"] and r["errors"] == [] and r["n_compared"] == r["n_flights"] == len(built.bench)
    assert any("inf values" in s for s in r["info"])


def test_sample_checks_only_that_many_flights(built):
    r = run_verify(built, sample=5)
    assert r["ok"] and r["n_flights"] == 5 and r["n_compared"] == 5
    r2 = run_verify(built, sample=5)
    assert r2["checked_ids"] == r["checked_ids"]  # the same sample every time (seed 0)
    ids = r["checked_ids"]
    assert len(set(ids)) == 5 and set(ids) <= set(built.bench) and ids != sorted(built.bench)[:5]
    assert run_verify(built, sample=5, seed=1)["checked_ids"] != ids
    assert run_verify(built, sample=10**6)["n_flights"] == len(built.bench)


def test_one_changed_value_is_found_by_the_parquet_comparison(built):
    mi = built.dev[1]
    x, _ = ng.read_cache_file(ng.cache_path(mi, built.cache_dir))
    x = x.copy()
    x[4, 5] += np.float32(0.001)
    rewrite(built, mi, x=x)
    r = run_verify(built)
    assert not r["ok"] and any(e.startswith(f"{mi}: 1 values differ") for e in r["errors"])


def test_a_nan_turned_into_a_number_is_found(built):
    for mi in built.bench:
        x, _ = ng.read_cache_file(ng.cache_path(mi, built.cache_dir))
        if np.isnan(x).any():
            break
    x = np.nan_to_num(x.copy(), nan=0.0)
    rewrite(built, mi, x=x)
    r = run_verify(built)
    assert not r["ok"] and any(e.startswith(f"{mi}:") for e in r["errors"])


def test_float64_array_and_wrong_shape_are_found(built):
    a, b = built.bench[0], built.bench[1]
    x, ts = ng.read_cache_file(ng.cache_path(a, built.cache_dir))
    rewrite(built, a, x=x.astype(np.float64))
    xb, tsb = ng.read_cache_file(ng.cache_path(b, built.cache_dir))
    rewrite(built, b, x=xb[:-1], ts=tsb[:-1])
    r = run_verify(built)
    msgs = " | ".join(r["errors"])
    assert not r["ok"] and f"{a}: cache array float64" in msgs and f"{b}: cache array" in msgs


def test_changed_timestep_is_found(built):
    mi = built.bench[2]
    _, ts = ng.read_cache_file(ng.cache_path(mi, built.cache_dir))
    rewrite(built, mi, ts=ts + 1)
    r = run_verify(built)
    assert not r["ok"] and any(e == f"{mi}: timestep differs" for e in r["errors"])


def test_file_damage_without_a_manifest_update_is_found_by_the_checksum(built):
    mi = built.bench[3]
    f = ng.cache_path(mi, built.cache_dir)
    raw = bytearray(f.read_bytes())
    raw[-5] ^= 0x01
    f.write_bytes(bytes(raw))
    r = run_verify(built)
    assert not r["ok"] and any(e == f"{mi}: sha256 differs from the manifest" for e in r["errors"])


def test_missing_file_and_wrong_size_are_found(built):
    a, b = built.bench[0], built.bench[1]
    ng.cache_path(a, built.cache_dir).unlink()
    f = ng.cache_path(b, built.cache_dir)
    f.write_bytes(f.read_bytes() + b"x")
    r = run_verify(built)
    assert not r["ok"] and f"{a}: file missing" in r["errors"] and any(e.startswith(f"{b}: size") for e in r["errors"])


def test_manifest_that_lists_other_flights_than_the_splits_is_found(built):
    m = json.loads(built.manifest_path.read_text())
    gone = built.bench[0]
    m["flights"].pop(str(gone))
    m["flights"]["999999"] = [1, 1, "0" * 64, 0]
    built.manifest_path.write_text(json.dumps(m))
    r = run_verify(built)
    assert not r["ok"]
    assert any("not in the manifest" in e for e in r["errors"]) and any("not benchmark flights" in e for e in r["errors"])


def test_manifest_with_other_channels_or_hashes_is_found(built):
    m = json.loads(built.manifest_path.read_text())
    m["channels"] = m["channels"][::-1]
    built.manifest_path.write_text(json.dumps(m))
    r = run_verify(built)
    assert any("channels differ" in e for e in r["errors"])
    assert r["n_compared"] == 0 and not r["ok"]  # a bad manifest stops the run before any file is compared
    m["channels"] = m["channels"][::-1]
    m["channels_yaml_sha256"] = "2" * 64
    built.manifest_path.write_text(json.dumps(m))
    assert any("channels_ngafid.yaml differs" in e for e in run_verify(built)["errors"])
    m["channels_yaml_sha256"] = ng.sha256_file(built.channels_path)
    m["header"]["sha256"] = "1" * 64
    built.manifest_path.write_text(json.dumps(m))
    assert any("differs from the file the cache was built from" in e for e in run_verify(built)["errors"])
    m["header"]["sha256"] = ng.sha256_file(built.header_path)
    m["schema"] = "ngafid_cache/0"
    built.manifest_path.write_text(json.dumps(m))
    assert any("schema" in e for e in run_verify(built)["errors"])


def test_missing_manifest_is_an_error_not_a_crash(built):
    built.manifest_path.unlink()
    r = run_verify(built)
    assert not r["ok"] and "build_ngafid_cache" in r["errors"][0]


def test_flight_missing_in_parquet_is_found(built):
    mi = built.bench[4]
    part = built.parquet_dir / built.part_of[mi]
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(part)
    pq.write_table(t.filter(pc.not_equal(t["Master Index"], mi)), part)
    r = run_verify(built)
    assert not r["ok"] and f"{mi}: not in {built.part_of[mi]}" in r["errors"]


def test_world_parts_store_master_index_as_pandas_index(built):
    """The real parts do (P1 inspect: pandas_index_columns = ["Master Index"]); pandas then hides it from the columns.
    The fake world must keep doing the same, or the pandas path of G2.1 is tested on a layout that does not exist."""
    import pandas as pd
    import pyarrow.parquet as pq

    part = sorted(built.parquet_dir.glob("part.*.parquet"))[0]
    assert pq.read_schema(part).pandas_metadata["index_columns"] == [ng.ID_COL]
    df = pd.read_parquet(part, columns=[ng.TS_COL, ng.ID_COL])
    assert ng.ID_COL not in df.columns and df.index.name == ng.ID_COL
    assert ng.ID_COL in pq.read_table(part, columns=[ng.ID_COL]).column_names  # the builder's reader still sees a column


def test_pandas_flights_reads_master_index_from_the_index(built):
    part = sorted(built.parquet_dir.glob("part.*.parquet"))[0]
    m = json.loads(built.manifest_path.read_text())
    mis = [int(k) for k, v in m["flights"].items() if m["parts"][v[3]] == part.name]
    assert mis
    got = vf.pandas_flights(part, m["channels"], mis)
    assert sorted(got) == sorted(mis)
    for mi in mis:
        assert np.array_equal(got[mi][0], built.truth[mi], equal_nan=True)
