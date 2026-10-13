"""P2.3 to P2.5 and gate G2.3. Tests of data/stats.py and scripts/make_stats_ngafid.py on a fake NGAFID world.

G2.3  Each fold statistics file lists only TRAIN groups of that fold.
      The file lists the flight ids that it used. They must equal the TRAIN part of the fold: not one VAL flight,
      not one HOLDOUT flight, and no TRAIN flight missing.
Also tested: the numbers equal a direct numpy computation on the pooled values, the merge of moments is exact for
uneven chunks and for channels with no value, the HOLDOUT cache files are never opened, the all-DEV file is
checked by a second method, a stop resumes, and a changed file is not replaced without --force.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from data import ngafid as ng
from data import stats as st
from scripts import build_ngafid_cache as bc
from scripts import make_stats_ngafid as ms

try:
    from tests.p2_world import make_world
except ImportError:  # pragma: no cover
    from p2_world import make_world


# ------------------------------------------------------------------------------------------ data/stats.py
def pooled(arrs):
    x = np.concatenate([a.astype(np.float64) for a in arrs], axis=0)
    ok = np.isfinite(x)
    n = ok.sum(axis=0)
    mean = np.array([x[ok[:, c], c].mean() if n[c] else 0.0 for c in range(x.shape[1])])
    std = np.array([x[ok[:, c], c].std() if n[c] else 1.0 for c in range(x.shape[1])])
    return n, mean, std


def test_flight_moments_skip_nan_and_inf():
    x = np.array([[1.0, np.nan], [2.0, np.inf], [6.0, -np.inf], [np.nan, np.nan]])
    n, mean, m2 = st.flight_moments(x)
    assert n.tolist() == [3, 0]
    assert mean[0] == 3.0 and mean[1] == 0.0
    assert m2[0] == pytest.approx(4 + 1 + 9) and m2[1] == 0.0
    with pytest.raises(ValueError):
        st.flight_moments(np.zeros(5))


def test_merge_equals_pooled_numpy_for_uneven_chunks_and_empty_channels():
    rng = np.random.default_rng(0)
    for trial in range(30):
        sizes = rng.integers(1, 200, size=int(rng.integers(1, 12)))
        arrs = []
        for s in sizes:
            a = 1000.0 * rng.random(4) + rng.standard_normal((s, 4)) * (1 + 50 * rng.random(4))
            a[rng.random(a.shape) < 0.2] = np.nan
            a[:, 3] = np.nan if trial % 3 == 0 else a[:, 3]  # a channel with no value at all
            arrs.append(a.astype(np.float32))
        n, mean, m2 = st.combine(st.flight_moments(a) for a in arrs)
        m, s = st.finalize(n, mean, m2)
        n0, m0, s0 = pooled(arrs)
        assert n.tolist() == n0.tolist()
        assert np.allclose(m, m0, rtol=1e-11, atol=1e-9)
        assert np.allclose(s, s0, rtol=1e-10, atol=1e-9)


def test_merge_is_stable_for_large_offsets():
    rng = np.random.default_rng(1)
    a = (1e6 + rng.standard_normal((5000, 1))).astype(np.float64)  # std 1 on top of a mean of 1e6
    parts = [a[i : i + 700] for i in range(0, 5000, 700)]
    n, mean, m2 = st.combine(st.flight_moments(p) for p in parts)
    _, s = st.finalize(n, mean, m2)
    assert s[0] == pytest.approx(a.std(), rel=1e-9)


def test_finalize_empty_channel_and_combine_of_nothing():
    n, mean, m2 = st.empty_moments(3)
    m, s = st.finalize(n, mean, m2)
    assert m.tolist() == [0.0] * 3 and s.tolist() == [1.0] * 3
    with pytest.raises(ValueError):
        st.combine([])


def test_stats_record_roundtrip_and_validation(tmp_path):
    rec = st.stats_record(
        kind="dev_fold", fold=1, channels=["a", "b"], n=np.array([5, 6]), mean=np.array([1.0, 2.0]), std=np.array([0.5, 0.25]),
        flight_ids=[9, 3, 5], groups=[1, 2], source={"x": 1},
    )
    assert rec["train_flight_ids"] == [3, 5, 9] and rec["n_flights"] == 3 and rec["schema"] == st.STATS_SCHEMA
    p = tmp_path / "s.json"
    st.write_json_atomic(p, rec)
    assert not list(tmp_path.glob("*.tmp"))
    back = st.read_stats(p)
    assert np.array_equal(back["mean"], [1.0, 2.0]) and np.array_equal(back["std"], [0.5, 0.25])
    bad = dict(rec, schema="other/9")
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="schema"):
        st.read_stats(p)
    bad = dict(rec, std=[1.0])
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="lengths"):
        st.read_stats(p)


# ------------------------------------------------------------------------------------------ the script
@pytest.fixture()
def built(tmp_path):
    w = make_world(tmp_path / "w", n_parts=5, flights_per_part=8, n_extra=2, seed=11, length=(30, 70))
    bc.build(
        parquet_dir=w.parquet_dir, cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path,
        splits_path=w.splits_path, channels_path=w.channels_path, root=w.root, min_free_start_gb=0, stop_free_gb=0,
        require_outside_repo=False, log=lambda m: None,
    )
    return w


def run_stats(w, **kw):
    args = dict(
        cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path, splits_path=w.splits_path,
        channels_path=w.channels_path, out_dir=w.root / "data/stats", log=lambda m: None,
    )
    args.update(kw)
    return ms.run(**args)


def test_g23_each_fold_file_lists_only_train_flights_and_groups(built):
    w = built
    recs, status, store, _ = run_stats(w)
    assert set(recs) == {f"ngafid_fold{k}.json" for k in range(4)} | {f"ngafid_randfold{k}.json" for k in range(4)} | {"ngafid_alldev.json"}
    pre = {mi: store.meta(mi).fold for mi in w.dev}
    for k in range(4):
        r = st.read_stats(w.root / f"data/stats/ngafid_fold{k}.json")
        ids = set(r["train_flight_ids"])
        val = set(w.splits["dev_folds"][str(k)])
        train = set(w.dev) - val
        assert ids == train, k  # exactly the TRAIN part
        assert not ids & val and not ids & set(w.holdout)
        assert r["train_groups"] == sorted({pre[i] for i in train})
        assert (k + 1) not in r["train_groups"] and 0 not in r["train_groups"]  # the VAL fold and HOLDOUT are not groups of TRAIN
        assert r["kind"] == "dev_fold" and r["fold"] == k and r["n_flights"] == len(train)
    for k in range(4):
        r = st.read_stats(w.root / f"data/stats/ngafid_randfold{k}.json")
        assert set(r["train_flight_ids"]) == set(w.dev) - set(w.splits["random_folds"][str(k)])
        assert r["train_groups"] is None and r["kind"] == "random_fold"
    a = st.read_stats(w.root / "data/stats/ngafid_alldev.json")
    assert set(a["train_flight_ids"]) == set(w.dev) and a["kind"] == "alldev" and a["fold"] is None
    assert a["train_groups"] == [1, 2, 3, 4]
    assert all(s == "written" for s in status.values())


def test_numbers_equal_a_direct_numpy_computation_on_the_truth_arrays(built):
    w = built
    run_stats(w)
    names = [f"ngafid_fold{k}.json" for k in range(4)] + [f"ngafid_randfold{k}.json" for k in range(4)] + ["ngafid_alldev.json"]
    for name in names:
        r = st.read_stats(w.root / "data/stats" / name)
        n0, m0, s0 = pooled([w.truth[i] for i in r["train_flight_ids"]])
        assert r["n_valid"] == n0.tolist(), name
        assert np.allclose(r["mean"], m0, rtol=1e-10, atol=1e-9), name
        assert np.allclose(r["std"], s0, rtol=1e-9, atol=1e-9), name
        assert r["channels"] == w.channels


def test_folds_have_different_numbers(built):
    run_stats(built)
    a = st.read_stats(built.root / "data/stats/ngafid_fold0.json")
    b = st.read_stats(built.root / "data/stats/ngafid_fold1.json")
    assert not np.array_equal(a["mean"], b["mean"])  # a fold file is not a copy of another


def test_r14_holdout_cache_files_are_never_opened(built, monkeypatch):
    w = built
    opened = []
    real = ng.read_cache_file
    monkeypatch.setattr(ng, "read_cache_file", lambda p: (opened.append(str(p)), real(p))[1])
    for mi in w.holdout:
        (w.cache_dir / f"{mi}.npz").unlink()  # if the script opened one it would fail
    ms.run(
        cache_dir=w.cache_dir, manifest_path=w.manifest_path, header_path=w.header_path, splits_path=w.splits_path,
        channels_path=w.channels_path, out_dir=w.root / "data/stats", log=lambda m: None,
    )
    ids = {int(p.rsplit("/", 1)[-1][:-4]) for p in opened}
    assert ids and ids <= set(w.dev) and not ids & set(w.holdout)


def test_rerun_is_unchanged_and_a_different_existing_file_is_kept(built):
    w = built
    run_stats(w)
    _, status, _, _ = run_stats(w)
    assert set(status.values()) == {"unchanged"}
    p = w.root / "data/stats/ngafid_fold2.json"
    d = json.loads(p.read_text())
    d["mean"][0] += 1.0
    p.write_text(json.dumps(d, indent=1) + "\n")
    before = p.read_bytes()
    with pytest.raises(ms.Stop, match="--force"):
        run_stats(w)
    assert p.read_bytes() == before
    _, status, _, _ = run_stats(w, force=True)
    assert status["ngafid_fold2.json"] == "written"
    assert st.read_stats(p)["mean"][0] != pytest.approx(d["mean"][0])


def test_stop_in_the_middle_resumes_and_gives_the_same_files(built, monkeypatch):
    w = built
    run_stats(w, checkpoint_every=4)
    ref = {p.name: p.read_bytes() for p in (w.root / "data/stats").glob("*.json")}
    for p in (w.root / "data/stats").glob("*.json"):
        p.unlink()
    (w.cache_dir / ms.PARTIAL).unlink()

    real = ng.read_cache_file
    n = {"calls": 0}

    def flaky(p):
        n["calls"] += 1
        if n["calls"] == 11:
            raise KeyboardInterrupt
        return real(p)

    monkeypatch.setattr(ng, "read_cache_file", flaky)
    with pytest.raises(KeyboardInterrupt):
        run_stats(w, checkpoint_every=4, verify=False)
    monkeypatch.setattr(ng, "read_cache_file", real)
    assert (w.cache_dir / ms.PARTIAL).exists()

    calls = []
    monkeypatch.setattr(ng, "read_cache_file", lambda p: (calls.append(p), real(p))[1])
    run_stats(w, checkpoint_every=4, verify=False)
    assert len(calls) <= len(w.dev) - 8  # the 8 flights saved by two checkpoints are not read again
    new = {p.name: p.read_bytes() for p in (w.root / "data/stats").glob("*.json")}
    assert new == ref


def test_a_partial_file_of_another_cache_is_ignored(built):
    w = built
    run_stats(w)
    ref = (w.root / "data/stats/ngafid_alldev.json").read_bytes()
    ids = np.array(sorted(w.dev), dtype=np.int64)
    n = np.ones((len(ids), 23), dtype=np.int64) * 999
    st_path = w.cache_dir / ms.PARTIAL
    np.savez(st_path, ids=ids, n=n, mean=np.zeros((len(ids), 23)), m2=np.zeros((len(ids), 23)), sig=np.array("someone else"))
    (w.root / "data/stats/ngafid_alldev.json").unlink()
    run_stats(w)
    assert (w.root / "data/stats/ngafid_alldev.json").read_bytes() == ref


def test_stops_when_the_cache_does_not_match_the_inputs(built):
    w = built
    with pytest.raises(ms.Stop, match="manifest"):
        run_stats(w, manifest_path=w.root / "nope.json")
    m = json.loads(w.manifest_path.read_text())
    m["channels_yaml_sha256"] = "0" * 64
    w.manifest_path.write_text(json.dumps(m))
    with pytest.raises(ms.Stop, match="channels"):
        run_stats(w)
    m["channels_yaml_sha256"] = ng.sha256_file(w.channels_path)
    m["flights"].pop(str(w.dev[0]))
    w.manifest_path.write_text(json.dumps(m))
    with pytest.raises(ms.Stop, match="not in the manifest"):
        run_stats(w)


def test_stops_when_a_file_does_not_match_the_manifest(built):
    w = built
    mi = w.dev[0]
    x, ts = ng.read_cache_file(w.cache_dir / f"{mi}.npz")
    ng.write_bytes_atomic(w.cache_dir / f"{mi}.npz", ng.npz_bytes(x[:-1], ts[:-1]))
    with pytest.raises(ms.Stop, match="does not match the manifest"):
        run_stats(w)


def test_second_method_disagreement_stops_without_writing(built, monkeypatch):
    w = built
    real = ms.two_pass_alldev

    def wrong(ids, cache_dir, n_channels):
        n, mean, std = real(ids, cache_dir, n_channels)
        return n, mean + 1.0, std

    monkeypatch.setattr(ms, "two_pass_alldev", wrong)
    with pytest.raises(ms.Stop, match="disagree"):
        run_stats(w)
    assert not (w.root / "data/stats").exists() or not list((w.root / "data/stats").glob("*.json"))


def test_two_pass_agrees_with_the_merge_on_the_fake_world(built):
    w = built
    recs, _, _, _ = run_stats(w)
    n, mean, std = ms.two_pass_alldev(w.dev, w.cache_dir, 23)
    r = recs["ngafid_alldev.json"]
    assert n.tolist() == r["n_valid"]
    assert np.allclose(mean, r["mean"], rtol=1e-12) and np.allclose(std, r["std"], rtol=1e-11)


def test_resume_from_a_full_work_file_needs_memory_in_proportion_to_the_flights(tmp_path):
    """The first real resume (9156 flights, 23 channels) needed about 44 GB: each loaded row kept a view of three whole arrays,
    so the memory grew with the square of the number of flights. 600 flights would have kept about 200 MB here."""
    import tracemalloc

    n_fl, n_ch = 600, 23
    rng = np.random.default_rng(0)
    ids = list(range(n_fl))
    arrs = (rng.integers(1, 99, (n_fl, n_ch)).astype(np.int64), rng.random((n_fl, n_ch)), rng.random((n_fl, n_ch)))
    path = tmp_path / ms.PARTIAL
    ms._save_partial(path, ids, arrs, "sig")
    tracemalloc.start()
    try:
        out = ms._load_partial(path, "sig", set(ids))
        current, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(out) == n_fl
    assert current < 3_000_000  # three arrays of 600 x 23 x 8 bytes are 0.33 MB; the old code kept about 200 MB
    for k in (0, 17, n_fl - 1):  # the values are right, and each row owns its memory
        for got, want in zip(out[k], (arrs[0][k], arrs[1][k], arrs[2][k])):
            assert np.array_equal(got, want) and got.base is None


def test_resume_from_a_complete_work_file_gives_the_same_statistics(built, tmp_path):
    """Run once, then again: the second run resumes every flight from the work file. The files do not change."""
    first = run_stats(built)
    second = run_stats(built)
    assert set(second[1].values()) == {"unchanged"}
    for name in first[0]:
        assert first[0][name] == second[0][name]


def test_dataset_stats_csv_is_read_for_information(tmp_path):
    p = tmp_path / "stats.csv"
    p.write_text("i,c0,c1\n0,1.5,2.5\n1,0.1,0.2\n")
    a = ms.read_dataset_stats_csv(p)
    assert a.shape == (2, 2) and a[0, 0] == 1.5
    assert ms.read_dataset_stats_csv(tmp_path / "none.csv") is None


def test_dataset_stats_csv_with_text_cells_never_raises(tmp_path):
    """The real file stopped the first run: "could not convert string to float: 'c_9'". It is only shown, never used."""
    p = tmp_path / "stats.csv"
    p.write_text("i,c0,c1,c2\n0,1.5,c_9,3.5\n1,0.1,c_10,0.3\n")
    a = ms.read_dataset_stats_csv(p)
    assert a.shape == (2, 2) and a[0, 0] == 1.5 and a[1, 1] == 0.3  # the text column is left out
    p.write_text("i,c0,c1\n0,1.5,c_9\n1,x,0.2\n")  # text cells in columns that have numbers
    a = ms.read_dataset_stats_csv(p)
    assert a.shape == (2, 2) and np.isnan(a[1, 0]) and np.isnan(a[0, 1]) and a[0, 0] == 1.5 and a[1, 1] == 0.2
    p.write_text("name,kind\nc_9,c_10\n")  # no number anywhere
    assert ms.read_dataset_stats_csv(p) is None
    p.write_text("")  # empty file
    assert ms.read_dataset_stats_csv(p) is None
    p.write_bytes(b"\xff\xfe\x00\x01\x80 not a csv \x00")
    assert ms.read_dataset_stats_csv(p) is None or ms.read_dataset_stats_csv(p).ndim == 2  # never raises


def test_run_completes_when_the_shipped_stats_csv_has_text_cells(built, tmp_path):
    p = tmp_path / "stats.csv"
    p.write_text("i,c0,c1\n0,1.5,c_9\n1,0.1,0.2\n")
    recs, status, store, rows = run_stats(built, stats_csv=p)
    assert set(status.values()) == {"written"} and len(status) == 9
    assert rows.shape == (2, 2) and np.isnan(rows[0, 1])
    assert all((built.root / "data/stats" / n).is_file() for n in recs)
    lines = ms.report(recs, status, store, rows)  # the report prints it without failing
    assert any("stats.csv" in ln for ln in lines)


def test_peek_shows_the_first_lines_as_they_are(tmp_path):
    p = tmp_path / "stats.csv"
    p.write_text(",a,b\n0,1,c_9\n1,2,3\n2,4,5\n3,6,7\n")
    txt = ms.peek_dataset_stats_csv(p)
    assert txt.splitlines() == ["   ,a,b", "   0,1,c_9", "   1,2,3"]  # 3 lines, nothing more
    p.write_text("x" * 500 + "\n")
    assert ms.peek_dataset_stats_csv(p, width=40).strip() == "x" * 40 + " ..."
    assert ms.peek_dataset_stats_csv(tmp_path / "none.csv") is None


def test_report_lines_are_made(built):
    recs, status, store, _ = run_stats(built)
    lines = ms.report(recs, status, store, None)
    assert any("ngafid_alldev.json" in ln for ln in lines) and any("volt1" in ln for ln in lines)


def test_a_holdout_flight_in_a_train_part_stops(built, monkeypatch):
    w = built
    store = ng.NgafidStore(w.cache_dir, w.header_path, w.splits_path, w.channels_path)
    moments = {i: st.flight_moments(w.truth[i]) for i in w.dev}
    real = ng.fold_split
    monkeypatch.setattr(ng, "fold_split", lambda sp, kind, k: (real(sp, kind, k)[0] + [w.holdout[0]], real(sp, kind, k)[1]))
    with pytest.raises(AssertionError, match="HOLDOUT"):
        ms.make_records(store, moments, {})


def test_manifest_must_match_the_current_header_and_splits(built):
    w = built
    # change the header and keep the splits file consistent with it: the manifest still knows the old header
    w.header_path.write_text(w.header_path.read_text().replace("issue 1", "issue 7", 1))
    sp = json.loads(w.splits_path.read_text())
    sp["source"]["header_sha256"] = ng.sha256_file(w.header_path)
    w.splits_path.write_text(json.dumps(sp))
    with pytest.raises(ms.Stop, match="changed after the cache was built"):
        run_stats(w)


def test_manifest_must_match_the_current_splits(built):
    w = built
    sp = json.loads(w.splits_path.read_text())
    sp["note"] = "edited"
    w.splits_path.write_text(json.dumps(sp))
    with pytest.raises(ms.Stop, match="changed after the cache was built"):
        run_stats(w)


def test_a_finished_pass_is_saved_so_a_rerun_reads_no_flight(built, monkeypatch):
    w = built
    run_stats(w, checkpoint_every=4)  # 4 does not divide the number of DEV flights: the last flights need the final save
    assert len(w.dev) % 4 != 0
    calls = []
    real = ng.read_cache_file
    monkeypatch.setattr(ng, "read_cache_file", lambda p: (calls.append(p), real(p))[1])
    run_stats(w, checkpoint_every=4, verify=False)
    assert calls == []
