"""P9B: grounding/issue_scores.py with stand-in functions that have the call form of audit.p8_model (no torch, no real weights, made-up flights)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grounding import issue_scores as isc

N = 40


def make_oof(k, n=N, seed=0):
    rng = np.random.default_rng(seed + k)
    yb = (rng.random(n) < 0.5).astype(np.int64)
    yc = np.where(yb == 1, rng.integers(1, 20, n), 0).astype(np.int64)
    logit = rng.normal(0, 2, n).astype(np.float32)
    return {
        "R": rng.normal(0, 1, (n, 64)).astype(np.float32), "logit": logit, "prob": (1 / (1 + np.exp(-logit))).astype(np.float32),
        "y_binary": yb, "y_class": yc, "master_index": (np.arange(n) + 1000 * k).astype(np.int64), "fold": np.int64(k),
        "issue_logits": rng.normal(0, 3, (n, 19)).astype(np.float32),
    }


def write_oof(root, folds=isc.FOLDS):
    d = Path(root) / isc.OOF_DIR
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in folds:
        f = make_oof(k)
        out[k] = f
        np.savez(d / f"F_dev{k}.npz", **{a: b for a, b in f.items() if a != "issue_logits"})
    return out


def make_deps(truth, root, noise=0.0, shuffle=False, flip_label=False, calls=None):
    """Stand-ins with the call form of check_fold, fold_datasets, assert_no_holdout and audit.p8_model."""
    def fold_datasets(store, kind, k):
        return None, SimpleNamespace(ids=list(truth[k]["master_index"]), k=k)

    def run_dir_of(root_, spec, k):
        d = Path(root_) / "runs" / f"fake_dev{k}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "best.pt").write_bytes(f"weights{k}".encode())
        return d

    def forward_all(model, va, groups, device, bs, precision, nw, prog):
        if calls is not None:
            calls.append((va.k, precision))
        t = {a: np.array(b) for a, b in truth[va.k].items()}
        t["logit"] = t["logit"] + np.float32(noise)
        t["R"] = t["R"] + np.float32(noise)
        if shuffle:
            t = {a: (b[::-1].copy() if getattr(b, "ndim", 0) >= 1 else b) for a, b in t.items()}
        if flip_label:
            t["y_class"] = t["y_class"].copy()
            t["y_class"][0] = (t["y_class"][0] + 1) % 20
        prog(len(t["logit"]), len(t["logit"]))
        return t

    m = SimpleNamespace(check_run_dir=lambda d: d, run_dir_of=run_dir_of, load_model=lambda rd, dev: ("model", None), forward_all=forward_all,
                        sha256_file=isc.sha256_file)
    return SimpleNamespace(check_fold=lambda store, kind, k: None, fold_datasets=fold_datasets, assert_no_holdout=lambda ids, store: None, m=m)


def saved_rec_files(root):
    return json.loads((Path(root) / isc.RECORD).read_text(encoding="utf-8"))["per_fold"]


def go(root, truth, folds=isc.FOLDS, **kw):
    deps = make_deps(truth, root, **kw)
    out = Path(root) / isc.OUT_DIR
    logs = []
    rec = isc.run(folds, root, out, Path(root) / isc.RECORD, Path(root) / isc.MANIFEST, lambda: (None, {}, "cpu", {"batch_size": 4}, 4, deps), log=logs.append)
    return rec, logs


# ---- the comparison with the file of audit.oof
def test_reproduction_ok_on_the_same_pass():
    f = make_oof(0)
    r = isc.reproduction(f, dict(f))
    assert r["ok"] and r["same_flights_same_order"] and r["same_labels"] and r["issue_logits_shape_ok"] and r["max_abs_dlogit"] == 0.0


def test_reproduction_fails_on_each_difference():
    f = make_oof(0)
    g = dict(f)
    g["master_index"] = f["master_index"][::-1].copy()
    assert not isc.reproduction(f, g)["ok"]
    g = dict(f)
    g["y_class"] = f["y_class"].copy()
    g["y_class"][3] += 1
    r = isc.reproduction(f, g)
    assert not r["ok"] and not r["same_labels"]
    g = dict(f)
    g["logit"] = f["logit"] + np.float32(2e-3)
    r = isc.reproduction(f, g)
    assert not r["ok"] and r["max_abs_dlogit"] > isc.TOL_LOGIT
    g = dict(f)
    g["logit"] = f["logit"] + np.float32(5e-4)               # inside the tolerance
    assert isc.reproduction(f, g)["ok"]
    g = dict(f)
    g["R"] = f["R"] + np.float32(2e-3)
    assert not isc.reproduction(f, g)["ok"]
    g = dict(f)
    g["issue_logits"] = f["issue_logits"][:, :18]
    assert not isc.reproduction(f, g)["ok"]
    g = dict(f)
    g["issue_logits"] = f["issue_logits"].copy()
    g["issue_logits"][0, 0] = np.nan
    assert not isc.reproduction(f, g)["ok"]
    g = {a: b[:-1] if getattr(b, "ndim", 0) >= 1 else b for a, b in f.items()}      # a different number of flights does not raise
    r = isc.reproduction(f, g)
    assert not r["ok"] and r["max_abs_dlogit"] is None


def test_tolerances_are_those_of_dec69():
    assert isc.TOL_LOGIT == 1e-3 and isc.TOL_R == 1e-3 and isc.N_ISSUE == 19 and isc.FOLDS == (0, 1, 2, 3)
    text = (Path(__file__).resolve().parent.parent / "DEC-69.md")
    if text.is_file():
        assert "1e-3" in text.read_text(encoding="utf-8")


def test_head_stats():
    f = make_oof(0)
    h = isc.head_stats(f["issue_logits"], f["y_binary"], f["y_class"])
    assert h["n_before"] == int((f["y_binary"] == 1).sum()) and h["label_range_ok"]
    assert 0.0 <= h["top1_accuracy"] <= 1.0 and 1 / 19 <= h["mean_max_prob"] <= 1.0
    sat = np.zeros((10, 19), dtype=np.float32)
    sat[:, 0] = 50.0
    h = isc.head_stats(sat, np.ones(10, int), np.ones(10, int))
    assert h["share_max_prob_ge_0_999"] == 1.0 and h["top1_accuracy"] == 1.0
    assert isc.head_stats(sat, np.zeros(10, int), np.zeros(10, int)) == {"n_before": 0}
    assert isc.head_stats(sat, np.ones(10, int), np.full(10, 20))["label_range_ok"] is False


# ---- the whole job with stand-ins
def test_run_writes_files_record_and_manifest(tmp_path):
    truth = write_oof(tmp_path)
    calls = []
    rec, logs = go(tmp_path, truth, calls=calls)
    assert rec["ok"] and rec["schema"] == isc.SCHEMA and rec["folds"] == [0, 1, 2, 3]
    assert sorted(calls) == [(k, "fp32") for k in range(4)]            # one fp32 pass per fold, nothing else
    for k in range(4):
        z = dict(np.load(tmp_path / isc.OUT_DIR / f"F_dev{k}.npz"))
        assert set(z) >= set(isc.KEYS) and z["issue_logits"].shape == (N, 19) and int(z["fold"]) == k
        assert np.array_equal(z["issue_logits"], truth[k]["issue_logits"])
    man = (tmp_path / isc.MANIFEST).read_text(encoding="utf-8").strip().splitlines()
    assert len(man) == 4
    assert [l.split(None, 1)[1] for l in man] == [f"runs/P9_issue/F_dev{k}.npz" for k in range(4)]      # relative to the repository root, never absolute
    for line in man:
        h, name = line.split(None, 1)
        assert h == isc.sha256_file(tmp_path / name)
    assert [r["file"] for r in saved_rec_files(tmp_path)] == [f"runs/P9_issue/F_dev{k}.npz" for k in range(4)]
    saved = json.loads((tmp_path / isc.RECORD).read_text(encoding="utf-8"))
    assert saved["ok"] and all(r["best_pt_sha256"] for r in saved["per_fold"])
    assert not list((tmp_path / isc.OUT_DIR).glob("*.tmp*"))


def test_run_does_not_compute_a_fold_again(tmp_path):
    truth = write_oof(tmp_path)
    go(tmp_path, truth)
    calls = []
    rec, logs = go(tmp_path, truth, calls=calls)
    assert calls == [] and rec["ok"]
    assert any("exists" in s for s in logs)
    assert all(r["best_pt_sha256"] for r in rec["per_fold"])            # kept from the first run's record


@pytest.mark.parametrize("kw", [{"shuffle": True}, {"noise": 5e-3}, {"flip_label": True}])
def test_run_writes_nothing_for_a_fold_that_does_not_reproduce(tmp_path, kw):
    truth = write_oof(tmp_path)
    rec, _ = go(tmp_path, truth, folds=(0, 1), **kw)
    assert not rec["ok"]
    assert not list((tmp_path / isc.OUT_DIR).glob("F_dev*.npz"))
    assert not (tmp_path / isc.MANIFEST).exists()
    assert json.loads((tmp_path / isc.RECORD).read_text(encoding="utf-8"))["ok"] is False


def test_run_needs_the_p8_file(tmp_path):
    truth = write_oof(tmp_path, folds=(0,))
    with pytest.raises(FileNotFoundError):
        go(tmp_path, {**truth, 1: make_oof(1)}, folds=(0, 1))


def test_main_exit_code(tmp_path, monkeypatch):
    """main() builds the real context lazily; here run() is replaced so no torch is needed."""
    import sys
    import types

    fake_runlog = types.ModuleType("utils.runlog")
    fake_runlog.REPO_ROOT = tmp_path
    monkeypatch.setitem(sys.modules, "utils", types.ModuleType("utils"))
    monkeypatch.setitem(sys.modules, "utils.runlog", fake_runlog)
    monkeypatch.setattr(isc, "run", lambda *a, **k: {"ok": False})
    assert isc.main(["--root", str(tmp_path)]) == 1
    monkeypatch.setattr(isc, "run", lambda *a, **k: {"ok": True})
    assert isc.main(["--root", str(tmp_path)]) == 0
