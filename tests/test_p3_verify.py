"""scripts/verify_p3.py: it passes on consistent runs and it fails, with the right check, on each kind of defect."""
import importlib.util
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from sklearn.metrics import roc_auc_score

from data import ngafid as ng
from tests.p3_synth import make_store
from train import run_table_p3a as rt
from train.train_ngafid import config_from_constants

ROOT = Path(__file__).resolve().parents[1]
BS = {"A0": 16, "InceptionTime": 8}


@pytest.fixture(scope="module")
def v():
    spec = importlib.util.spec_from_file_location("verify_p3", ROOT / "scripts" / "verify_p3.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_bs(repo):
    for model, rel in (("A0", "docs/results/P3_7_batch_size.json"), ("InceptionTime", "docs/results/P3_9_inception_batch_size.json")):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"chosen": BS[model]}))


def build_run(root, rid, store, n_epochs=8, best=3, stop="early_stop", mutate=None):
    model, kind, fold = rt.run_id and (rid.split("_")[0], "dev" if "_dev" in rid else "random", int(rid.split("_")[1][-1]))
    _, val = ng.fold_split(store.splits, kind, fold)
    rng = np.random.default_rng(fold)
    y = np.array([i % 2 for i in range(len(val))])
    prob = (0.5 * y + 0.6 * rng.random(len(val))).astype(np.float32)
    au = float(roc_auc_score(y, prob.astype(np.float64)))
    d = Path(root) / rid
    d.mkdir(parents=True)
    cfg = {"task": "P3.3", "model": model, "kind": kind, "fold": fold, "fit_config": asdict(config_from_constants(BS[model], seed=0)),
           "n_train": 18, "n_val": len(val), "limits": {"train": None, "val": None}, "g3_4": {"kind": kind}}
    rows = [{"epoch": i + 1, "train_loss": 1.0, "val_auroc": au - 0.1, "seconds": 100.0} for i in range(n_epochs)]
    rows[best - 1]["val_auroc"] = au
    met = {"val": {"auroc": au, "n": len(val), "n_positive": int(y.sum())}, "epochs_run": n_epochs, "best_epoch": best, "stop_reason": stop,
           "history": rows, "train_gpu_hours": n_epochs * 100.0 / 3600.0}
    ids = np.array(val)
    if mutate:
        cfg, met, ids, prob = mutate(cfg, met, ids, prob)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "commit.txt").write_text("commit: abc1234def\ndirty: true\n")
    (d / "env.txt").write_text("x")
    (d / "metrics.json").write_text(json.dumps(met))
    torch.save({}, d / "last.pt")
    torch.save({}, d / "best.pt")
    np.savez(d / "val_predictions.npz", y_binary=y, prob=prob, master_index=ids, y_class=y, issue_logits=np.zeros((len(y), 3)))
    (Path(root) / "_logs").mkdir(exist_ok=True)
    (Path(root) / "_logs" / f"{rid}.log").write_text(f"{rid}: epoch=1\n")


def world(tmp_path, mutations=None):
    store = make_store()
    repo = tmp_path / "repo"
    root = repo / "runs"
    write_bs(repo)
    for rid in [rt.run_id(*t) for t in rt.table_runs()]:
        kw = (mutations or {}).get(rid, {})
        build_run(root, rid, store, **kw)
    return store, repo, root


def statuses(results, glob):
    out = {}
    for rid, rows in results.items():
        for c, s, t in rows:
            if s == "FAIL":
                out.setdefault((rid, c), t)
    for c, s, t in glob:
        if s == "FAIL":
            out.setdefault(("all", c), t)
    return out


def test_consistent_runs_pass(v, tmp_path):
    store, repo, root = world(tmp_path)
    results, glob = v.verify(root, repo, store)
    assert statuses(results, glob) == {}
    assert len(results) == 16 and any(c == "V5" and s == "PASS" for c, s, _ in glob)
    text, nfail = v.report(results, glob)
    assert nfail == 0 and "ALL CHECKS PASS" in text


def test_a_missing_file_fails_v1(v, tmp_path):
    store, repo, root = world(tmp_path)
    (root / "A0_dev1_s0" / "best.pt").unlink()
    f = statuses(*v.verify(root, repo, store))
    assert ("A0_dev1_s0", "V1") in f and "best.pt" in f[("A0_dev1_s0", "V1")]


def test_config_defects_fail_v2(v, tmp_path):
    def wrong_bs(cfg, met, ids, prob):
        cfg["fit_config"]["batch_size"] = 16
        return cfg, met, ids, prob

    def limit(cfg, met, ids, prob):
        cfg["limits"]["train"] = 100
        return cfg, met, ids, prob

    def lr(cfg, met, ids, prob):
        cfg["fit_config"]["lr"] = 3e-4
        return cfg, met, ids, prob

    def maxsteps(cfg, met, ids, prob):
        cfg["fit_config"]["max_steps"] = 50
        return cfg, met, ids, prob

    def wrong_name(cfg, met, ids, prob):
        cfg["fold"] = 2
        return cfg, met, ids, prob

    muts = {"InceptionTime_dev0_s0": {"mutate": wrong_bs}, "A0_dev1_s0": {"mutate": limit}, "A0_dev2_s0": {"mutate": lr},
            "A0_dev3_s0": {"mutate": maxsteps}, "A0_random0_s0": {"mutate": wrong_name}}
    store, repo, root = world(tmp_path, muts)
    f = statuses(*v.verify(root, repo, store))
    for rid in muts:
        assert (rid, "V2") in f, rid
    assert "batch_size" in f[("InceptionTime_dev0_s0", "V2")] and "limit" in f[("A0_dev1_s0", "V2")]
    assert "max_steps" in f[("A0_dev3_s0", "V2")] and "fold" in f[("A0_random0_s0", "V2")]


def test_metric_defects_fail_v3(v, tmp_path):
    def bad_best(cfg, met, ids, prob):
        met["best_epoch"] = 4
        return cfg, met, ids, prob

    def bad_hours(cfg, met, ids, prob):
        met["train_gpu_hours"] = 9.0
        return cfg, met, ids, prob

    def short_hist(cfg, met, ids, prob):
        met["history"] = met["history"][:-1]
        return cfg, met, ids, prob

    muts = {"A0_dev0_s0": {"mutate": bad_best}, "A0_dev1_s0": {"mutate": bad_hours}, "A0_dev2_s0": {"mutate": short_hist},
            "A0_dev3_s0": {"n_epochs": 8, "best": 4},   # early_stop with 4 epochs after the best: rule says 5
            "A0_random0_s0": {"n_epochs": 25, "best": 20, "stop": "max_epochs"},  # max_epochs but not 30 epochs
            "A0_random1_s0": {"n_epochs": 30, "best": 20, "stop": "max_epochs"}}   # max_epochs, 10 after the best: that run would have stopped early
    store, repo, root = world(tmp_path, muts)
    f = statuses(*v.verify(root, repo, store))
    for rid in muts:
        if rid != "A0_random1_s0":
            assert (rid, "V3") in f, rid
    assert ("A0_random1_s0", "V3") in f  # 10 epochs after the best with patience 5 is a defect
    # cap and patience meet at epoch 30 (best 25): the trainer labels it max_epochs, so this is valid
    ok = {"A0_random2_s0": {"n_epochs": 30, "best": 27, "stop": "max_epochs"}, "A0_random3_s0": {"n_epochs": 30, "best": 25, "stop": "max_epochs"}}
    store, repo, root = world(tmp_path / "ok", ok)
    assert statuses(*v.verify(root, repo, store)) == {}


def test_prediction_defects_fail_v4(v, tmp_path):
    def other_auroc(cfg, met, ids, prob):
        return cfg, met, ids, prob[::-1].copy()

    def other_n(cfg, met, ids, prob):
        met["val"]["n_positive"] += 1
        return cfg, met, ids, prob

    muts = {"A0_dev0_s0": {"mutate": other_auroc}, "A0_dev1_s0": {"mutate": other_n}}
    store, repo, root = world(tmp_path, muts)
    f = statuses(*v.verify(root, repo, store))
    assert ("A0_dev0_s0", "V4") in f and ("A0_dev1_s0", "V4") in f


def test_val_set_defects_fail_v5(v, tmp_path):
    store = make_store()

    def swap_one(cfg, met, ids, prob):
        ids = ids.copy()
        ids[0] = 9999
        return cfg, met, ids, prob

    store, repo, root = world(tmp_path, {"InceptionTime_dev2_s0": {"mutate": swap_one}})
    f = statuses(*v.verify(root, repo, store))
    assert ("all", "V5") in f

    def holdout(cfg, met, ids, prob):
        ids = ids.copy()
        ids[0] = min(make_store().holdout)
        return cfg, met, ids, prob

    store, repo, root = world(tmp_path / "h", {"A0_random1_s0": {"mutate": holdout}})
    out = v.check_val_sets(root, store)
    assert any(s == "FAIL" and "HOLDOUT" in t for s, t in out)


def test_log_problems_and_resume(v, tmp_path):
    store, repo, root = world(tmp_path)
    (root / "_logs" / "A0_dev0_s0.log").write_text("A0_dev0_s0: epoch=1\nA0_dev0_s0: resumed after epoch 12 (step 5160).\nA0_dev0_s0: resumed after epoch 20 (step 8600).\n")
    (root / "_logs" / "A0_dev1_s0.log").write_text("x\nTraceback (most recent call last):\n  File\nRuntimeError: boom\n")
    results, glob = v.verify(root, repo, store)
    r0 = [t for c, s, t in results["A0_dev0_s0"] if c == "V6"][0]
    assert "resumed after epoch 12, 20" in r0
    f = statuses(results, glob)
    assert ("A0_dev1_s0", "V6") in f and ("A0_dev0_s0", "V6") not in f
    text, _ = v.report(results, glob)
    assert "Runs that were stopped and resumed: 1 (A0_dev0_s0)" in text


def test_code_same(v, tmp_path):
    def git(*a):
        return subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "train_ngafid.py").write_text("a = 1\n")
    (tmp_path / "other.txt").write_text("x")
    git("add", "-A")
    git("commit", "-q", "-m", "c1")
    c1 = git("rev-parse", "HEAD")
    assert v.code_same(c1, tmp_path) is True
    (tmp_path / "other.txt").write_text("y")  # not training code
    assert v.code_same(c1, tmp_path) is True
    (tmp_path / "train" / "train_ngafid.py").write_text("a = 2\n")
    assert v.code_same(c1, tmp_path) is False
    assert v.code_same("0" * 40, tmp_path) is None


def test_b1_check(v, tmp_path):
    store, repo, root = world(tmp_path)
    (repo / "scripts").mkdir()
    (repo / "scripts" / "make_b1.py").write_text((ROOT / "scripts" / "make_b1.py").read_text())
    import sys
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location("mb_x", repo / "scripts" / "make_b1.py")
    mb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mb)
    runs, _ = mb.load_runs(root)
    (repo / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (repo / "docs" / "results" / "B1.md").write_text(mb.render(runs, BS))
    assert v.check_b1(root, repo)[0][1] == "PASS"
    (repo / "docs" / "results" / "B1.md").write_text("edited by hand")
    assert v.check_b1(root, repo)[0][1] == "FAIL"
