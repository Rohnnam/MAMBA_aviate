"""G7.3 and the extraction of R for the seven P7 runs (audit/p7_extract.py), on made-up numbers. The seven runs are trained for 2 epochs on the made-up model file."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import torch
import yaml

import train.train_p7 as tp
from dataclasses import asdict
from audit import erasure, p7_checks, p7_extract
from data import datasets
from models import p7_models
from models.ncmapss_models import build_rul_model, learning_rate, ncmapss_inputs
from p7_synth import make_reps, make_store2, make_wsum, sha256_file
from train.train_ncmapss import y_statistics
from train.train_ngafid import config_from_constants
from data.datasets import collate_ncmapss


@pytest.fixture(autouse=True)
def _analysis_reader_not_loaded(monkeypatch):
    monkeypatch.delitem(sys.modules, "data.ncmapss_analysis", raising=False)


def regime_fit(st, sts, k, seed=0):
    return p7_models.fit_regime_normalizer(st, sts, 6, seed=seed, min_steps=20)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """store, stats, root with data, and a runs folder with the seven runs trained (2 epochs each)."""
    root = tmp_path_factory.mktemp("p7b")
    store, stats = make_store2(root / "data")
    wsum, _, wman = make_wsum(store, root)
    w = erasure.load_wsummaries(store, manifest=wman)
    mp = pytest.MonkeyPatch()
    n_params = build_rul_model("fstar", 0.0, 1.0, backend="ref").n_params
    mp.setattr(tp, "EXPECTED_PARAMS", n_params)
    mp.setattr(p7_models, "EXPECTED_PARAMS", n_params)
    mp.setattr(tp, "fit_regime_normalizer", regime_fit)
    for rid, variant, lam in p7_models.planned_runs():
        argv = ["--variant", variant, "--batch-size", "8", "--max-epochs", "2", "--runs-root", str(root / "runs"), "--device", "cpu", "--backend", "ref"]
        if variant == "grl":
            argv += ["--lam", str(lam)]
        assert tp.main(argv, store=store, stats=stats, wsum=w) == 0
    r, rpath, rman = make_reps(store, wsum, root)
    assert p7_checks.main(["--reps-dir", str(root / "runs" / "P6_reps"), "--reps-manifest", str(rman), "--wsum-manifest", str(wman), "--docs-dir", str(root / "docs" / "results")], store=store) == 0
    yield store, stats, root, n_params
    mp.undo()


@pytest.fixture()
def world(trained, tmp_path, monkeypatch):
    store, stats, root, n_params = trained
    shutil.copytree(root / "runs", tmp_path / "runs")
    shutil.copytree(root / "docs", tmp_path / "docs")
    monkeypatch.setattr(tp, "EXPECTED_PARAMS", n_params)
    monkeypatch.setattr(p7_models, "EXPECTED_PARAMS", n_params)
    # the test runs are 2 epochs with batch 8; the plan run is 30 epochs with batch 16 (checked by test_g73_fails_for_a_run_that_is_not_the_plan_run)
    monkeypatch.setattr(p7_extract, "plan_fit_config", lambda: asdict(config_from_constants(8, 0, learning_rate("fstar"), max_epochs=2)))
    return store, stats, tmp_path, n_params


def argv_of(tmp, extra=()):
    return ["--runs-root", str(tmp / "runs"), "--reps-dir", str(tmp / "runs" / "P7_reps"), "--docs-dir", str(tmp / "docs" / "results"),
            "--baseline-reps-dir", str(tmp / "runs" / "P6_reps"), "--device", "cpu", "--backend", "ref", "--batch-size", "8", *extra]


IDS = [rid for rid, _, _ in p7_models.planned_runs()]


def test_all_seven_runs_are_extracted_and_the_records_are_written(world, capsys):
    store, stats, tmp, _ = world
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 0
    out = capsys.readouterr().out
    assert "G7.3 PASS: 7 of 7" in out and "G6.3 PASS" in out
    reps = tmp / "runs" / "P7_reps"
    assert sorted(p.name for p in reps.glob("*.npz")) == sorted(f"{i}.npz" for i in IDS)
    for rid in IDS:
        z = np.load(reps / f"{rid}.npz", allow_pickle=False)
        assert set(z.files) == {"unit", "cycle", "fc", "split", "y", "R", "rul", "meta"}
        assert z["R"].shape == (store.n_segments, 64) and z["R"].dtype == np.float32 and np.isfinite(z["R"]).all() and np.isfinite(z["rul"]).all()
        for k in ("unit", "cycle", "fc", "split"):
            assert np.array_equal(z[k], store.arrays[k])
        meta = json.loads(str(z["meta"]))
        assert meta["model_id"] == rid and meta["taps"] == ["R"] and meta["best_pt_sha256"] == sha256_file(tmp / "runs" / rid / "best.pt")
        assert meta["head_check_max_abs"] < 1e-4 and meta["saved_diff"]["eval"] is None and meta["saved_diff"]["val"] < 0.5
    man = (tmp / "docs" / "results" / "P7_representations.sha256").read_text().splitlines()
    assert len(man) == 7
    for line in man:
        digest, name = line.split(None, 1)
        assert name.startswith(str(tmp / "runs" / "P7_reps")) and sha256_file(name) == digest
    rec = json.loads((tmp / "docs" / "results" / "P7_runs.json").read_text())
    assert rec["g73"]["pass"] is True and rec["g73"]["n_complete"] == 7 and len(rec["extraction"]) == 7 and rec["gates"]["g71"]["pass"] and rec["gates"]["g72"]["pass"]
    md = (tmp / "docs" / "results" / "P7_runs.md").read_text()
    assert "G7.3" in md and "PASS" in md and "GRL_l0.01_ds02_s0" in md and "REGN_ds02_s0" in md and "dev steps per regime" in md


def test_R_equals_a_direct_forward_pass_and_the_regime_run_got_its_own_inputs(world):
    store, stats, tmp, _ = world
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 0
    y_mean, y_std = y_statistics(store, store.indices("train"))

    def direct(rid, ds_of):
        m = build_rul_model("fstar", y_mean, y_std, backend="ref").float().eval()
        m.load_state_dict(torch.load(tmp / "runs" / rid / "best.pt", map_location="cpu", weights_only=True))
        out = np.full((store.n_segments, 64), np.nan, dtype=np.float32)
        with torch.no_grad():
            for split in ("train", "val", "eval"):
                ds = ds_of(split)
                for s in range(0, len(ds), 8):
                    rows = list(range(s, min(s + 8, len(ds))))
                    inp = ncmapss_inputs(collate_ncmapss([ds[i] for i in rows]), device="cpu")
                    out[ds.index[rows]] = m(inp)["R"].numpy()
        return out

    plain = lambda split: datasets.NcmapssDataset(store, split, stats["mean"], stats["std"], eval_ok=True)  # noqa: E731
    norm = erasure.RegimeNormalizer.load(tmp / "runs" / "REGN_ds02_s0" / "regime_normalizer.npz")
    regime = lambda split: p7_models.RegimeDataset(store, split, stats["mean"], stats["std"], norm, eval_ok=True)  # noqa: E731
    z = np.load(tmp / "runs" / "P7_reps" / "GRL_l1_ds02_s0.npz")
    assert np.array_equal(z["R"], direct("GRL_l1_ds02_s0", plain))
    zr = np.load(tmp / "runs" / "P7_reps" / "REGN_ds02_s0.npz")
    assert np.array_equal(zr["R"], direct("REGN_ds02_s0", regime))
    assert not np.allclose(zr["R"], direct("REGN_ds02_s0", plain))  # the plain inputs would give another R: the regime run was fed the regime-normalized X_s


def test_eval_is_read_only_here_and_the_analysis_module_is_never_loaded(world, monkeypatch):
    store, stats, tmp, _ = world
    seen = []
    orig = datasets.NcmapssDataset.__init__

    def spy(self, store_, split, mean, std, eval_ok=False):
        seen.append((split, eval_ok))
        orig(self, store_, split, mean, std, eval_ok=eval_ok)

    monkeypatch.setattr(datasets.NcmapssDataset, "__init__", spy)
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 0
    assert seen.count(("eval", True)) == 7 and all(ok == (s == "eval") for s, ok in seen) and len(seen) == 21
    assert "data.ncmapss_analysis" not in sys.modules


def test_an_existing_file_is_kept_when_it_matches_the_weights(world, capsys):
    store, stats, tmp, _ = world
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 0
    before = {p.name: p.read_bytes() for p in (tmp / "runs" / "P7_reps").glob("*.npz")}
    capsys.readouterr()
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 0
    assert capsys.readouterr().out.count("kept (no re-extraction)") == 7
    assert before == {p.name: p.read_bytes() for p in (tmp / "runs" / "P7_reps").glob("*.npz")}
    rec = json.loads((tmp / "docs" / "results" / "P7_runs.json").read_text())
    assert len(rec["extraction"]) == 7


def test_a_file_made_from_other_weights_stops(world, capsys):
    store, stats, tmp, _ = world
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 0
    best = tmp / "runs" / "F4_ds02_s0" / "best.pt"
    sd = torch.load(best, map_location="cpu", weights_only=True)
    k = next(iter(sd))
    sd[k] = sd[k] + 1.0
    torch.save(sd, best)
    capsys.readouterr()
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 2
    assert "other weights" in capsys.readouterr().out


@pytest.mark.parametrize("what", ["metrics", "folder", "lambda", "eval_file", "smoke", "regime_file", "stop_reason", "decision", "grl_in_regime", "k"])
def test_g73_fails_for_an_incomplete_or_wrong_run(world, what, capsys):
    store, stats, tmp, _ = world
    rid = "REGN_ds02_s0" if what in ("regime_file", "grl_in_regime", "k") else "GRL_l0.3_ds02_s0"
    run = tmp / "runs" / rid
    cfg_path = run / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    if what == "metrics":
        (run / "metrics.json").unlink()
    elif what == "folder":
        shutil.rmtree(run)
    elif what == "lambda":
        cfg["grl"]["lambda"] = 0.31
        cfg_path.write_text(yaml.safe_dump(cfg))
    elif what == "eval_file":
        (run / "eval_metrics.json").write_text("{}")
    elif what == "smoke":
        cfg["limits"] = {"train": 64, "val": 32}
        cfg_path.write_text(yaml.safe_dump(cfg))
    elif what == "regime_file":
        (run / "regime_normalizer.npz").unlink()
    elif what == "stop_reason":
        m = json.loads((run / "metrics.json").read_text())
        m["stop_reason"] = "crashed"
        (run / "metrics.json").write_text(json.dumps(m))
    elif what == "decision":
        cfg["decision"] = "DEC-47"
        cfg_path.write_text(yaml.safe_dump(cfg))
    elif what == "grl_in_regime":
        cfg["grl"] = {"lambda": 1.0}
        cfg_path.write_text(yaml.safe_dump(cfg))
    elif what == "k":
        cfg["regime"]["k"] = 3
        cfg_path.write_text(yaml.safe_dump(cfg))
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 1
    out = capsys.readouterr().out
    assert "G7.3 FAIL: 6 of 7" in out and f"{rid}: NOT complete" in out
    assert not list((tmp / "runs" / "P7_reps").glob("*.npz")) if (tmp / "runs" / "P7_reps").exists() else True
    rec = json.loads((tmp / "docs" / "results" / "P7_runs.json").read_text())
    bad = [r for r in rec["g73"]["runs"] if not r["complete"]]
    assert [r["id"] for r in bad] == [rid] and bad[0]["problems"]


def test_g73_fails_when_the_parameter_count_is_not_the_expected_one(world, monkeypatch):
    store, stats, tmp, n_params = world
    monkeypatch.setattr(p7_models, "EXPECTED_PARAMS", n_params + 1)
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 1
    rec = json.loads((tmp / "docs" / "results" / "P7_runs.json").read_text())
    assert rec["g73"]["n_complete"] == 0


def test_stops_unless_g71_and_g72_are_on_record_for_the_files_in_use(world, capsys):
    store, stats, tmp, _ = world
    rec_path = tmp / "docs" / "results" / "P7_checks.json"
    good = rec_path.read_text()
    assert p7_extract.main(argv_of(tmp, ["--gates-only"]), store=store, stats=stats) == 0
    d = json.loads(good)
    d["g72"]["pass"] = False
    rec_path.write_text(json.dumps(d))
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 2
    assert "does not say that G7.1 and G7.2 passed" in capsys.readouterr().out
    rec_path.write_text(good)
    base = tmp / "runs" / "P6_reps" / "FstarN_ds02_s0.npz"
    with np.load(base) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["R"] = arrs["R"] + 1.0
    np.savez(base, **arrs)
    assert p7_extract.main(argv_of(tmp, ["--gates-only"]), store=store, stats=stats) == 2
    assert "other representation" in capsys.readouterr().out
    rec_path.unlink()
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 2
    assert "missing" in capsys.readouterr().out
    assert not (tmp / "runs" / "P7_reps").exists()


def test_the_module_does_not_import_the_analysis_reader():
    import subprocess

    code = ("import sys; import audit.p7_extract; bad=[m for m in sys.modules if m.startswith('data.ncmapss_analysis')]; print(bad); sys.exit(1 if bad else 0)")
    env = {**__import__("os").environ, "PYTHONPATH": ":".join(sys.path)}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(Path(__file__).resolve().parents[1]))
    assert r.returncode == 0, r.stdout + r.stderr


def test_g73_fails_for_a_run_that_is_not_the_plan_run(trained, tmp_path, monkeypatch, capsys):
    """Without the test patch, the plan run is batch 16 and 30 epochs; the test runs (batch 8, 2 epochs) are not plan runs."""
    store, stats, root, n_params = trained
    shutil.copytree(root / "runs", tmp_path / "runs")
    shutil.copytree(root / "docs", tmp_path / "docs")
    monkeypatch.setattr(p7_models, "EXPECTED_PARAMS", n_params)
    fit = p7_extract.plan_fit_config()
    assert fit["batch_size"] == 16 and fit["max_epochs"] == 30 and fit["patience"] == 5 and fit["lr"] == 0.001
    assert p7_extract.main(argv_of(tmp_path), store=store, stats=stats) == 1
    out = capsys.readouterr().out
    assert "G7.3 FAIL: 0 of 7" in out and "fit_config max_epochs is 2" in out and "fit_config batch_size is 8" in out


def test_a_run_that_stopped_at_max_steps_is_not_complete(world):
    store, stats, tmp, _ = world
    run = tmp / "runs" / "F4_ds02_s0"
    m = json.loads((run / "metrics.json").read_text())
    m["stop_reason"] = "max_steps"
    (run / "metrics.json").write_text(json.dumps(m))
    assert p7_extract.main(argv_of(tmp), store=store, stats=stats) == 1
