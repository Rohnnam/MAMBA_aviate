"""P6.3, P6.4, G6.3. audit.extract on the synthetic file with the reference mixer (CPU). Real model classes, made-up numbers, no real data."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import torch
import yaml

import audit.extract as ex
from data import datasets
from models.ncmapss_models import ncmapss_inputs
from p6_synth import make_store
from train.train_ncmapss import y_statistics

IDS = ["FstarN_ds02_s0", "FstarN_ds02_s1", "FstarN_ds02_s2", "A0N_ds02_s0", "A0N_ds02_s1", "A0N_ds02_s2", "C1_ds02_s0", "F1_ds02_s0", "F2_ds02_s0"]
SPEC = {s.id: s for s in ex.all_specs()}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    store, stats = make_store(tmp_path_factory.mktemp("data"))
    y_mean, y_std = y_statistics(store, store.indices("train"))
    return store, stats, y_mean, y_std


def model_of(model_id, world, seed=11):
    _, _, y_mean, y_std = world
    torch.manual_seed(seed)
    return ex.build_model(SPEC[model_id], y_mean, y_std, "ref")


def direct_predictions(model, ds, batch_size=4):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(ds), batch_size):
            batch = datasets.collate_ncmapss([ds[i] for i in range(s, min(s + batch_size, len(ds)))])
            out.append(model(ncmapss_inputs(batch))["rul"].numpy())
    return np.concatenate(out)


def make_runs(root, world):
    """Run directories like the ones of P5 and P6A: best.pt, config.yaml and, for the P5 runs, val_predictions.npz and eval_predictions.npz."""
    store, stats, y_mean, y_std = world
    runs = Path(root) / "runs"
    for i, spec in enumerate(ex.all_specs()):
        if spec.run is None:
            continue
        torch.manual_seed(100 + i)
        model = ex.build_model(spec, y_mean, y_std, "ref")
        run = runs / spec.run
        run.mkdir(parents=True)
        torch.save(model.state_dict(), run / "best.pt")
        (run / "config.yaml").write_text(yaml.safe_dump({
            "model_config": {"backbone": {"backend": "ref"}}, "y_mean": y_mean, "y_std": y_std, "n_params": int(model.n_params)}), encoding="utf-8")
        if spec.kind in ("fstar", "a0"):
            for split, name in (("val", "val_predictions.npz"), ("eval", "eval_predictions.npz")):
                ds = datasets.NcmapssDataset(store, split, stats["mean"], stats["std"], eval_ok=True)
                idx = store.indices(split)
                a = store.arrays
                np.savez(run / name, pred=direct_predictions(model, ds), y=a["y"][idx], unit=a["unit"][idx], cycle=a["cycle"][idx], fc=a["fc"][idx], hs=a["hs"][idx])
    return runs


def extract_one(model_id, world, batch_size=4):
    store, stats, _, _ = world
    spec = SPEC[model_id]
    model = model_of(model_id, world)
    taps = ex.tap_modules(model)
    arrays = ex.extract_arrays(model, taps, ex.make_datasets(spec, store, stats), store.n_segments, torch.device("cpu"), ex.health_width(spec), batch_size)
    return model, taps, arrays


# ---------------------------------------------------------------------------------------------------- the list of models
def test_the_nine_models():
    ids = [s.id for s in ex.all_specs()]
    assert ids == IDS and len(set(ids)) == 9
    assert SPEC["C1_ds02_s0"].run is None and SPEC["C1_ds02_s0"].kind == "c1"


# ---------------------------------------------------------------------------------------------------- taps
def test_taps_of_fstar_and_a0(world):
    f = ex.tap_modules(model_of("FstarN_ds02_s0", world))
    assert [n for n, _ in f] == ["ctx", "h1", "h2", "h3", "h4"]
    a = ex.tap_modules(model_of("A0N_ds02_s0", world))
    assert [n for n, _ in a] == ["h1", "h2", "h3", "h4"]
    assert all(type(m).__name__ in ("SSMBlock", "MambaBlock") for _, m in a)


def test_fstar_taps_equal_a_manual_pass(world):
    """ctx, h1..h4 and R of the extraction are the pooled outputs of ctx_norm, of each health block, and of health_norm, computed by hand."""
    store, stats, _, _ = world
    model, taps, arrays = extract_one("FstarN_ds02_s0", world, batch_size=5)
    bb = model.backbone
    ds = datasets.NcmapssDataset(store, "val", stats["mean"], stats["std"])
    idx = ds.index
    batch = datasets.collate_ncmapss([ds[i] for i in range(len(ds))])
    inp = ncmapss_inputs(batch)
    with torch.no_grad():
        c = bb.ctx_in(bb.context_input(inp))
        for blk in bb.ctx_blocks:
            c = blk(c, None)
        c = bb.ctx_norm(c)
        want = {"ctx": bb.pool(c, inp["length_mask"])}
        h = bb.health_in(torch.cat([bb.health_raw_input(inp), bb.ctx_proj(c)], dim=-1))
        for i, blk in enumerate(bb.health_blocks, 1):
            h = blk(h, None)
            want[f"h{i}"] = bb.pool(h, inp["length_mask"])
        want["R"] = bb.pool(bb.health_norm(h), inp["length_mask"])
        want["rul"] = model(inp)["rul"]
    for k, v in want.items():
        got = arrays[k][idx]
        np.testing.assert_allclose(got, v.numpy(), rtol=1e-4, atol=1e-5, err_msg=k)
    assert not np.allclose(arrays["h4"], arrays["R"]), "h4 is before health_norm, R is after it"


def test_a0_taps_are_the_block_outputs(world):
    store, stats, _, _ = world
    model, taps, arrays = extract_one("A0N_ds02_s0", world)
    assert set(arrays) == {"h1", "h2", "h3", "h4", "R", "rul"}
    ds = datasets.NcmapssDataset(store, "train", stats["mean"], stats["std"])
    batch = datasets.collate_ncmapss([ds[i] for i in range(len(ds))])
    inp = ncmapss_inputs(batch)
    last = []
    blocks = [m for _, m in taps]
    handle = blocks[-1].register_forward_hook(lambda m, a, o: last.append(o.detach()))
    with torch.no_grad():
        out = model.eval()(inp)
    handle.remove()
    np.testing.assert_allclose(arrays["h4"][ds.index], model.backbone.pool(last[0], inp["length_mask"]).numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(arrays["R"][ds.index], out["R"].numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(arrays["rul"][ds.index], out["rul"].numpy(), rtol=1e-4, atol=1e-4)


def test_head_check_and_no_hook_is_left(world):
    model, taps, arrays = extract_one("FstarN_ds02_s0", world)
    assert ex.pooled_check(model, arrays) < 1e-4
    assert all(len(m._forward_hooks) == 0 for m in model.modules())


def test_every_cycle_once_and_batch_size_does_not_matter(world):
    store = world[0]
    _, _, a2 = extract_one("FstarN_ds02_s0", world, batch_size=2)
    _, _, a7 = extract_one("FstarN_ds02_s0", world, batch_size=7)
    assert a2["R"].shape == (store.n_segments, 64) and np.isfinite(a2["R"]).all()
    for k in a2:
        np.testing.assert_allclose(a2[k], a7[k], rtol=1e-4, atol=1e-5, err_msg=k)


@pytest.mark.parametrize("model_id", ["F1_ds02_s0", "F2_ds02_s0"])
def test_f1_f2_use_their_health_width(world, model_id):
    model, taps, arrays = extract_one(model_id, world)
    assert [n for n, _ in taps] == ["ctx", "h1", "h2", "h3", "h4"]
    ex.check_model_widths(model, ex.health_width(SPEC[model_id]))
    assert ex.health_width(SPEC[model_id]) == (1 if model_id.startswith("F1") else 14)


def test_c1_is_the_untrained_architecture_with_seed_0(world):
    _, _, y_mean, y_std = world
    a = ex.build_model(SPEC["C1_ds02_s0"], y_mean, y_std, "ref").state_dict()
    torch.manual_seed(5)
    torch.randn(3)  # the global state moves; C1 sets its own seed
    b = ex.build_model(SPEC["C1_ds02_s0"], y_mean, y_std, "ref").state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    f = ex.build_model(SPEC["FstarN_ds02_s0"], y_mean, y_std, "ref")
    assert f.n_params == ex.build_model(SPEC["C1_ds02_s0"], y_mean, y_std, "ref").n_params


# ---------------------------------------------------------------------------------------------------- G6.3
def test_g63_start_passes_and_refuses(world, monkeypatch):
    store = world[0]
    out = ex.check_g63_start(store)
    assert out["theta_or_xv_channels"] == [] and out["channels"] == ex.EXPECTED_CHANNELS
    monkeypatch.setitem(sys.modules, ex.ANALYSIS_MODULE, object())
    with pytest.raises(AssertionError):
        ex.check_g63_start(store)
    monkeypatch.delitem(sys.modules, ex.ANALYSIS_MODULE)
    monkeypatch.setattr(store, "channels", store.channels[:-1] + ["HPT_eff_mod"])
    with pytest.raises(AssertionError):
        ex.check_g63_start(store)


def test_g63_inputs(world):
    store, stats, _, _ = world
    ds = datasets.NcmapssDataset(store, "train", stats["mean"], stats["std"])
    inp = ncmapss_inputs(datasets.collate_ncmapss([ds[0], ds[1]]))
    ex.check_inputs(inp, 14)
    with pytest.raises(AssertionError):
        ex.check_inputs(inp, 1)  # the widths of the batch are not the widths of the model
    with pytest.raises(AssertionError):
        ex.check_inputs({**inp, "theta": torch.zeros(2, 3, 10)}, 14)
    bad = dict(inp)
    bad["m_monitoring"] = torch.ones_like(inp["m_monitoring"])
    with pytest.raises(AssertionError):
        ex.check_inputs(bad, 14)
    with pytest.raises(AssertionError):
        ex.check_model_widths(model_of("F1_ds02_s0", world), 14)


# ---------------------------------------------------------------------------------------------------- the records and the files
def test_saved_prediction_difference(world, tmp_path):
    store, stats, _, _ = world
    runs = make_runs(tmp_path, world)
    spec = SPEC["FstarN_ds02_s1"]
    model, digest = ex.load_model(spec, world[2], world[3], runs, "ref")
    assert len(digest) == 64
    arrays = ex.extract_arrays(model, ex.tap_modules(model), ex.make_datasets(spec, store, stats), store.n_segments, torch.device("cpu"), 14, 4)
    diff = ex.saved_prediction_difference(store, arrays["rul"], runs / spec.run)
    assert diff["val"] < 1e-4 and diff["eval"] < 1e-4
    # a saved file in another order is an error, not a silent comparison
    z = dict(np.load(runs / spec.run / "val_predictions.npz"))
    z["cycle"] = z["cycle"][::-1].copy()
    np.savez(runs / spec.run / "val_predictions.npz", **z)
    with pytest.raises(RuntimeError):
        ex.saved_prediction_difference(store, arrays["rul"], runs / spec.run)


def test_load_model_stops_on_a_wrong_run(world, tmp_path):
    runs = make_runs(tmp_path, world)
    cfg = runs / "A0N_ds02_s0" / "config.yaml"
    d = yaml.safe_load(cfg.read_text())
    d["n_params"] += 1
    cfg.write_text(yaml.safe_dump(d))
    with pytest.raises(AssertionError):
        ex.load_model(SPEC["A0N_ds02_s0"], world[2], world[3], runs, "ref")
    (runs / "F2_ds02_s0" / "best.pt").unlink()
    with pytest.raises(FileNotFoundError):
        ex.load_model(SPEC["F2_ds02_s0"], world[2], world[3], runs, "ref")


def test_main_end_to_end(world, tmp_path, capsys):
    store, stats, _, _ = world
    runs = make_runs(tmp_path, world)
    reps, docs = tmp_path / "reps", tmp_path / "docs"
    argv = ["--runs-root", str(runs), "--reps-dir", str(reps), "--docs-dir", str(docs), "--device", "cpu", "--batch-size", "4"]
    assert ex.main(argv, store=store, stats=stats) == 0
    files = sorted(p.name for p in reps.glob("*.npz"))
    assert files == sorted(f"{s.id}.npz" for s in ex.all_specs())
    assert ex.ANALYSIS_MODULE not in sys.modules
    manifest = ex.read_manifest(docs / "P6_representations.sha256")
    assert set(manifest) == set(files)
    for name, digest in manifest.items():
        assert hashlib.sha256((reps / name).read_bytes()).hexdigest() == digest
    # what a file holds
    r = ex.load_reps("FstarN_ds02_s0", reps, manifest=docs / "P6_representations.sha256")
    assert set(r) == {"unit", "cycle", "fc", "split", "y", "ctx", "h1", "h2", "h3", "h4", "R", "rul", "meta"}
    assert np.array_equal(r["unit"], store.arrays["unit"]) and np.array_equal(r["cycle"], store.arrays["cycle"]) and np.array_equal(r["split"], store.arrays["split"])
    assert r["R"].shape == (store.n_segments, 64) and r["R"].dtype == np.float32
    assert r["meta"]["saved_diff"]["val"] < 1e-4 and r["meta"]["saved_diff"]["eval"] < 1e-4 and r["meta"]["backend"] == "ref"
    assert r["meta"]["g63"]["theta_or_xv_channels"] == [] and len(r["meta"]["best_pt_sha256"]) == 64
    a = ex.load_reps("A0N_ds02_s2", reps)
    assert "ctx" not in a and a["meta"]["taps"] == ["h1", "h2", "h3", "h4", "R"]
    c = ex.load_reps("C1_ds02_s0", reps)
    assert c["meta"]["run"] is None and c["meta"]["best_pt_sha256"] is None and c["meta"]["saved_diff"] is None
    md = (docs / "PB0.md").read_text(encoding="utf-8")
    assert all(s.id in md for s in ex.all_specs())
    # the second run keeps the files and writes the same records
    before = {p.name: p.read_bytes() for p in reps.glob("*.npz")}
    md_before, man_before = md, (docs / "P6_representations.sha256").read_text()
    assert ex.main(argv, store=store, stats=stats) == 0
    assert "file exists, kept" in capsys.readouterr().out
    assert before == {p.name: p.read_bytes() for p in reps.glob("*.npz")}
    assert (docs / "PB0.md").read_text(encoding="utf-8") == md_before and (docs / "P6_representations.sha256").read_text() == man_before
    # a changed file does not pass the manifest
    path = reps / "F1_ds02_s0.npz"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(RuntimeError):
        ex.load_reps("F1_ds02_s0", reps, manifest=docs / "P6_representations.sha256")


def test_main_with_some_models_and_unknown_model(world, tmp_path, capsys):
    store, stats, _, _ = world
    runs = make_runs(tmp_path, world)
    base = ["--runs-root", str(runs), "--reps-dir", str(tmp_path / "reps"), "--docs-dir", str(tmp_path / "docs"), "--device", "cpu"]
    assert ex.main(base + ["--models", "nope"], store=store, stats=stats) == 1
    assert "STOP: unknown model ids" in capsys.readouterr().out
    assert ex.main(base + ["--models", "C1_ds02_s0", "F2_ds02_s0"], store=store, stats=stats) == 0
    assert sorted(p.name for p in (tmp_path / "reps").glob("*.npz")) == ["C1_ds02_s0.npz", "F2_ds02_s0.npz"]
    assert len(ex.read_manifest(tmp_path / "docs" / "P6_representations.sha256")) == 2


def test_eval_cycles_are_read_only_with_eval_ok(world, monkeypatch):
    store, stats, _, _ = world
    seen = []
    orig = datasets.NcmapssDataset.__init__

    def spy(self, store_, split, mean, std, eval_ok=False):
        seen.append((split, eval_ok))
        orig(self, store_, split, mean, std, eval_ok=eval_ok)

    monkeypatch.setattr(datasets.NcmapssDataset, "__init__", spy)
    for mid in ("FstarN_ds02_s0", "F1_ds02_s0"):
        ex.make_datasets(SPEC[mid], store, stats)
    assert ("eval", True) in seen and not any(ok for s, ok in seen if s != "eval")


# Added at lock-P6 (DEC-54 f). G6.3 asserts what the code under test loads. In one shared pytest process an older test can have imported
# data.ncmapss_analysis already. The module is taken out for each test here, and monkeypatch puts it back after the test.
import pytest as _p6l_pytest  # noqa: E402
import sys as _p6l_sys  # noqa: E402


@_p6l_pytest.fixture(autouse=True)
def _analysis_reader_not_loaded(monkeypatch):
    monkeypatch.delitem(_p6l_sys.modules, "data.ncmapss_analysis", raising=False)
