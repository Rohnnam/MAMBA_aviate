"""P10.1, the end. scripts/p10_weights.py (DEC-75): the weights of the two final models in weights/ and the manifest.
Made-up run folders in a temporary folder, except test_the_runner_output_is_accepted, which uses the real runner (train/train_p10.py) with the tiny model of test_p10a_train.py."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import p10_weights as pw  # noqa: E402

NOLOG = lambda *a, **k: None  # noqa: E731


def sd_of(i=0):
    return {"enc.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4) + i, "enc.bias": torch.arange(3, dtype=torch.float32)}


def final_record(root, key, i, epochs, flights):
    d = root / "runs" / pw.RUN_ID.format(key=key)
    pt = d / "final.pt"
    return {
        "schema": pw.FINAL_SCHEMA, "key": key, "run_id": pw.RUN_ID.format(key=key), "model": "ModelX", "n_params": 15, "smoke": False, "epochs": epochs, "epochs_run": epochs,
        "steps": 100 + i, "seed": 0, "lr": 0.001, "batch_size": 16, "n_flights": flights, "early_stop": False, "val": None, "stats_file": pw.STATS_FILE,
        "stats_sha256": pw.sha256_file(root / pw.STATS_FILE), "epochs_file": pw.EPOCHS_FILE, "weights_file": "final.pt", "weights_sha256": pw.sha256_file(pt),
        "weights_bytes": pt.stat().st_size, "train_loss_first_epoch": 3.0 + i, "train_loss_last_epoch": 1.0 + i, "train_gpu_hours": 0.5 + i, "peak_gpu_mb": 2000.0 + i,
        "reload_check_rel_err": 0.0,
    }


def make_root(tmp_path, epochs=22, flights=9156):
    root = tmp_path / "repo"
    (root / "docs" / "results").mkdir(parents=True)
    (root / "data" / "stats").mkdir(parents=True)
    (root / pw.EPOCHS_FILE).write_text(json.dumps({"schema": "p10_epochs/1", "epochs": epochs}))
    (root / pw.STATS_FILE).write_text(json.dumps({"kind": "alldev"}))
    for i, key in enumerate(pw.KEYS):
        d = root / "runs" / pw.RUN_ID.format(key=key)
        d.mkdir(parents=True)
        torch.save(sd_of(i), d / "final.pt")
        (d / "final.json").write_text(json.dumps(final_record(root, key, i, epochs, flights)))
    return root


def final_path(root, which):
    return root / "runs" / pw.RUN_ID.format(key=which) / "final.json"


def edit_final(root, which, **kw):
    f = final_path(root, which)
    r = json.loads(f.read_text())
    r.update(kw)
    f.write_text(json.dumps(r))


def put_pt(root, which, obj, **kw):
    """Replace final.pt and make final.json agree with the new file (so that only the content is wrong)."""
    pt = root / "runs" / pw.RUN_ID.format(key=which) / "final.pt"
    torch.save(obj, pt)
    edit_final(root, which, weights_sha256=pw.sha256_file(pt), weights_bytes=pt.stat().st_size, **kw)


def written(tmp_path, **kw):
    root = make_root(tmp_path, **kw)
    pw.write(root, log=NOLOG)
    return root


# ---------------------------------------------------------------------------------------------- write
def test_write_copies_the_files_and_makes_the_manifest(tmp_path):
    root = written(tmp_path)
    for key in pw.KEYS:
        assert (root / pw.WEIGHTS[key]).read_bytes() == (root / "runs" / pw.RUN_ID.format(key=key) / "final.pt").read_bytes()
    man = json.loads((root / pw.MANIFEST).read_text())
    assert man["schema"] == pw.SCHEMA and man["seed"] == 0 and man["epochs"] == 22 and man["n_flights"] == 9156
    assert man["epochs_file_sha256"] == pw.sha256_file(root / pw.EPOCHS_FILE) and man["stats_sha256"] == pw.sha256_file(root / pw.STATS_FILE)
    assert man["validation"] == pw.NO_VALIDATION
    assert list(man["models"]) == ["Fstar", "A0"]
    f = man["models"]["Fstar"]
    assert f["file"] == "weights/fstar_alldev_s0.pt" and man["models"]["A0"]["file"] == "weights/a0_alldev_s0.pt"
    assert f["sha256"] == pw.sha256_file(root / pw.WEIGHTS["Fstar"]) and f["bytes"] == (root / pw.WEIGHTS["Fstar"]).stat().st_size
    assert (f["n_params"], f["state_tensors"], f["state_values"], f["state_dtypes"]) == (15, 2, 15, ["torch.float32"])
    assert (f["train_gpu_hours"], f["train_loss_first_epoch"], f["train_loss_last_epoch"], f["steps"], f["lr"], f["batch_size"]) == (0.5, 3.0, 1.0, 100, 0.001, 16)
    assert man["models"]["A0"]["train_gpu_hours"] == 1.5


def test_build_writes_nothing(tmp_path):
    root = make_root(tmp_path)
    pw.build(root)
    assert not (root / "weights").exists()


def test_the_manifest_is_the_same_in_two_folders(tmp_path):
    a = written(tmp_path / "a")
    b = written(tmp_path / "b")
    assert (a / pw.MANIFEST).read_bytes() == (b / pw.MANIFEST).read_bytes()


def test_a_second_write_changes_nothing(tmp_path):
    root = written(tmp_path)
    before = {p: p.read_bytes() for p in (root / "weights").iterdir()}
    mt = {p: p.stat().st_mtime_ns for p in before}
    pw.write(root, log=NOLOG)
    assert {p: p.read_bytes() for p in (root / "weights").iterdir()} == before
    assert {p: p.stat().st_mtime_ns for p in before} == mt


def test_write_finishes_a_cut_off_run(tmp_path):
    root = make_root(tmp_path)
    (root / "weights").mkdir()
    shutil.copy(root / "runs" / pw.RUN_ID.format(key="Fstar") / "final.pt", root / pw.WEIGHTS["Fstar"])  # one copy made, no manifest
    (root / "weights" / "a0_alldev_s0.pt.tmp").write_bytes(b"half")  # a cut-off copy
    pw.write(root, log=NOLOG)
    pw.check(root, log=NOLOG)
    assert (root / pw.MANIFEST).is_file()


@pytest.mark.parametrize("what,kw,fragment", [
    ("smoke", {"smoke": True}, "smoke"),
    ("key", {"key": "A0"}, "key"),
    ("run id", {"run_id": "P10_other"}, "run id"),
    ("seed", {"seed": 1}, "seed"),
    ("seed is a bool", {"seed": False}, "seed"),
    ("epochs", {"epochs": 21}, "epochs"),
    ("epochs_run", {"epochs_run": 21}, "epochs_run"),
    ("early stop", {"early_stop": True}, "early_stop"),
    ("a validation record", {"val": {"auroc": 0.9}}, "early_stop or val"),
    ("stats hash", {"stats_sha256": "0" * 64}, "statistics hash"),
    ("weights hash", {"weights_sha256": "0" * 64}, "sha256 of final.pt"),
    ("weights size", {"weights_bytes": 7}, "bytes"),
    ("reload error", {"reload_check_rel_err": 1.0e-3}, "save-and-load"),
    ("reload error is nan", {"reload_check_rel_err": float("nan")}, "finite"),
    ("reload error is negative", {"reload_check_rel_err": -1.0}, "save-and-load"),
    ("loss is nan", {"train_loss_last_epoch": float("nan")}, "finite"),
    ("gpu hours is a string", {"train_gpu_hours": "0.9"}, "finite"),
    ("model name", {"model": ""}, "model"),
    ("n_params", {"n_params": 0}, "n_params"),
    ("steps is a float", {"steps": 100.0}, "steps"),
    ("schema", {"schema": "p10_final/2"}, "schema"),
    ("weights file name", {"weights_file": "best.pt"}, "weights_file"),
])
def test_write_refuses_a_run_record_that_is_not_right(tmp_path, what, kw, fragment):
    root = make_root(tmp_path)
    edit_final(root, "Fstar", **kw)
    with pytest.raises(pw.Stop) as e:
        pw.write(root, log=NOLOG)
    assert fragment in str(e.value), what
    assert not (root / "weights").exists()


def test_write_refuses_a_missing_field(tmp_path):
    root = make_root(tmp_path)
    r = json.loads(final_path(root, "A0").read_text())
    del r["lr"]
    final_path(root, "A0").write_text(json.dumps(r))
    with pytest.raises(pw.Stop, match="lr"):
        pw.write(root, log=NOLOG)


def test_write_refuses_a_run_that_is_not_complete(tmp_path):
    root = make_root(tmp_path)
    final_path(root, "A0").unlink()
    with pytest.raises(pw.Stop, match="not complete"):
        pw.write(root, log=NOLOG)
    assert not (root / "weights").exists()


def test_write_refuses_an_epochs_file_that_disagrees_with_the_runs(tmp_path):
    root = make_root(tmp_path)
    (root / pw.EPOCHS_FILE).write_text(json.dumps({"epochs": 23}))
    with pytest.raises(pw.Stop, match="epochs"):
        pw.write(root, log=NOLOG)


def test_write_refuses_a_bad_epochs_file(tmp_path):
    root = make_root(tmp_path)
    (root / pw.EPOCHS_FILE).write_text(json.dumps({"epochs": True}))
    with pytest.raises(pw.Stop, match="epochs"):
        pw.write(root, log=NOLOG)


def test_write_refuses_final_pt_that_changed_after_the_fit(tmp_path):
    root = make_root(tmp_path)
    torch.save(sd_of(5), root / "runs" / pw.RUN_ID.format(key="Fstar") / "final.pt")
    with pytest.raises(pw.Stop, match="sha256 of final.pt"):
        pw.write(root, log=NOLOG)


def test_write_refuses_runs_with_different_flight_counts(tmp_path):
    root = make_root(tmp_path)
    edit_final(root, "A0", n_flights=9000)
    with pytest.raises(pw.Stop, match="different numbers of flights"):
        pw.write(root, log=NOLOG)


def test_write_refuses_a_file_that_is_too_big(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    monkeypatch.setattr(pw, "MAX_BYTES", 100)
    with pytest.raises(pw.Stop, match="the limit is 100"):
        pw.write(root, log=NOLOG)


@pytest.mark.parametrize("what,obj,fragment", [
    ("nan weights", {"w": torch.tensor([1.0, float("nan"), 2.0] * 5)}, "not finite"),
    ("inf weights", {"w": torch.tensor([float("inf")] * 15)}, "not finite"),
    ("not a dict", [torch.zeros(15)], "state dict"),
    ("not tensors", {"w": [1, 2, 3]}, "state dict"),
    ("empty", {}, "state dict"),
    ("fewer values than parameters", {"w": torch.zeros(14)}, "fewer"),
])
def test_write_refuses_weights_that_are_not_a_model(tmp_path, what, obj, fragment):
    root = make_root(tmp_path)
    put_pt(root, "Fstar", obj)
    with pytest.raises(pw.Stop, match=fragment):
        pw.write(root, log=NOLOG)
    assert not (root / "weights").exists(), what


def test_write_refuses_a_file_that_is_not_a_torch_file(tmp_path):
    root = make_root(tmp_path)
    pt = root / "runs" / pw.RUN_ID.format(key="Fstar") / "final.pt"
    pt.write_bytes(b"this is not a torch file")
    edit_final(root, "Fstar", weights_sha256=pw.sha256_file(pt), weights_bytes=pt.stat().st_size)
    with pytest.raises(pw.Stop, match="cannot be loaded"):
        pw.write(root, log=NOLOG)


def test_write_does_not_overwrite_a_different_weights_file(tmp_path):
    root = make_root(tmp_path)
    (root / "weights").mkdir()
    (root / pw.WEIGHTS["A0"]).write_bytes(b"mine")
    with pytest.raises(pw.Stop, match="differs"):
        pw.write(root, log=NOLOG)
    assert (root / pw.WEIGHTS["A0"]).read_bytes() == b"mine" and not (root / pw.MANIFEST).exists()


def test_a_copy_that_differs_is_removed_and_stops(tmp_path, monkeypatch):
    root = make_root(tmp_path)

    def bad_copy(src, dst):
        Path(dst).write_bytes(b"not the same bytes")

    monkeypatch.setattr(pw, "_copy_atomic", bad_copy)
    with pytest.raises(pw.Stop, match="the copy differs"):
        pw.write(root, log=NOLOG)
    assert not (root / pw.WEIGHTS["Fstar"]).exists() and not (root / pw.MANIFEST).exists()


def test_write_does_not_overwrite_a_different_manifest(tmp_path):
    root = written(tmp_path)
    man = json.loads((root / pw.MANIFEST).read_text())
    man["models"]["Fstar"]["steps"] += 1
    (root / pw.MANIFEST).write_text(json.dumps(man))
    before = (root / pw.MANIFEST).read_bytes()
    with pytest.raises(pw.Stop, match="written once"):
        pw.write(root, log=NOLOG)
    assert (root / pw.MANIFEST).read_bytes() == before


# ---------------------------------------------------------------------------------------------- check
def test_check_needs_no_run_folder(tmp_path):
    root = written(tmp_path)
    shutil.rmtree(root / "runs")  # a clean clone has the weights folder, not the runs
    pw.check(root, log=NOLOG)


def test_check_fails_without_a_manifest(tmp_path):
    with pytest.raises(pw.Stop, match="missing"):
        pw.check(make_root(tmp_path), log=NOLOG)


def test_check_finds_a_changed_weights_file(tmp_path):
    root = written(tmp_path)
    torch.save(sd_of(9), root / pw.WEIGHTS["A0"])
    with pytest.raises(pw.Stop, match="differs from the manifest"):
        pw.check(root, log=NOLOG)


def test_check_finds_a_missing_weights_file(tmp_path):
    root = written(tmp_path)
    (root / pw.WEIGHTS["Fstar"]).unlink()
    with pytest.raises(pw.Stop, match="missing"):
        pw.check(root, log=NOLOG)


def test_check_finds_a_changed_statistics_or_epochs_file(tmp_path):
    root = written(tmp_path)
    (root / pw.STATS_FILE).write_text("{}")
    with pytest.raises(pw.Stop, match="statistics|STATS|ngafid_alldev"):
        pw.check(root, log=NOLOG)
    root = written(tmp_path / "second")
    (root / pw.EPOCHS_FILE).write_text(json.dumps({"epochs": 22, "extra": 1}))
    with pytest.raises(pw.Stop, match="epochs"):
        pw.check(root, log=NOLOG)


@pytest.mark.parametrize("edit,fragment", [
    (lambda m: m["models"]["Fstar"].update(state_values=99), "tensors differ"),
    (lambda m: m["models"]["Fstar"].update(state_tensors=3), "tensors differ"),
    (lambda m: m["models"]["Fstar"].update(state_dtypes=["torch.float16"]), "tensors differ"),
    (lambda m: m["models"]["Fstar"].update(n_params=999), "tensors differ"),
    (lambda m: m["models"]["A0"].update(sha256="0" * 64), "differs from the manifest"),
    (lambda m: m["models"]["A0"].update(bytes=1), "differs from the manifest"),
    (lambda m: m["models"]["A0"].update(file="weights/other.pt"), "not the file"),
    (lambda m: m.update(schema="p10_weights_manifest/2"), "not a"),
    (lambda m: m["models"].pop("A0"), "not a"),
    (lambda m: m.update(epochs=21), "epochs"),
])
def test_check_finds_a_changed_manifest(tmp_path, edit, fragment):
    root = written(tmp_path)
    man = json.loads((root / pw.MANIFEST).read_text())
    edit(man)
    (root / pw.MANIFEST).write_text(json.dumps(man))
    with pytest.raises(pw.Stop, match=fragment):
        pw.check(root, log=NOLOG)


def test_check_compares_with_the_run_folder_when_it_is_there(tmp_path):
    root = written(tmp_path)
    edit_final(root, "A0", weights_sha256="1" * 64)
    with pytest.raises(pw.Stop, match="final.json"):
        pw.check(root, log=NOLOG)


def test_main_returns_1_and_prints_stop(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pw, "ROOT", make_root(tmp_path))
    edit_final(pw.ROOT, "Fstar", smoke=True)
    assert pw.main(["--write"]) == 1
    assert "STOP:" in capsys.readouterr().out
    assert pw.main(["--check"]) == 1


def test_main_prints_the_runs_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pw, "ROOT", make_root(tmp_path))
    assert pw.main([]) == 0
    out = capsys.readouterr().out
    assert "Fstar" in out and "A0" in out and "Nothing written" in out and not (pw.ROOT / "weights").exists()


# ---------------------------------------------------------------------------------------------- the real runner
def _load_runner_tests():
    spec = importlib.util.spec_from_file_location("runner_tests_p10a", Path(__file__).with_name("test_p10a_train.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_runner_output_is_accepted(tmp_path, monkeypatch):
    """final.json and final.pt as train/train_p10.py makes them (tiny model, made-up flights) go through --write and --check."""
    T = _load_runner_tests()
    from data import datasets

    def prepare(x, mean, std):
        x = np.asarray(x, dtype=np.float64)
        miss = ~np.isfinite(x)
        return ((np.where(miss, 0.0, x) - mean) / np.maximum(std, 1e-6)).astype(np.float32), miss

    monkeypatch.setattr(datasets.ng, "prepare_input", prepare, raising=False)
    monkeypatch.setattr(datasets, "segment_phases", lambda a, i, v, cfg=None: np.zeros(len(a), dtype=np.int64))
    monkeypatch.setattr(datasets, "load_phase_config", lambda *a, **k: object())
    store = T.FakeStore()
    stats = T.make_stats(tmp_path, store)
    root = T.make_root(tmp_path, epochs=2)
    for key in pw.KEYS:
        T.run(tmp_path, key=key, epochs=2, store=T.FakeStore(), stats=stats, root=root, runs=root / "runs")
    (root / "data" / "stats").mkdir(parents=True)
    shutil.copy(stats / "ngafid_alldev.json", root / pw.STATS_FILE)
    man = pw.write(root, log=NOLOG)
    pw.check(root, log=NOLOG)
    assert man["epochs"] == 2 and set(man["models"]) == set(pw.KEYS)
    assert all(e["state_values"] >= e["n_params"] for e in man["models"].values())


# ---------------------------------------------------------------------------------------------- DEC-75, STATUS.md and the real folder
def records():
    import re

    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?=## DEC-\d+\s*$)", text)
    return {re.match(r"## (DEC-\d+)", p).group(1): p for p in parts if p.startswith("## DEC-")}


def test_dec75_is_present_once_and_right_after_dec74():
    import re

    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", text)
    assert heads.count("DEC-75") == 1 and heads.index("DEC-75") == heads.index("DEC-74") + 1


def test_dec75_has_its_items_and_the_file_names():
    d = records()["DEC-75"]
    for item in "abcdefg":
        assert f"\n({item}) " in d, item
    for name in ("weights/fstar_alldev_s0.pt", "weights/a0_alldev_s0.pt", "weights/MANIFEST.json", "scripts/p10_weights.py", "git add -f"):
        assert name in d, name
    assert pw.WEIGHTS == {"Fstar": "weights/fstar_alldev_s0.pt", "A0": "weights/a0_alldev_s0.pt"} and pw.MANIFEST == "weights/MANIFEST.json"


def test_dec74_is_unchanged_in_its_place():
    d = records()["DEC-74"]
    assert "The count is 22." in d and "(i) After the runs" in d


def test_the_real_weights_folder_equals_its_manifest():
    if not (ROOT / pw.MANIFEST).exists():
        pytest.skip("weights/MANIFEST.json is not there yet (P10.A2 not installed).")
    pw.check(ROOT, log=NOLOG)
    man = json.loads((ROOT / pw.MANIFEST).read_text())
    assert man["epochs"] == json.loads((ROOT / pw.EPOCHS_FILE).read_text())["epochs"]
    status = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    assert "| P10.1 | DONE |" in status and "(2 runs;" in status
    for key in pw.KEYS:
        assert man["models"][key]["sha256"][:16] in status
