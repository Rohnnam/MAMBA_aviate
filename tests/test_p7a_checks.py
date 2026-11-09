"""G7.1 and G7.2 driver (audit/p7_checks.py), on made-up files. No real data."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

from audit import erasure, p7_checks, targets
from p7_synth import make_reps, make_store2, make_wsum, sha256_file


@pytest.fixture()
def world(tmp_path):
    store, _ = make_store2(tmp_path / "data")
    wsum, wpath, wman = make_wsum(store, tmp_path)
    r, rpath, rman = make_reps(store, wsum, tmp_path)
    return store, tmp_path, rpath, rman, wman


def argv_of(tmp, extra=()):
    return ["--reps-dir", str(tmp / "runs" / "P6_reps"), "--reps-manifest", str(tmp / "docs" / "results" / "P6_representations.sha256"),
            "--wsum-manifest", str(tmp / "docs" / "results" / "P6_inputs.sha256"), "--docs-dir", str(tmp / "out"), *extra]


def test_both_gates_pass_on_made_up_files_and_the_record_is_written(world, capsys):
    store, tmp, rpath, rman, wman = world
    assert p7_checks.main(argv_of(tmp), store=store) == 0
    rec = json.loads((tmp / "out" / "P7_checks.json").read_text())
    assert rec["g71"]["pass"] is True and rec["g72"]["pass"] is True
    assert rec["g72"]["max_in_sample_r2_after"] <= 0.01 and max(rec["g72"]["before"]["r2_in_sample"]) > 0.5
    assert rec["reps_sha256"] == sha256_file(rpath) and rec["wsum_sha256"] == sha256_file(Path(store.cache_dir) / "ds02_p6_wsummaries.npz")
    assert rec["baseline"] == "FstarN_ds02_s0" and rec["n_dev"] == int((store.arrays["split"] != 2).sum()) and rec["dev_units"] == [2, 5, 10, 16, 18, 20]
    md = (tmp / "out" / "P7_checks.md").read_text()
    assert "G7.1" in md and "G7.2" in md and "PASS" in md and "No EVAL row was used" in md
    out = capsys.readouterr().out
    assert "G7.1 PASS" in out and "G7.2 PASS" in out
    assert "NaN" not in (tmp / "out" / "P7_checks.json").read_text()


def test_the_eval_rows_of_r_are_never_used(world):
    store, tmp, rpath, rman, wman = world
    assert p7_checks.main(argv_of(tmp, ["--docs-dir", str(tmp / "a")]), store=store) == 0
    with np.load(rpath) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["R"][arrs["split"] == 2] = np.nan  # the EVAL rows become NaN: a check that read them would fail or change
    np.savez(rpath, **arrs)
    rman.write_text(f"{sha256_file(rpath)}  runs/P6_reps/{rpath.name}\n", encoding="utf-8")
    assert p7_checks.main(argv_of(tmp, ["--docs-dir", str(tmp / "b")]), store=store) == 0
    a = json.loads((tmp / "a" / "P7_checks.json").read_text())
    b = json.loads((tmp / "b" / "P7_checks.json").read_text())
    for k in ("g71", "g72", "n_dev", "dev_units"):
        assert a[k] == b[k]
    assert a["reps_sha256"] != b["reps_sha256"]


def test_a_changed_representation_file_stops(world, capsys):
    store, tmp, rpath, rman, wman = world
    rman.write_text(f"{'0' * 64}  runs/P6_reps/{rpath.name}\n", encoding="utf-8")
    assert p7_checks.main(argv_of(tmp), store=store) == 2
    assert "STOP" in capsys.readouterr().out and not (tmp / "out" / "P7_checks.json").exists()


def test_a_missing_representation_file_stops(world, capsys):
    store, tmp, rpath, rman, wman = world
    rpath.unlink()
    assert p7_checks.main(argv_of(tmp), store=store) == 2
    assert "STOP" in capsys.readouterr().out


def test_a_changed_wsummary_file_stops(world, capsys):
    store, tmp, rpath, rman, wman = world
    wman.write_text(f"{'1' * 64}  data/cache/ncmapss/ds02_p6_wsummaries.npz\n", encoding="utf-8")
    assert p7_checks.main(argv_of(tmp), store=store) == 2
    assert "STOP" in capsys.readouterr().out


def test_representation_rows_that_disagree_with_the_model_file_stop(world, capsys):
    store, tmp, rpath, rman, wman = world
    with np.load(rpath) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["cycle"] = arrs["cycle"][::-1].copy()
    np.savez(rpath, **arrs)
    rman.write_text(f"{sha256_file(rpath)}  runs/P6_reps/{rpath.name}\n", encoding="utf-8")
    assert p7_checks.main(argv_of(tmp), store=store) == 2
    assert "differ in 'cycle'" in capsys.readouterr().out


def test_non_finite_dev_r_stops(world, capsys):
    store, tmp, rpath, rman, wman = world
    with np.load(rpath) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["R"][0, 0] = np.inf
    np.savez(rpath, **arrs)
    rman.write_text(f"{sha256_file(rpath)}  runs/P6_reps/{rpath.name}\n", encoding="utf-8")
    assert p7_checks.main(argv_of(tmp), store=store) == 2
    assert "not finite" in capsys.readouterr().out


def test_an_eraser_that_erases_nothing_fails_g72_and_the_record_says_so(world, monkeypatch, capsys):
    store, tmp, rpath, rman, wman = world
    monkeypatch.setattr(erasure, "apply_leace", lambda eraser, x: np.asarray(x, dtype=np.float64))
    assert p7_checks.main(argv_of(tmp), store=store) == 1
    rec = json.loads((tmp / "out" / "P7_checks.json").read_text())
    assert rec["g71"]["pass"] is True and rec["g72"]["pass"] is False
    assert "G7.2 FAIL" in capsys.readouterr().out and "FAIL" in (tmp / "out" / "P7_checks.md").read_text()


def test_a_broken_reversal_fails_g71(world, monkeypatch):
    store, tmp, rpath, rman, wman = world
    import torch

    class Wrong(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return g * ctx.lam, None  # the sign is missing

    monkeypatch.setattr(erasure, "_GradReverse", Wrong)
    assert p7_checks.main(argv_of(tmp), store=store) == 1
    rec = json.loads((tmp / "out" / "P7_checks.json").read_text())
    assert rec["g71"]["pass"] is False


def test_require_gates_accepts_only_a_passed_record_with_the_same_files(world, tmp_path):
    store, tmp, rpath, rman, wman = world
    assert p7_checks.main(argv_of(tmp), store=store) == 0
    path = tmp / "out" / "P7_checks.json"
    rec = json.loads(path.read_text())
    got = p7_checks.require_gates(path, rec["reps_sha256"], rec["wsum_sha256"])
    assert got["g72"]["pass"] is True
    with pytest.raises(targets.InputMismatch, match="other representation"):
        p7_checks.require_gates(path, "0" * 64, rec["wsum_sha256"])
    with pytest.raises(targets.InputMismatch, match="other representation"):
        p7_checks.require_gates(path, rec["reps_sha256"], "0" * 64)
    with pytest.raises(targets.InputMismatch, match="missing"):
        p7_checks.require_gates(tmp / "out" / "nope.json", rec["reps_sha256"], rec["wsum_sha256"])
    for key in ("g71", "g72"):
        bad = json.loads(json.dumps(rec))
        bad[key]["pass"] = False
        bp = tmp / f"bad_{key}.json"
        bp.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(targets.InputMismatch, match="does not say that G7.1 and G7.2 passed"):
            p7_checks.require_gates(bp, rec["reps_sha256"], rec["wsum_sha256"])
    bad = json.loads(json.dumps(rec))
    del bad["g72"]
    bp = tmp / "bad_missing.json"
    bp.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(targets.InputMismatch):
        p7_checks.require_gates(bp, rec["reps_sha256"], rec["wsum_sha256"])


def test_the_driver_does_not_import_the_theta_module():
    import subprocess

    code = ("import sys; import audit.p7_checks, audit.erasure, models.p7_models; "
            "bad=[m for m in sys.modules if m.startswith('data.ncmapss_analysis')]; print(bad); sys.exit(1 if bad else 0)")
    env = {**__import__("os").environ, "PYTHONPATH": ":".join(sys.path)}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(Path(__file__).resolve().parents[1]))
    assert r.returncode == 0, r.stdout + r.stderr
