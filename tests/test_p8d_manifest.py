"""The weights manifest of P8a (DEC-63). audit/p8_manifest.py."""
import hashlib
import json

import pytest
import yaml

from audit import p8_manifest as pm


def sha(b):
    return hashlib.sha256(b).hexdigest()


SPEC = {"model": "A1x_d64_m1", "lr": 0.001, "batch_size": 16, "d_model": 64, "n_params": 208980}
CONTROLS = [f"A1x_d64_m1_{v}_lr1e-3_dev{k}_s0" for v in ("oponly", "mononly") for k in (0, 1)]
SUITE = {n: f"A1x_d64_m1_{n.lower()}_lr1e-3_dev0_s0" for n in ("F5a", "F5b", "F5c", "F6", "F7a", "F7b", "F7c")}
FSTAR = [f"A1x_d64_m1_lr1e-3_dev{k}_s0" for k in range(4)]


@pytest.fixture()
def root(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "model_fstar.yaml").write_text(yaml.safe_dump(SPEC))
    (tmp_path / "docs" / "results").mkdir(parents=True)
    for rid in FSTAR + CONTROLS + list(SUITE.values()):
        (tmp_path / "runs" / rid).mkdir(parents=True)
        (tmp_path / "runs" / rid / "best.pt").write_bytes(rid.encode())
    h = lambda rid: sha(rid.encode())  # noqa: E731
    (tmp_path / pm.OOF).write_text(json.dumps({"per_fold": [{"fold": k, "best_pt_sha256": h(r)} for k, r in enumerate(FSTAR)]}))
    (tmp_path / pm.CONTROLS).write_text(json.dumps({"runs": [{"run_id": r, "best_pt_sha256": h(r)} for r in CONTROLS]}))
    (tmp_path / pm.SUITE).write_text(json.dumps({"detail": {n: {"run": r, "best_pt_sha256": h(r)} for n, r in SUITE.items()}}))
    return tmp_path


def test_fifteen_lines_in_the_order_f_star_controls_suite(root):
    text, problems = pm.build(root)
    assert problems == []
    lines = text.splitlines()
    assert len(lines) == 15 and text.endswith("\n")
    ids = [ln.split("  ")[1] for ln in lines]
    assert ids == [f"runs/{r}/best.pt" for r in FSTAR + CONTROLS + list(SUITE.values())]
    assert lines[0] == f"{sha(FSTAR[0].encode())}  runs/{FSTAR[0]}/best.pt"  # sha256sum format: hash, two spaces, path


def test_main_writes_the_file_and_check_compares_it(root, capsys):
    assert pm.main(["--root", str(root)]) == 0
    assert (root / pm.OUT).is_file() and "15 models" in capsys.readouterr().out
    assert pm.main(["--root", str(root), "--check"]) == 0
    (root / pm.OUT).write_text("x\n")
    assert pm.main(["--root", str(root), "--check"]) == 1


def test_a_weights_file_that_is_not_the_one_of_the_record_stops_everything(root, capsys):
    (root / "runs" / CONTROLS[2] / "best.pt").write_bytes(b"another file")
    assert pm.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert f"control {CONTROLS[2]}: best.pt sha256" in out and "differs from the record" in out and not (root / pm.OUT).exists()


def test_a_missing_weights_file_or_record_is_a_stop(root, capsys):
    (root / "runs" / SUITE["F6"] / "best.pt").unlink()
    assert pm.main(["--root", str(root)]) == 1 and "best.pt is missing" in capsys.readouterr().out
    (root / pm.SUITE).unlink()
    assert pm.main(["--root", str(root)]) == 2 and "STOP:" in capsys.readouterr().out


def test_a_record_without_a_hash_cannot_be_compared(root, capsys):
    d = json.loads((root / pm.OOF).read_text())
    d["per_fold"][1].pop("best_pt_sha256")
    (root / pm.OOF).write_text(json.dumps(d))
    assert pm.main(["--root", str(root)]) == 1 and "no best.pt hash to compare with" in capsys.readouterr().out


def test_the_number_of_models_is_checked(root):
    d = json.loads((root / pm.CONTROLS).read_text())
    d["runs"].pop()
    (root / pm.CONTROLS).write_text(json.dumps(d))
    with pytest.raises(ValueError, match="expected 15 models"):
        pm.build(root)
