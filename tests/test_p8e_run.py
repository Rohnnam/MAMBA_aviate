"""P8.15 to P8.18 (DEC-65): the whole job of audit.run_clean on made-up files, with the data store, the model and the integrated gradients replaced by stand-ins.
What is tested: the order (guard, input checks, attribution, audits, records), the checks that stop the run before any attribution, the files that are written."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from audit import p8_constants as pc
from audit import p8_instances as pi
from audit import p8_model as pmod
from audit import p8_prep as pp
from audit import p8_suite as su
from audit import run_clean as rc

import p8c_rig as rig
from p8e_rig import C, make_folds

ROOT = Path(__file__).resolve().parents[1]
IDS_SEED = 0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Store:
    channels = list(rig.CHANNELS)


class Recorder:
    def __init__(self):
        self.ig_calls = []


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """A repository root with made-up files, and the patches that stand in for the data store, the model and the integrated gradients."""
    root = tmp_path / "repo"
    folds, table = make_folds()
    for f in ("configs/audit_thresholds.yaml", "configs/model_fstar.yaml"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, root / f)
    spec = pmod.fstar_spec(root)
    lock_lines, inputs, binaries = [f"{sha(root / rc.THRESHOLDS)}  {rc.THRESHOLDS}\n"], [], []
    (root / "locks").mkdir()
    (root / "locks" / "P8a.sha256").write_text("".join(lock_lines))
    dtw = {}
    for fd in folds:
        k = fd["fold"]
        p = root / "runs" / "P8_oof" / f"F_dev{k}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, R=fd["R"].astype(np.float32), prob=fd["prob"].astype(np.float32), y_binary=fd["y"], y_class=fd["y_class"], master_index=fd["ids"])
        inputs.append(f"{sha(p)}  runs/P8_oof/F_dev{k}.npz\n")
        rd = pmod.run_dir_of(root, spec, k)
        rd.mkdir(parents=True)
        for n in ("config.yaml", "metrics.json", "val_predictions.npz"):
            (rd / n).write_text("x\n")
        (rd / "best.pt").write_bytes(f"weights of fold {k}".encode())
        binaries.append(f"{sha(rd / 'best.pt')}  runs/{rd.name}/best.pt\n")
        d = root / "runs" / "P8_cache"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"dtw_dev{k}.npz", **fd["dtw"])
        dtw[k] = fd
    (root / "docs" / "results").mkdir(parents=True)
    (root / rc.INPUTS_LIST).write_text("".join(inputs))
    (root / rc.WEIGHTS_LIST).write_text("".join(binaries))
    (root / "docs" / "results" / "P8a_run_binaries.sha256").write_text(f"{'0' * 64}  runs/A1x_d64_m1_oponly_lr1e-3_dev0_s0/best.pt\n")  # the 11 runs made in P8: no F* line (DEC-66)
    (root / rc.OOF_JSON).write_text(json.dumps({"ok": True}))
    (root / rc.CONTROLS_JSON).write_text(json.dumps({"ok": True, "r8_2": {"oponly": {"auroc_by_fold": {"0": 0.555, "1": 0.561}, "auroc_mean": 0.558, "auroc_sd": 0.004, "n_folds": 2},
                                                                          "mononly": {"auroc_by_fold": {"0": 0.814, "1": 0.842}, "auroc_mean": 0.828, "auroc_sd": 0.02, "n_folds": 2}},
                                                    "fstar_reference": {"auroc_by_fold": {"0": 0.83, "1": 0.828}, "auroc_mean": 0.829, "auroc_sd": 0.001, "n_folds": 2}}))
    (root / "docs" / "results" / "B1.md").write_text("0.8120 0.8220 0.8067 0.8200\n")
    # ---- stand-ins
    import data.datasets as dd
    import data.ngafid as ng

    rec = Recorder()
    monkeypatch.setattr(ng, "NgafidStore", lambda *a, **k: Store(), raising=False)
    monkeypatch.setattr(dd, "channel_groups", lambda store: {}, raising=False)
    monkeypatch.setattr(pp, "load_table", lambda root_, out_dir: table)
    monkeypatch.setattr(pc, "constants", lambda path=None: dict(C))
    monkeypatch.setattr(su, "load_context", lambda store, root_, fold=0, table_dir="x": {"val": rig.FakeDS(dtw[fold]["ids"]), "sigma_oat": 5.0, "sigma_duration": 12.0})

    class FakeModel:
        def parameters(self):
            return []

    monkeypatch.setattr(pmod, "load_model", lambda run_dir, device: (FakeModel(), {}))

    def fake_ig(model, ds, ids, groups, device, nodes, rule, chunk, cache_path, best_sha, log, save_every=100):
        rec.ig_calls.append({"n": len(ids), "rule": rule, "nodes": nodes, "cache": Path(cache_path).name, "ids_equal_ds": [int(i) for i in ids] == [int(i) for i in ds.ids]})
        ids = np.asarray([int(i) for i in ids])
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_bytes(b"cache " + best_sha.encode())
        return 0.5 + (ids % 40) / 100.0, np.zeros(ids.size)

    monkeypatch.setattr(pi, "ig_shares", fake_ig)
    return root, rec, dtw, table


def go(root, *args):
    return rc.main(["--root", str(root), "--device", "cpu", *args])


def test_the_whole_job_writes_the_three_records(world, capsys):
    root, rec, dtw, _ = world
    assert go(root) == 0
    out = capsys.readouterr().out
    assert [c["cache"] for c in rec.ig_calls] == [f"clean_m_dev{k}.npz" for k in range(4)]
    assert all(c["rule"] == "gauss_legendre" and c["nodes"] == 64 and c["n"] == 120 and c["ids_equal_ds"] for c in rec.ig_calls)
    for o in rc.OUTPUTS:
        assert (root / o).is_file()
    j = json.loads((root / rc.OUT_JSON).read_text())
    assert j["ok"] is True and j["problems"] == [] and j["schema"] == "p8_clean/1" and [r["fold"] for r in j["folds"]] == [0, 1, 2, 3]
    assert j["context"]["thresholds"]["locked_in"] == "locks/P8a.sha256" and j["context"]["thresholds"]["sha256"] == sha(root / rc.THRESHOLDS)
    assert set(j["inputs"]) == {"0", "1", "2", "3"} and all(len(v["best_pt_sha256"]) == 64 and len(v["m_cache_sha256"]) == 64 for v in j["inputs"].values())
    assert j["pooled"]["label"] == "pooled over four fold models" and j["identity_probe"]["available"] is False
    assert j["context"]["b1_check"]["missing"] == []
    assert "AU1" in (root / rc.OUT_AU1).read_text() and "Operational-only AUROC" in (root / rc.OUT_AU1).read_text()
    assert len((root / rc.OUT_CSV).read_text().strip().split("\n")) == 1 + 480
    assert "flight status, all 480" in out and "pooled over four fold models" in out


def test_a_second_run_gives_the_same_files(world):
    root, _, _, _ = world
    assert go(root) == 0
    first = {o: (root / o).read_bytes() for o in rc.OUTPUTS if o != rc.OUT_JSON}
    j1 = json.loads((root / rc.OUT_JSON).read_text())
    assert go(root) == 0
    assert {o: (root / o).read_bytes() for o in first} == first
    j2 = json.loads((root / rc.OUT_JSON).read_text())
    for j in (j1, j2):
        j.pop("seconds")
        for v in j["inputs"].values():
            v.pop("m_seconds")
    assert j1 == j2


def test_m_only_makes_the_attribution_and_writes_no_record(world):
    root, rec, _, _ = world
    assert go(root, "--m-only") == 0
    assert len(rec.ig_calls) == 4 and not any((root / o).exists() for o in rc.OUTPUTS)


@pytest.mark.parametrize("what,needle", [
    ("oof_sha", "F_dev1.npz: sha256"),
    ("best_sha", "best.pt: sha256"),
    ("oof_not_ok", "P8_oof.json does not say ok"),
    ("controls_not_ok", "P8B_controls.json does not say ok"),
    ("dtw_missing", "python -m audit.p8_prep dtw --fold 2"),
    ("oof_missing", "F_dev3.npz is missing"),
    ("inputs_list_missing", "P8a_inputs.sha256 is missing"),
    ("weights_list_missing", "P8a_weights.sha256 is missing"),
    ("weights_line_missing", "dev2_s0/best.pt: sha256"),
])
def test_input_problems_stop_the_run_before_any_attribution(world, capsys, what, needle):
    root, rec, _, _ = world
    if what == "oof_sha":
        p = root / "runs" / "P8_oof" / "F_dev1.npz"
        p.write_bytes(p.read_bytes() + b"x")
    elif what == "best_sha":
        p = next(root.glob("runs/*dev2_s0/best.pt"))
        p.write_bytes(b"other weights")
    elif what == "oof_not_ok":
        (root / rc.OOF_JSON).write_text(json.dumps({"ok": False}))
    elif what == "controls_not_ok":
        (root / rc.CONTROLS_JSON).write_text(json.dumps({"ok": False, "r8_2": {}}))
    elif what == "dtw_missing":
        (root / "runs" / "P8_cache" / "dtw_dev2.npz").unlink()
    elif what == "oof_missing":
        (root / "runs" / "P8_oof" / "F_dev3.npz").unlink()
    elif what == "weights_list_missing":
        (root / rc.WEIGHTS_LIST).unlink()
    elif what == "weights_line_missing":
        keep = [ln for ln in (root / rc.WEIGHTS_LIST).read_text().splitlines() if "dev2_s0" not in ln]
        (root / rc.WEIGHTS_LIST).write_text("\n".join(keep) + "\n")
    else:
        (root / rc.INPUTS_LIST).unlink()
    assert go(root) == 1
    assert needle in capsys.readouterr().out
    assert rec.ig_calls == [] and not any((root / o).exists() for o in rc.OUTPUTS)


def test_other_flights_than_the_val_part_stop_the_run(world, capsys):
    root, rec, dtw, _ = world
    p = root / "runs" / "P8_oof" / "F_dev0.npz"
    f = dict(np.load(p))
    f["master_index"] = f["master_index"][::-1].copy()
    np.savez(p, **f)
    lines = [ln for ln in (root / rc.INPUTS_LIST).read_text().splitlines() if "F_dev0" not in ln] + [f"{sha(p)}  runs/P8_oof/F_dev0.npz"]
    (root / rc.INPUTS_LIST).write_text("\n".join(lines) + "\n")
    assert go(root) == 1
    assert "are not the VAL flights of DEV fold 0" in capsys.readouterr().out and rec.ig_calls == []


def test_a_dtw_table_that_lacks_flights_stops_the_run_before_the_attribution(world, capsys):
    root, rec, dtw, _ = world
    p = root / "runs" / "P8_cache" / "dtw_dev1.npz"
    f = dict(np.load(p))
    f["after_ids"] = f["after_ids"][3:]
    f["dtw"] = f["dtw"][:, 3:]
    np.savez(p, **f)
    assert go(root) == 1
    out = capsys.readouterr().out
    assert "fold 1" in out and "after-flights with a profile are not in the DTW table" in out and rec.ig_calls == []


def test_a_locked_record_is_not_written_again(world, capsys):
    root, rec, _, _ = world
    (root / "locks" / "P8b.sha256").write_text(f"{'1' * 64}  {rc.OUT_AU1}\n")
    assert go(root) == 2
    assert "R7" in capsys.readouterr().out and rec.ig_calls == []


def test_check_inputs_makes_every_check_before_the_attribution_and_writes_nothing(world, capsys):
    root, rec, _, _ = world
    assert go(root, "--check-inputs") == 0
    out = capsys.readouterr().out
    assert "input checks passed: 4 folds, 480 flights" in out and "sigma_OAT 5" in out and "sigma_duration 12" in out
    assert rec.ig_calls == [] and not any((root / o).exists() for o in rc.OUTPUTS) and not list((root / "runs" / "P8_cache").glob("clean_m_dev*.npz"))


@pytest.mark.parametrize("what,needle", [
    ("best_sha", "best.pt: sha256"),
    ("dtw_missing", "python -m audit.p8_prep dtw --fold 2"),
    ("weights_line_missing", "dev2_s0/best.pt: sha256"),
])
def test_check_inputs_stops_on_the_same_problems_as_the_job(world, capsys, what, needle):
    root, rec, _, _ = world
    if what == "best_sha":
        next(root.glob("runs/*dev2_s0/best.pt")).write_bytes(b"other weights")
    elif what == "dtw_missing":
        (root / "runs" / "P8_cache" / "dtw_dev2.npz").unlink()
    else:
        keep = [ln for ln in (root / rc.WEIGHTS_LIST).read_text().splitlines() if "dev2_s0" not in ln]
        (root / rc.WEIGHTS_LIST).write_text("\n".join(keep) + "\n")
    assert go(root, "--check-inputs") == 1
    assert needle in capsys.readouterr().out and rec.ig_calls == []


def test_check_inputs_stops_when_a_dtw_table_does_not_cover_the_flights(world, capsys):
    root, rec, _, _ = world
    p = root / "runs" / "P8_cache" / "dtw_dev1.npz"
    f = dict(np.load(p))
    f["after_ids"] = f["after_ids"][3:]
    f["dtw"] = f["dtw"][:, 3:]
    np.savez(p, **f)
    assert go(root, "--check-inputs") == 1
    assert "after-flights with a profile are not in the DTW table" in capsys.readouterr().out and rec.ig_calls == []


def test_the_f_star_hashes_are_read_from_the_p8a_weights_list_not_from_the_list_of_the_p8_runs(world):
    root, rec, _, _ = world
    assert rc.WEIGHTS_LIST == "docs/results/P8a_weights.sha256" and not hasattr(rc, "BINARIES_LIST")
    assert "runs/A1x_d64_m1_lr1e-3_dev0_s0/best.pt" not in (root / "docs" / "results" / "P8a_run_binaries.sha256").read_text()
    assert go(root) == 0
