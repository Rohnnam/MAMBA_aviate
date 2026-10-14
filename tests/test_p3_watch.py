"""The live view of the 16 runs: read only, right numbers, right warnings."""
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def w():
    spec = importlib.util.spec_from_file_location("watch_p3a", ROOT / "scripts" / "watch_p3a.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def partial(root, rid, epochs, secs=100.0, bad=1, age=10.0):
    d = Path(root) / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text("x")
    hist = [{"epoch": i + 1, "train_loss": 1.0 / (i + 1), "val_auroc": 0.7 + 0.01 * i, "seconds": secs, "peak_gpu_mb": 2000.0} for i in range(epochs)]
    torch.save({"model": {}, "state": {"epoch": epochs, "step": epochs * 10, "best_epoch": epochs - bad, "bad": bad, "history": hist}}, d / "last.pt")
    t = time.time() - age
    os.utime(d / "last.pt", (t, t))


def complete(root, rid, hours=1.0, epochs=12):
    d = Path(root) / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text("x")
    (d / "metrics.json").write_text(json.dumps({"val": {"auroc": 0.81}, "epochs_run": epochs, "best_epoch": 7, "stop_reason": "early_stop", "train_gpu_hours": hours,
                                                "history": [{"seconds": 60.0}] * epochs}))


def test_fmt_dur(w):
    assert w.fmt_dur(45) == "45 s" and w.fmt_dur(125) == "2 min 05 s" and w.fmt_dur(3725) == "1 h 02 min" and w.fmt_dur(None) == "unknown"


def test_nothing_started(w, tmp_path):
    t = w.render(tmp_path, alive=True, gpu="GPU: test")
    assert "Done: 0 of 16" in t and t.count("waiting") == 16 and "not known yet" in t and "Launcher: running" in t


def test_one_running_run(w, tmp_path):
    partial(tmp_path, "A0_dev0_s0", epochs=3, secs=100.0, bad=1)
    t = w.render(tmp_path, alive=True, gpu="GPU: test")
    assert "RUNNING  epoch 3 of at most 30" in t and "Epochs without improvement: 1 of 5" in t and "1 min 40 s" in t
    # worst case: (30 - 3) epochs x 100 s for this run, plus 7 more A0 runs x 30 x 100 s
    assert w.worst_case_left(tmp_path)[0] == pytest.approx((27 + 7 * 30) * 100.0)
    assert w.worst_case_left(tmp_path)[1] == 8  # the 8 InceptionTime runs are unknown


def test_complete_and_unstarted(w, tmp_path):
    for i in range(2):
        complete(tmp_path, f"A0_dev{i}_s0", hours=1.5)
    t = w.render(tmp_path, alive=True, gpu="GPU: test")
    assert "Done: 2 of 16" in t and "GPU time of finished runs: 3.00 h" in t and "AUROC 0.8100" in t
    assert w.worst_case_left(tmp_path)[0] == pytest.approx(6 * 30 * 60.0)


def test_a_run_that_has_no_epoch_yet(w, tmp_path):
    d = tmp_path / "A0_dev0_s0"
    d.mkdir()
    (d / "config.yaml").write_text("x")
    t = w.render(tmp_path, alive=True, gpu="GPU: test")
    assert "no epoch finished yet" in t and "first epoch is not finished" in t


def test_stuck_warning_only_when_the_launcher_is_alive(w, tmp_path):
    partial(tmp_path, "A0_dev0_s0", epochs=3, secs=100.0, age=3600.0)
    assert "may be stuck" in w.render(tmp_path, alive=True, gpu="g")
    t = w.render(tmp_path, alive=False, gpu="g")
    assert "may be stuck" not in t and "NOT RUNNING" in t and "bash scripts/run_p3a.sh" in t


def test_all_done_message(w, tmp_path):
    for m in ("A0", "InceptionTime"):
        for k in ("dev", "random"):
            for f in range(4):
                complete(tmp_path, f"{m}_{k}{f}_s0")
    t = w.render(tmp_path, alive=False, gpu="g")
    assert "Done: 16 of 16" in t and "ALL 16 RUNS ARE COMPLETE" in t and "time left" not in t


def test_it_changes_nothing(w, tmp_path):
    partial(tmp_path, "A0_dev0_s0", epochs=2)
    before = sorted((str(p), p.stat().st_mtime) for p in tmp_path.rglob("*"))
    w.render(tmp_path, alive=True, gpu="g")
    assert w.main(["--once", "--runs-root", str(tmp_path)]) == 0
    assert before == sorted((str(p), p.stat().st_mtime) for p in tmp_path.rglob("*"))


def test_a_broken_checkpoint_does_not_crash(w, tmp_path):
    d = tmp_path / "A0_dev0_s0"
    d.mkdir()
    (d / "config.yaml").write_text("x")
    (d / "last.pt").write_bytes(b"half written")
    assert "RUNNING  no epoch finished yet" in w.render(tmp_path, alive=True, gpu="g")
