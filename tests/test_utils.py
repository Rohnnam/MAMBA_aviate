"""Tests for utils/seed.py and utils/runlog.py."""

import json
import random

import numpy as np
import pytest
import torch
import yaml

from utils.runlog import RunLog
from utils.seed import set_seed


def _draw():
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_set_seed_repeats_python_numpy_and_torch():
    set_seed(0)
    first = _draw()
    set_seed(0)
    assert _draw() == first
    set_seed(1)
    assert _draw() != first


@pytest.mark.parametrize("bad", [-1, 2**32, 1.5, "0", True])
def test_set_seed_rejects_bad_values(bad):
    with pytest.raises((TypeError, ValueError)):
        set_seed(bad)


def test_runlog_writes_the_four_files(tmp_path):
    log = RunLog("t1", {"lr": 1e-3, "folds": (0, 1)}, root=tmp_path, repo_root=tmp_path)
    log.write_metrics({"auroc": np.float32(0.5), "n": np.int64(3), "t": torch.tensor(2.0)})
    run_dir = tmp_path / "t1"
    assert sorted(p.name for p in run_dir.iterdir()) == ["commit.txt", "config.yaml", "env.txt", "metrics.json"]
    assert yaml.safe_load((run_dir / "config.yaml").read_text()) == {"lr": 1e-3, "folds": [0, 1]}
    assert json.loads((run_dir / "metrics.json").read_text()) == {"auroc": 0.5, "n": 3, "t": 2.0}
    assert (run_dir / "commit.txt").read_text() == "commit: none\ndirty: unknown\n"
    env = (run_dir / "env.txt").read_text()
    assert "python: " in env and "torch: " in env and "sha256 requirements.lock: missing" in env


def test_runlog_refuses_to_reuse_a_run_id(tmp_path):
    RunLog("t2", {}, root=tmp_path, repo_root=tmp_path)
    with pytest.raises(FileExistsError):
        RunLog("t2", {}, root=tmp_path, repo_root=tmp_path)


def test_runlog_refuses_to_overwrite_metrics(tmp_path):
    log = RunLog("t3", {}, root=tmp_path, repo_root=tmp_path)
    log.write_metrics({"a": 1})
    with pytest.raises(FileExistsError):
        log.write_metrics({"a": 2})


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".hidden", "a b", None])
def test_runlog_rejects_bad_run_ids(tmp_path, bad):
    with pytest.raises(ValueError):
        RunLog(bad, {}, root=tmp_path, repo_root=tmp_path)


def test_runlog_records_the_commit_in_a_git_repo(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "--allow-empty", "-q", "-m", "x")
    log = RunLog("t4", {}, root=tmp_path / "runs", repo_root=tmp_path)
    lines = (log.dir / "commit.txt").read_text().splitlines()
    assert lines[0].startswith("commit: ") and len(lines[0]) == len("commit: ") + 40
    # Run directories (even earlier ones) are not changes. A clean repository reads dirty: false.
    assert lines[1] == "dirty: false"
    log2 = RunLog("t5", {}, root=tmp_path / "runs", repo_root=tmp_path)
    assert (log2.dir / "commit.txt").read_text().splitlines()[1] == "dirty: false"
    # A change outside the runs root makes the repository dirty.
    (tmp_path / "x.txt").write_text("change")
    log3 = RunLog("t6", {}, root=tmp_path / "runs", repo_root=tmp_path)
    assert (log3.dir / "commit.txt").read_text().splitlines()[1] == "dirty: true"
