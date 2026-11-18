"""P8.12-P8.13, G8.6, R8.1 (DEC-63). scripts/run_p8d.sh: what it checks, the order of what it runs, and when it commits.
The script runs here in a throw-away git repository with a fake python that only writes down what it was called with."""
import os
import re
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_p8d.sh"

CAL_A = "scripts/calibrate.py --out docs/results/P8_thresholds_aswritten.yaml --record docs/results/P8_calibration_aswritten.json"
CAL_W = "scripts/calibrate.py --grids configs/p8_grids_widened.yaml"

FAKE_PY = r"""#!/usr/bin/env bash
echo "CALL $*" >> "$CALLS"
mkdir -p docs/results configs
case "$*" in
  "scripts/calibrate.py --out docs/results/P8_thresholds_aswritten.yaml --record docs/results/P8_calibration_aswritten.json")
    echo "fake calibration 1"; echo "a" > docs/results/P8_thresholds_aswritten.yaml; echo '{"a": 1}' > docs/results/P8_calibration_aswritten.json
    [ "${FAIL_CAL1:-0}" = "1" ] && exit 1; exit 0 ;;
  "scripts/calibrate.py --grids configs/p8_grids_widened.yaml")
    echo "fake calibration 2"; echo "w" > configs/audit_thresholds.yaml; echo '{"w": 1}' > docs/results/P8_calibration.json
    [ "${FAIL_CAL2:-0}" = "1" ] && exit 1; exit 0 ;;
  "scripts/calibrate.py --grids configs/p8_grids_widened.yaml --check") echo "fake G8.6 widened"; [ "${FAIL_CHECKW:-0}" = "1" ] && exit 1; exit 0 ;;
  "scripts/calibrate.py --out docs/results/P8_thresholds_aswritten.yaml --record docs/results/P8_calibration_aswritten.json --check")
    echo "fake G8.6 as written"; [ "${FAIL_CHECKA:-0}" = "1" ] && exit 1; exit 0 ;;
  "-m audit.p8_manifest") echo "fake manifest"; echo "h  runs/x/best.pt" > docs/results/P8a_weights.sha256; [ "${FAIL_MANIFEST:-0}" = "1" ] && exit 1; exit 0 ;;
  "-m audit.p8_r81")
    echo '{"schema": "p8_r81/1"}' > docs/results/R8_1.json; echo "# R8.1. fake" > docs/results/R8_1.md; echo "fake r81"
    [ "${FAIL_R81:-0}" = "1" ] && exit 1; exit 0 ;;
  *) echo "fake python: unexpected call: $*"; exit 99 ;;
esac
"""

OUTS = ["configs/audit_thresholds.yaml", "configs/p8_grids_widened.yaml", "docs/results/P8_calibration.json", "docs/results/P8_calibration_aswritten.json",
        "docs/results/P8_thresholds_aswritten.yaml", "docs/results/R8_1.json", "docs/results/R8_1.md", "docs/results/P8a_weights.sha256"]


def sh(cmd, cwd, env=None, timeout=60, check=False):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


@pytest.fixture()
def repo(tmp_path):
    d = tmp_path / "repo"
    for f in ("scripts/calibrate.py", "audit/p8_r81.py", "audit/p8_manifest.py", "configs/p8_grids_widened.yaml"):
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text("# stand-in\n")
    (d / "docs" / "results").mkdir(parents=True)
    (d / "docs" / "decisions.md").write_text("## DEC-62\n\ntext\n\n## DEC-63\n\ntext\n")
    for f in ("P8_instances.json", "P8C_suite.json", "P8B_controls.json", "P8_oof.json"):
        (d / "docs" / "results" / f).write_text("{}")
    (d / ".gitignore").write_text("runs/\ndocs/results/\n")  # as in the real repository: the records are added with -f
    (d / "scripts" / "run_p8d.sh").write_text(SCRIPT.read_text(encoding="utf-8"))
    fake = tmp_path / "fakepy.sh"
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)
    env = dict(os.environ, PY=str(fake), CALLS=str(tmp_path / "calls.txt"), GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    sh(["git", "init", "-q"], d, env, check=True)
    sh(["git", "add", "-A"], d, env, check=True)
    sh(["git", "add", "-f", "docs/results"], d, env, check=True)
    sh(["git", "commit", "-q", "-m", "base"], d, env, check=True)
    sh(["git", "tag", "lock-P7"], d, env, check=True)
    return d, env, tmp_path / "calls.txt"


def calls(path):
    return [ln[5:] for ln in Path(path).read_text().splitlines() if ln.startswith("CALL ")] if Path(path).exists() else []


def run(d, env, extra=None):
    return sh(["bash", "scripts/run_p8d.sh"], d, dict(env, **(extra or {})), timeout=90)


# ---------------------------------------------------------------------------------------------- the text of the script
def test_syntax_order_and_what_it_never_does():
    text = SCRIPT.read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    steps = [text.index(k) for k in ('"$PY" scripts/calibrate.py --out docs/results/P8_thresholds_aswritten.yaml --record docs/results/P8_calibration_aswritten.json || stop',
                                     '"$PY" scripts/calibrate.py --grids configs/p8_grids_widened.yaml || stop', "--check || stop", '"$PY" -m audit.p8_manifest', '"$PY" -m audit.p8_r81', "git add -f")]
    assert steps == sorted(steps)  # calibration 1, calibration 2, the checks, the manifest, R8.1, the commit
    assert "nohup" not in text and "systemd-inhibit" not in text and "cuda" not in text.lower() and "train" not in text.replace("train/", "")  # CPU only, nothing in the background
    assert re.findall(r'^\s*"\$PY" (\S+(?: \S+)?)', text, flags=re.M) == ["scripts/calibrate.py --out", "scripts/calibrate.py --grids", "scripts/calibrate.py --grids", "scripts/calibrate.py --out",
                                                                          "-m audit.p8_manifest", "-m audit.p8_r81"]
    assert "refs/tags/lock-P7" in text and "'^## DEC-63$'" in text and "git commit -q -F - -- $OUTS" in text and "P8.D: calibration" in text
    assert "Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti" in text and "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" in text
    m = re.search(r'^OUTS="([^"]+)"', text, flags=re.M)
    assert sorted(m.group(1).split()) == sorted(OUTS)
    assert "git tag" not in text and "lock-P8a" not in text.replace("tag lock-P7", "").replace("P8a", "")  # this script does not lock


# ---------------------------------------------------------------------------------------------- the run
def test_runs_everything_in_order_and_commits_exactly_the_eight_files(repo):
    d, env, cl = repo
    r = run(d, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(cl) == [CAL_A, CAL_W, CAL_W + " --check", CAL_A + " --check", "-m audit.p8_manifest", "-m audit.p8_r81"]
    assert "# R8.1. fake" in r.stdout and "P8D DONE" in r.stdout and "Do not lock yet" in r.stdout
    files = sh(["git", "--no-pager", "show", "--name-only", "--format=%s%n%b", "HEAD"], d, env, check=True).stdout
    lines = files.splitlines()
    assert lines[0].startswith("P8.D: calibration of the audit thresholds") and "Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti" in files
    assert "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" in files
    # the grids file was committed by the installer (here: by the base commit), so it is in the path list but not in the commit
    assert sorted(ln for ln in lines if ln.startswith(("docs/", "configs/"))) == sorted(set(OUTS) - {"configs/p8_grids_widened.yaml"})
    assert sh(["git", "status", "--porcelain", "--untracked-files=no"], d, env, check=True).stdout.strip() == ""
    assert sh(["git", "tag", "-l", "lock-P8a"], d, env, check=True).stdout.strip() == ""  # it does not lock


def test_it_commits_by_path_and_leaves_other_staged_files_alone(repo):
    d, env, cl = repo
    (d / "notes.txt").write_text("mine\n")
    sh(["git", "add", "notes.txt"], d, env, check=True)
    assert run(d, env).returncode == 0
    assert "notes.txt" not in sh(["git", "show", "--name-only", "--format=", "HEAD"], d, env, check=True).stdout
    assert "notes.txt" in sh(["git", "diff", "--cached", "--name-only"], d, env, check=True).stdout


def test_a_second_run_after_the_commit_does_nothing(repo):
    d, env, cl = repo
    assert run(d, env).returncode == 0
    n = len(calls(cl))
    head = sh(["git", "rev-parse", "HEAD"], d, env, check=True).stdout
    r = run(d, env)
    assert r.returncode == 0 and "already committed" in r.stdout and len(calls(cl)) == n
    assert sh(["git", "rev-parse", "HEAD"], d, env, check=True).stdout == head


# ---------------------------------------------------------------------------------------------- checks before anything runs
@pytest.mark.parametrize("what, msg", [
    ("scripts/calibrate.py", "scripts/calibrate.py is missing"), ("audit/p8_r81.py", "audit/p8_r81.py is missing"), ("audit/p8_manifest.py", "audit/p8_manifest.py is missing"),
    ("configs/p8_grids_widened.yaml", "configs/p8_grids_widened.yaml is missing"),
    ("docs/results/P8_instances.json", "docs/results/P8_instances.json is missing"), ("docs/results/P8C_suite.json", "docs/results/P8C_suite.json is missing"),
    ("docs/results/P8B_controls.json", "docs/results/P8B_controls.json is missing"), ("docs/results/P8_oof.json", "docs/results/P8_oof.json is missing")])
def test_a_missing_input_is_a_stop_and_nothing_runs(repo, what, msg):
    d, env, cl = repo
    (d / what).unlink()
    r = run(d, env)
    assert r.returncode == 2 and "STOP:" in r.stdout and msg in r.stdout and calls(cl) == []


def test_dec63_must_be_in_the_decisions_file(repo):
    d, env, cl = repo
    (d / "docs" / "decisions.md").write_text("## DEC-62\n\ntext\n")
    r = run(d, env)
    assert r.returncode == 2 and "DEC-63 is not in docs/decisions.md" in r.stdout and calls(cl) == []


def test_the_lock_tag_of_p7_is_required(repo):
    d, env, cl = repo
    sh(["git", "tag", "-d", "lock-P7"], d, env, check=True)
    r = run(d, env)
    assert r.returncode == 2 and "tag lock-P7 is missing" in r.stdout and calls(cl) == []


def test_the_instances_record_must_be_committed(repo):
    d, env, cl = repo
    sh(["git", "rm", "-q", "--cached", "docs/results/P8_instances.json"], d, env, check=True)
    sh(["git", "commit", "-q", "-m", "x"], d, env, check=True)
    r = run(d, env)
    assert r.returncode == 2 and "P8_instances.json is not committed" in r.stdout and calls(cl) == []


def test_outside_a_git_repository_it_stops(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    r = subprocess.run(["bash", str(SCRIPT)], cwd=d, capture_output=True, text=True, env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(tmp_path)))
    assert r.returncode == 2 and "this is not a git repository" in r.stdout


# ---------------------------------------------------------------------------------------------- a failure stops everything after it, and commits nothing
@pytest.mark.parametrize("flag, last_call, msg", [
    ("FAIL_CAL1", CAL_A, "calibration 1 failed"), ("FAIL_CAL2", CAL_W, "calibration 2 failed"), ("FAIL_CHECKW", CAL_W + " --check", "G8.6 FAILED for the widened calibration"),
    ("FAIL_CHECKA", CAL_A + " --check", "the check of calibration 1 FAILED"), ("FAIL_MANIFEST", "-m audit.p8_manifest", "the weights manifest failed"), ("FAIL_R81", "-m audit.p8_r81", "R8.1 failed")])
def test_a_failing_step_stops_the_run_and_nothing_is_committed(repo, flag, last_call, msg):
    d, env, cl = repo
    head = sh(["git", "rev-parse", "HEAD"], d, env, check=True).stdout
    r = run(d, env, {flag: "1"})
    assert r.returncode == 2 and "STOP:" in r.stdout and msg in r.stdout and "Nothing was committed" in r.stdout
    assert calls(cl)[-1] == last_call
    assert sh(["git", "rev-parse", "HEAD"], d, env, check=True).stdout == head
    assert sh(["git", "diff", "--cached", "--name-only"], d, env, check=True).stdout.strip() == ""


def test_a_missing_output_file_is_a_stop(repo, tmp_path):
    d, env, cl = repo
    fake = tmp_path / "fake2.sh"
    fake.write_text(FAKE_PY.replace('echo "# R8.1. fake" > docs/results/R8_1.md; ', ""))
    fake.chmod(0o755)
    r = run(d, dict(env, PY=str(fake)))
    assert r.returncode == 2 and "docs/results/R8_1.md was not made" in r.stdout
    assert sh(["git", "diff", "--cached", "--name-only"], d, env, check=True).stdout.strip() == ""
