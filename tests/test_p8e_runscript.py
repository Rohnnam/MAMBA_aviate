"""P8.15 to P8.18 (DEC-65). scripts/run_p8e.sh: what it checks, the order of what it runs, and when it commits.
The script runs here in a throw-away git repository with a fake python that only writes down what it was called with."""
import os
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_p8e.sh"

FAKE_PY = r"""#!/usr/bin/env bash
echo "CALL $*" >> "$CALLS"
case "$*" in
  "-m audit.p8_prep dtw --fold 1") echo "fake dtw 1"; [ "${FAIL_DTW1:-0}" = "1" ] && exit 1; exit 0 ;;
  "-m audit.p8_prep dtw --fold 2") echo "fake dtw 2"; [ "${FAIL_DTW2:-0}" = "1" ] && exit 1; exit 0 ;;
  "-m audit.p8_prep dtw --fold 3") echo "fake dtw 3"; [ "${FAIL_DTW3:-0}" = "1" ] && exit 1; exit 0 ;;
  "-m audit.run_clean --check-lock") echo "fake guard"; [ "${FAIL_LOCK:-0}" = "1" ] && { echo "STOP: not locked"; exit 2; }; exit 0 ;;
  "-m audit.run_clean --estimate") echo "fake estimate"; exit 0 ;;
  "-m audit.run_clean")
    echo "fake clean audit"
    [ "${FAIL_RUN:-0}" = "1" ] && exit 1
    mkdir -p docs/results; echo "# AU1" > docs/results/AU1.md; echo '{"ok": true}' > docs/results/P8_clean.json; echo "master_index" > docs/results/P8_flight_status.csv
    exit 0 ;;
  *) echo "fake python: unexpected call: $*"; exit 99 ;;
esac
"""

OUTS = ["docs/results/AU1.md", "docs/results/P8_clean.json", "docs/results/P8_flight_status.csv"]


def sh(cmd, cwd, env=None, timeout=60, check=False):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


@pytest.fixture()
def repo(tmp_path):
    d = tmp_path / "repo"
    for f in ("audit/run_clean.py", "audit/p8e_core.py", "audit/p8e_au1.py", "audit/p8e_checks.py", "audit/p8_prep.py", "audit/p8_instances.py",
              "runs/P8_oof/F_dev0.npz", "runs/P8_oof/F_dev1.npz", "runs/P8_oof/F_dev2.npz", "runs/P8_oof/F_dev3.npz", "runs/P8_cache/flight_table_dev.npz", "runs/P8_cache/dtw_dev0.npz",
              "docs/results/P8B_controls.json", "docs/results/P8_oof.json"):
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text("x\n")
    (d / "docs" / "decisions.md").write_text("## DEC-64\n\ntext\n\n## DEC-65\n\ntext\n")
    (d / ".gitignore").write_text("runs/\ndocs/results/\n")  # as in the real repository: the records are added with -f
    (d / "scripts").mkdir(parents=True)
    (d / "scripts" / "run_p8e.sh").write_text(SCRIPT.read_text(encoding="utf-8"))
    fake = tmp_path / "fakepy.sh"
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)
    env = dict(os.environ, PY=str(fake), CALLS=str(tmp_path / "calls.txt"), GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    sh(["git", "init", "-q"], d, env, check=True)
    sh(["git", "add", "-A"], d, env, check=True)
    sh(["git", "commit", "-q", "-m", "base"], d, env, check=True)
    sh(["git", "tag", "lock-P8a"], d, env, check=True)
    return d, env, tmp_path / "calls.txt"


def calls(path):
    return [ln[5:] for ln in Path(path).read_text().splitlines() if ln.startswith("CALL ")] if Path(path).exists() else []


def run(d, env, *args, extra=None):
    return sh(["bash", "scripts/run_p8e.sh", *args], d, dict(env, **(extra or {})), timeout=90)


def head(d, env):
    return sh(["git", "--no-pager", "log", "-1", "--format=%s%n%b"], d, env, check=True).stdout


# ---------------------------------------------------------------------------------------------- the text of the script
def test_syntax_order_and_what_it_never_does():
    t = SCRIPT.read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    i_dtw, i_run, i_add = t.index('audit.p8_prep dtw --fold "$k"'), t.index('"$PY" -m audit.run_clean\n'), t.index("git add -f")
    assert i_dtw < i_run < i_add
    assert "for k in 1 2 3" in t and "--check-lock" in t and "--estimate" in t
    assert '-- "$OUT1" "$OUT2" "$OUT3"' in t and "git commit -q -F -" in t
    for bad in ("git add -A", "git add .", "git push", "reset --hard", " rm ", "git checkout", "git stash"):
        assert bad not in t, bad
    assert "set -uo pipefail" in t and "| grep -q" not in t


# ---------------------------------------------------------------------------------------------- the worker
def test_worker_makes_three_dtw_tables_then_runs_the_audit_then_commits_the_records(repo):
    d, env, cf = repo
    r = run(d, env, "--worker")
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(cf) == ["-m audit.p8_prep dtw --fold 1", "-m audit.p8_prep dtw --fold 2", "-m audit.p8_prep dtw --fold 3", "-m audit.run_clean"]
    files = sh(["git", "show", "--name-only", "--format=", "HEAD"], d, env, check=True).stdout.split()
    assert sorted(files) == sorted(OUTS)
    msg = head(d, env)
    assert msg.startswith("P8.E: clean audit") and "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" in msg and "Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti" in msg
    assert "P8E DONE" in r.stdout


def test_worker_commits_nothing_when_the_audit_fails(repo):
    d, env, cf = repo
    before = sh(["git", "rev-parse", "HEAD"], d, env, check=True).stdout
    r = run(d, env, "--worker", extra={"FAIL_RUN": "1"})
    assert r.returncode == 1 and "STOP" in r.stdout and "Nothing was committed" in r.stdout
    assert sh(["git", "rev-parse", "HEAD"], d, env, check=True).stdout == before


def test_worker_stops_at_a_failed_dtw_table_and_does_not_start_the_audit(repo):
    d, env, cf = repo
    r = run(d, env, "--worker", extra={"FAIL_DTW2": "1"})
    assert r.returncode == 1 and "fold 2" in r.stdout
    assert calls(cf) == ["-m audit.p8_prep dtw --fold 1", "-m audit.p8_prep dtw --fold 2"]


# ---------------------------------------------------------------------------------------------- the foreground
@pytest.mark.parametrize("what", ["tag", "dec", "oof", "dtw0", "controls"])
def test_foreground_stops_when_a_prerequisite_is_missing(repo, what):
    d, env, cf = repo
    if what == "tag":
        sh(["git", "tag", "-d", "lock-P8a"], d, env, check=True)
    elif what == "dec":
        (d / "docs" / "decisions.md").write_text("## DEC-64\n\ntext\n")
    elif what == "oof":
        (d / "runs" / "P8_oof" / "F_dev3.npz").unlink()
    elif what == "dtw0":
        (d / "runs" / "P8_cache" / "dtw_dev0.npz").unlink()
    else:
        (d / "docs" / "results" / "P8B_controls.json").unlink()
    r = run(d, env)
    assert r.returncode == 2 and r.stdout.startswith("STOP:"), r.stdout
    assert calls(cf) == []


def test_foreground_stops_when_the_thresholds_are_not_locked_and_starts_nothing(repo):
    d, env, cf = repo
    r = run(d, env, extra={"FAIL_LOCK": "1"})
    assert r.returncode == 2 and "STOP: the thresholds are not locked" in r.stdout
    assert calls(cf) == ["-m audit.run_clean --check-lock"]
    assert not (d / "runs" / "_logs" / "p8e.pid").exists()


def test_foreground_does_not_run_again_when_the_record_is_committed(repo):
    d, env, cf = repo
    (d / "docs" / "results" / "AU1.md").write_text("# AU1\n")
    sh(["git", "add", "-f", "docs/results/AU1.md"], d, env, check=True)
    sh(["git", "commit", "-q", "-m", "AU1"], d, env, check=True)
    r = run(d, env)
    assert r.returncode == 0 and "already committed" in r.stdout and calls(cf) == []


def test_foreground_checks_the_guard_prints_the_estimate_and_starts_the_worker(repo):
    d, env, cf = repo
    r = run(d, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "fake estimate" in r.stdout and "started in the background" in r.stdout
    log = d / "runs" / "_logs" / "launcher_p8e.log"
    for _ in range(100):
        if log.exists() and "P8E DONE" in log.read_text():
            break
        time.sleep(0.2)
    assert "P8E DONE" in log.read_text()
    assert calls(cf)[:2] == ["-m audit.run_clean --check-lock", "-m audit.run_clean --estimate"] and calls(cf)[-1] == "-m audit.run_clean"
    assert head(d, env).startswith("P8.E: clean audit")
