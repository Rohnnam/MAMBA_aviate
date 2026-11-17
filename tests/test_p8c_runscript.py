"""P8.9 (DEC-62). scripts/run_p8c.sh: what it checks, in what order it runs things, that it waits for the control runs, and when it commits.
The script runs here in a throw-away git repository with a fake python that only writes down what it was called with."""
import os
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_p8c.sh"

FAKE_PY = r"""#!/usr/bin/env bash
echo "CALL $*" >> "$CALLS"
case "$*" in
  "-m audit.p8_suite --check") echo "fake pre-flight"; [ "${FAIL_CHECK:-0}" = "1" ] && exit 1; exit 0 ;;
  "-m train.train_p8c --instance "*" --fold 0 --smoke --num-workers 2")
    echo "fake smoke $*"; [ -n "${FAIL_SMOKE:-}" ] && [[ "$*" == *"--instance ${FAIL_SMOKE} "* ]] && exit 1; exit 0 ;;
  "-m audit.p8_prep dtw --fold 0") echo "fake dtw"; [ "${FAIL_DTW:-0}" = "1" ] && exit 1; exit 0 ;;
  "-m train.run_p8c --stage suite --num-workers 2") echo "fake suite"; [ "${FAIL_RUNS:-0}" = "1" ] && exit 1; exit 0 ;;
  "-m audit.p8_instances --num-workers 2")
    mkdir -p docs/results
    echo '{"schema": "p8_instances/1"}' > docs/results/P8_instances.json
    echo '{"schema": "p8c_suite/1", "ok": true}' > docs/results/P8C_suite.json
    echo "fake instances"; [ "${FAIL_INST:-0}" = "1" ] && exit 1; exit 0 ;;
  *) echo "fake python: unexpected call: $*"; exit 99 ;;
esac
"""


def sh(cmd, cwd, env=None, timeout=60, check=False):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


@pytest.fixture()
def repo(tmp_path):
    d = tmp_path / "repo"
    (d / "scripts").mkdir(parents=True)
    (d / "docs").mkdir()
    (d / "runs" / "A1x_d64_m1_lr1e-3_dev0_s0").mkdir(parents=True)
    (d / "runs" / "A1x_d64_m1_lr1e-3_dev0_s0" / "metrics.json").write_text("{}")
    (d / "runs" / "P8_cache").mkdir()
    (d / "runs" / "P8_cache" / "flight_table_dev.npz").write_bytes(b"x")
    for f in ("audit/p8_suite.py", "audit/p8_instances.py", "train/train_p8c.py", "train/run_p8c.py", "audit/p8_plant.py", "audit/p8_prep.py"):
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text("# stand-in\n")
    (d / "docs" / "decisions.md").write_text("## DEC-61\n\ntext\n\n## DEC-62\n\ntext\n")
    (d / ".gitignore").write_text("runs/\ndocs/results/\n")  # as in the real repository: the records are added with -f
    (d / "scripts" / "run_p8c.sh").write_text(SCRIPT.read_text(encoding="utf-8"))
    fake = tmp_path / "fakepy.sh"
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)
    env = dict(os.environ, PY=str(fake), CALLS=str(tmp_path / "calls.txt"), P8C_GPU_JOBS="[n]ever_matches_anything_xyz", P8C_POLL_S="1", P8C_SETTLE_S="1",
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    sh(["git", "init", "-q"], d, env, check=True)
    sh(["git", "add", "-A"], d, env, check=True)
    sh(["git", "commit", "-q", "-m", "base"], d, env, check=True)
    sh(["git", "tag", "lock-P7"], d, env, check=True)
    return d, env, tmp_path / "calls.txt"


def calls(path):
    return [ln[5:] for ln in Path(path).read_text().splitlines() if ln.startswith("CALL ")] if Path(path).exists() else []


def wait_for(path, text, seconds=30):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if path.exists() and text in path.read_text():
            return True
        time.sleep(0.2)
    return False


def worker(d, env, extra_env=None):
    e = dict(env, **(extra_env or {}))
    return sh(["bash", "scripts/run_p8c.sh", "--worker", "2"], d, e, timeout=90)


# ---------------------------------------------------------------------------------------------- the text of the script
def test_syntax_and_the_order_of_the_steps():
    text = SCRIPT.read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    start = text.index('if [ "${1:-}" = "--worker" ]')
    mid = text.index('WORKERS="${1:-2}"')
    bg, fg = text[start:mid], text[mid:]  # the background job, and the foreground part
    steps = [bg.index(k) for k in ("waiting for the GPU", "-m train.train_p8c --instance", "-m audit.p8_prep dtw --fold 0", "-m train.run_p8c --stage suite", "-m audit.p8_instances --num-workers", "git add -f")]
    assert steps == sorted(steps)  # in the background: wait, smoke runs, DTW, the 7 runs, the statistics, the commit
    front = [fg.index(k) for k in ("-m audit.p8_suite --check", "nohup")]
    assert front == sorted(front)  # in the foreground: the pre-flight, then the background job
    import re

    assert re.findall(r'^\s*"\$PY" -m (\S+)', fg, flags=re.M) == ["audit.p8_suite"]  # the only python the foreground starts is the CPU pre-flight
    assert "refs/tags/lock-P7" in text and "'^## DEC-62$'" in text and "git commit -q -F - -- \"$OUT1\" \"$OUT2\"" in text
    assert "for i in F5a F6 F7a" in text and "run_p8b.sh" in text and "p8b.pid" in text and "docs/results/P8_instances.json" in text and "docs/results/P8C_suite.json" in text


# ---------------------------------------------------------------------------------------------- the background job
def test_worker_runs_everything_in_order_and_commits_only_the_two_records(repo):
    d, env, cl = repo
    r = worker(d, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(cl) == ["-m train.train_p8c --instance F5a --fold 0 --smoke --num-workers 2", "-m train.train_p8c --instance F6 --fold 0 --smoke --num-workers 2",
                         "-m train.train_p8c --instance F7a --fold 0 --smoke --num-workers 2", "-m audit.p8_prep dtw --fold 0", "-m train.run_p8c --stage suite --num-workers 2",
                         "-m audit.p8_instances --num-workers 2"]
    assert "P8C DONE" in r.stdout
    files = sh(["git", "--no-pager", "show", "--name-only", "--format=%s%n%b", "HEAD"], d, env, check=True).stdout
    assert files.splitlines()[0].startswith("P8.C: induced-failure suite") and "Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti" in files
    assert sorted(ln for ln in files.splitlines() if ln.startswith("docs/")) == ["docs/results/P8C_suite.json", "docs/results/P8_instances.json"]
    assert sh(["git", "status", "--porcelain", "--untracked-files=no"], d, env, check=True).stdout.strip() == ""


def test_worker_commits_by_path_and_leaves_other_staged_files_alone(repo):
    d, env, cl = repo
    (d / "notes.txt").write_text("mine\n")
    sh(["git", "add", "notes.txt"], d, env, check=True)
    assert worker(d, env).returncode == 0
    assert "notes.txt" not in sh(["git", "show", "--name-only", "--format=", "HEAD"], d, env, check=True).stdout
    assert sh(["git", "diff", "--cached", "--name-only"], d, env, check=True).stdout.split() == ["notes.txt"]


def test_a_failed_smoke_run_stops_before_any_suite_run(repo):
    d, env, cl = repo
    r = worker(d, env, {"FAIL_SMOKE": "F6"})
    assert r.returncode == 1 and "the smoke run of F6 failed" in r.stdout
    assert [c.split()[3] for c in calls(cl) if "train_p8c" in c] == ["F5a", "F6"]
    assert not any("run_p8c" in c or "p8_instances" in c for c in calls(cl))


def test_failed_suite_runs_make_no_record_and_no_commit(repo):
    d, env, cl = repo
    r = worker(d, env, {"FAIL_RUNS": "1"})
    assert r.returncode == 1 and "the suite runs stopped" in r.stdout
    assert not any("p8_instances" in c for c in calls(cl)) and sh(["git", "--no-pager", "log", "--format=%s"], d, env, check=True).stdout.split("\n")[0] == "base"


def test_a_program_that_says_not_ok_is_not_committed(repo):
    d, env, cl = repo
    r = worker(d, env, {"FAIL_INST": "1"})
    assert r.returncode == 1 and "audit.p8_instances says not ok" in r.stdout
    assert (d / "docs/results/P8C_suite.json").is_file()  # written anyway, as DEC-62 (j) says
    assert sh(["git", "--no-pager", "log", "--format=%s"], d, env, check=True).stdout.split("\n")[0] == "base"


def test_a_failed_dtw_table_does_not_stop_the_runs(repo):
    d, env, cl = repo
    r = worker(d, env, {"FAIL_DTW": "1"})
    assert r.returncode == 0 and "WARNING: the DTW table did not finish" in r.stdout and "DTW table of fold 0: FAILED" in r.stdout
    assert any("run_p8c" in c for c in calls(cl))


def test_the_worker_waits_for_the_control_job_and_then_goes_on(repo):
    d, env, cl = repo
    (d / "scripts" / "run_p8b.sh").write_text("#!/usr/bin/env bash\nsleep 4\n")  # stands in for the control-run job: its command line names run_p8b.sh
    ctl = subprocess.Popen(["bash", str(d / "scripts" / "run_p8b.sh"), "--worker", "2"])
    (d / "runs" / "_logs").mkdir(parents=True, exist_ok=True)
    (d / "runs" / "_logs" / "p8b.pid").write_text(str(ctl.pid))
    t0 = time.time()
    r = worker(d, env)
    waited = time.time() - t0
    ctl.wait()
    assert r.returncode == 0 and "waiting: the control-run job of run_p8b.sh" in r.stdout and "the GPU is free" in r.stdout
    assert r.stdout.index("waiting:") < r.stdout.index("the GPU is free") < r.stdout.index("fake smoke") and waited >= 3
    assert len(calls(cl)) == 6


def test_a_stale_pid_file_does_not_make_the_worker_wait(repo):
    d, env, cl = repo
    (d / "runs" / "_logs").mkdir(parents=True, exist_ok=True)
    (d / "runs" / "_logs" / "p8b.pid").write_text("999999")  # no such process
    t0 = time.time()
    assert worker(d, env).returncode == 0 and time.time() - t0 < 20


def test_an_unrelated_process_with_the_pid_in_the_file_is_not_the_control_job(repo):
    d, env, cl = repo
    other = subprocess.Popen(["sleep", "30"])
    try:
        (d / "runs" / "_logs").mkdir(parents=True, exist_ok=True)
        (d / "runs" / "_logs" / "p8b.pid").write_text(str(other.pid))  # a process that does not run run_p8b.sh
        r = worker(d, env)
        assert r.returncode == 0 and "waiting:" not in r.stdout
    finally:
        other.kill()


def test_another_gpu_job_makes_the_worker_wait(repo):
    d, env, cl = repo
    (d / "p8c_marker_job_1f3a.sh").write_text("#!/usr/bin/env bash\nsleep 4\n")
    job = subprocess.Popen(["bash", str(d / "p8c_marker_job_1f3a.sh")])
    time.sleep(0.3)
    r = worker(d, env, {"P8C_GPU_JOBS": "[p]8c_marker_job_1f3a.sh"})
    job.wait()
    assert r.returncode == 0 and "waiting: another P8 or training job" in r.stdout


# ---------------------------------------------------------------------------------------------- the foreground
def front(d, env, extra_env=None):
    return sh(["bash", "scripts/run_p8c.sh", "2"], d, dict(env, **(extra_env or {})), timeout=90)


def test_foreground_stops_on_a_missing_decision_or_tag(repo):
    d, env, cl = repo
    (d / "docs" / "decisions.md").write_text("## DEC-61\n")
    r = front(d, env)
    assert r.returncode == 2 and "DEC-62 is not in docs/decisions.md" in r.stdout and not calls(cl) and not (d / "runs/_logs/p8c.pid").exists()


def test_foreground_stops_when_the_preflight_fails_and_queues_nothing(repo):
    d, env, cl = repo
    r = front(d, env, {"FAIL_CHECK": "1"})
    assert r.returncode == 2 and "the pre-flight failed" in r.stdout and calls(cl) == ["-m audit.p8_suite --check"] and not (d / "runs/_logs/p8c.pid").exists()


def test_foreground_needs_the_f_star_run_and_the_flight_table(repo):
    d, env, cl = repo
    (d / "runs/A1x_d64_m1_lr1e-3_dev0_s0/metrics.json").unlink()
    assert "metrics.json is missing" in front(d, env).stdout
    (d / "runs/A1x_d64_m1_lr1e-3_dev0_s0/metrics.json").write_text("{}")
    (d / "runs/P8_cache/flight_table_dev.npz").unlink()
    assert "flight_table_dev.npz is missing" in front(d, env).stdout and not calls(cl)


def test_foreground_checks_then_queues_the_background_job_which_finishes(repo):
    d, env, cl = repo
    r = front(d, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pre-flight passed" in r.stdout and "the GPU is free. The suite job starts at once." in r.stdout and "started in the background (pid" in r.stdout
    assert "not measured for these runs" in r.stdout and "10 to 14 hours" in r.stdout
    log = d / "runs/_logs/launcher_p8c.log"
    assert wait_for(log, "P8C DONE"), log.read_text() if log.exists() else "no log"
    assert calls(cl)[0] == "-m audit.p8_suite --check" and calls(cl)[-1] == "-m audit.p8_instances --num-workers 2" and len(calls(cl)) == 7
    assert sh(["git", "--no-pager", "log", "--format=%s", "-1"], d, env, check=True).stdout.startswith("P8.C: induced-failure suite")


def test_foreground_says_it_will_wait_when_the_controls_run(repo):
    d, env, cl = repo
    (d / "scripts" / "run_p8b.sh").write_text("#!/usr/bin/env bash\nsleep 3\n")
    ctl = subprocess.Popen(["bash", str(d / "scripts" / "run_p8b.sh"), "--worker", "2"])
    (d / "runs" / "_logs").mkdir(parents=True, exist_ok=True)
    (d / "runs" / "_logs" / "p8b.pid").write_text(str(ctl.pid))
    r = front(d, env)
    assert r.returncode == 0 and "the control-run job of run_p8b.sh" in r.stdout and "will wait until it has finished" in r.stdout
    assert wait_for(d / "runs/_logs/launcher_p8c.log", "P8C DONE")
    ctl.wait()
    log = (d / "runs/_logs/launcher_p8c.log").read_text()
    assert log.index("waiting:") < log.index("the GPU is free")


def test_a_second_start_is_refused_while_the_first_job_lives(repo):
    d, env, cl = repo
    alt = d / "scripts" / "stand_in" / "run_p8c.sh"  # a process whose command line names run_p8c.sh, as the real background job has
    alt.parent.mkdir()
    alt.write_text("#!/usr/bin/env bash\nsleep 10\n")
    job = subprocess.Popen(["bash", str(alt)])
    try:
        (d / "runs" / "_logs").mkdir(parents=True, exist_ok=True)
        (d / "runs" / "_logs" / "p8c.pid").write_text(str(job.pid))
        r = front(d, env)
        assert r.returncode == 2 and "already running or waiting" in r.stdout and not calls(cl)
    finally:
        job.kill()
        job.wait()


def test_nothing_runs_again_when_the_record_is_committed(repo):
    d, env, cl = repo
    (d / "docs/results").mkdir(parents=True)
    (d / "docs/results/P8C_suite.json").write_text("{}")
    sh(["git", "add", "-f", "docs/results/P8C_suite.json"], d, env, check=True)
    sh(["git", "commit", "-q", "-m", "rec"], d, env, check=True)
    r = front(d, env)
    assert r.returncode == 0 and "already committed. Not run again." in r.stdout and not calls(cl)
