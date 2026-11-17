#!/usr/bin/env bash
# P8C run: the 7 runs of the induced-failure suite, the removal tests and the statistics of the instances (P8.9 to P8.11, G8.5; DEC-62).
# From the repository root:   bash scripts/run_p8c.sh [workers]
#   foreground (about a minute, CPU only):
#   1. checks, then  python -m audit.p8_suite --check  (builds every instance from the real data and verifies it; no model, no GPU).
#   2. the background job is started. It QUEUES: it waits until the control runs of scripts/run_p8b.sh (and any other P8 or training job) have finished,
#      so it is safe to start while the control runs are still going. Nothing in the foreground uses the GPU.
#   background (many hours):
#   3. waits for the GPU (log line every 30 minutes).
#   4. smoke run of F5a, F6 and F7a: 64 TRAIN flights, 64 VAL flights, one epoch, in runs/_p8_smoke/. It tests the whole path with the real model. Not a result.
#   5. the DTW table of DEV fold 0 if it is not there (python -m audit.p8_prep dtw --fold 0; the control job makes it; about 14 minutes).
#   6. the 7 suite runs: python -m train.run_p8c --stage suite   (F5a, F5b, F5c, F6, F7a, F7b, F7c; fold 0, seed 0)
#   7. the removal tests, the statistics and the integrated gradients: python -m audit.p8_instances
#      -> docs/results/P8_instances.json and docs/results/P8C_suite.json. Committed by explicit path only if the program says ok (exit 0).
# Optional argument: batch loading processes (default 2).
# The laptop must stay on, plugged in, with the lid open. This script asks the system not to sleep when systemd-inhibit exists.
# Safe to run again after a stop: complete runs are skipped, a half-done run resumes at its last finished epoch, the forward passes and the integrated gradients are cached per weights file.
# Watch it:  tail -f runs/_logs/launcher_p8c.log        Status:  python -m train.run_p8c --stage suite --status
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
OUT1=docs/results/P8_instances.json
OUT2=docs/results/P8C_suite.json
PIDF=runs/_logs/p8c.pid
PIDF_CONTROLS=runs/_logs/p8b.pid
# The three settings below can be changed by environment variables. The tests of the script use that; there is no reason to set them by hand.
GPU_JOBS="${P8C_GPU_JOBS:-[p]ython[0-9.]* -m (audit\.p8_checks|audit\.oof|audit\.p8_prep|audit\.p8_controls|audit\.p8_instances|train\.train_|train\.run_p)}"
POLL_S="${P8C_POLL_S:-60}"       # seconds between two looks at the GPU while waiting
SETTLE_S="${P8C_SETTLE_S:-20}"   # seconds to wait after it looks free, then look once more
mkdir -p runs/_logs

# Is the GPU busy? Prints what is running and returns 0 if it is.
busy() {
  local old
  if [ -f "$PIDF_CONTROLS" ]; then
    old="$(cat "$PIDF_CONTROLS" 2>/dev/null || true)"
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
      case "$(tr '\0' ' ' < "/proc/$old/cmdline" 2>/dev/null)" in
        *run_p8b.sh*) echo "the control-run job of run_p8b.sh (pid $old)"; return 0 ;;
      esac
    fi
  fi
  if pgrep -f "$GPU_JOBS" >/dev/null; then echo "another P8 or training job"; return 0; fi
  return 1
}

if [ "${1:-}" = "--worker" ]; then
  W="${2:-2}"
  echo "== worker start $(date -Iseconds)"
  echo "== 3. waiting for the GPU  $(date -Iseconds)"
  n=0
  while true; do
    if what="$(busy)"; then
      [ $((n % 30)) -eq 0 ] && echo "  waiting: $what is running  ($(date -Iseconds))"
      n=$((n + 1))
      sleep "$POLL_S"
      continue
    fi
    sleep "$SETTLE_S"   # a job that is between two of its steps shows up again within this time
    busy >/dev/null || break
  done
  echo "  the GPU is free  $(date -Iseconds)"
  echo "== 4. smoke runs (F5a, F6, F7a)  $(date -Iseconds)"
  for i in F5a F6 F7a; do
    "$PY" -m train.train_p8c --instance "$i" --fold 0 --smoke --num-workers "$W" 2>&1 | tee -a runs/_logs/p8c_smoke.log
    rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
      echo "STOP: the smoke run of $i failed (exit $rc). No suite run was started. Send me the last 40 lines of runs/_logs/p8c_smoke.log."
      exit 1
    fi
  done
  echo "smoke runs passed."
  echo "== 5. DTW table of DEV fold 0  $(date -Iseconds)"
  if "$PY" -m audit.p8_prep dtw --fold 0; then
    DTW_STATE="ok"
  else
    DTW_STATE="FAILED (the runs go on; make it later by hand:  $PY -m audit.p8_prep dtw --fold 0, then  $PY -m audit.p8_instances)"
    echo "WARNING: the DTW table did not finish. $DTW_STATE"
  fi
  echo "== 6. suite runs  $(date -Iseconds)"
  "$PY" -m train.run_p8c --stage suite --num-workers "$W"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "STOP: the suite runs stopped (exit $rc). No record was made. See the log of the failed run in runs/_logs/. Send me the last 40 lines of that log."
    exit 1
  fi
  echo "== 7. removal tests, statistics, integrated gradients  $(date -Iseconds)"
  "$PY" -m audit.p8_instances --num-workers "$W"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "STOP: audit.p8_instances says not ok (exit $rc). Nothing was committed. Send me the output above and $OUT2 (it is written even then)."
    exit 1
  fi
  git add -f -- "$OUT1" "$OUT2"
  if git diff --cached --quiet -- "$OUT1" "$OUT2"; then
    echo "records already committed."
  else
    git commit -q -F - -- "$OUT1" "$OUT2" <<MSG || { echo "git commit failed."; exit 2; }
P8.C: induced-failure suite F5a-c, F6, F7a-c: removal tests, instance statistics, G8.5 suite part (DEC-62)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
    git --no-pager log --oneline -1
  fi
  echo "DTW table of fold 0: $DTW_STATE"
  echo "== worker done $(date -Iseconds)"
  echo
  echo "P8C DONE. Paste back the table above and attach $OUT1 and $OUT2. Do not run anything else yet."
  exit 0
fi

WORKERS="${1:-2}"
case "$WORKERS" in ''|*[!0-9]*) stop "the argument must be a number of workers, for example: bash scripts/run_p8c.sh 2" ;; esac
for f in audit/p8_suite.py audit/p8_instances.py train/train_p8c.py train/run_p8c.py audit/p8_plant.py audit/p8_prep.py; do
  [ -f "$f" ] || stop "$f is missing. Install package P8C first."
done
git rev-parse -q --verify refs/tags/lock-P7 >/dev/null || stop "tag lock-P7 is missing."
grep -q '^## DEC-62$' docs/decisions.md || stop "DEC-62 is not in docs/decisions.md. Install package P8C first."
if git ls-files --error-unmatch -- "$OUT2" >/dev/null 2>&1; then
  echo "The record $OUT2 is already committed. Not run again."
  exit 0
fi
[ -f runs/A1x_d64_m1_lr1e-3_dev0_s0/metrics.json ] || stop "runs/A1x_d64_m1_lr1e-3_dev0_s0/metrics.json is missing (the F* run of DEV fold 0, the F8 line)."
[ -f runs/P8_cache/flight_table_dev.npz ] || stop "runs/P8_cache/flight_table_dev.npz is missing. Run scripts/run_p8a.sh first to make it."
# Is this script's own background job still running? (a file with its process id; the process must still be this script)
if [ -f "$PIDF" ]; then
  old="$(cat "$PIDF" 2>/dev/null || true)"
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    case "$(tr '\0' ' ' < "/proc/$old/cmdline" 2>/dev/null)" in
      *run_p8c.sh*) stop "the suite job is already running or waiting (pid $old). Watch it:  tail -f runs/_logs/launcher_p8c.log" ;;
    esac
  fi
fi

echo "== 1. pre-flight on the real data (CPU only, no model)  $(date -Iseconds)"
"$PY" -m audit.p8_suite --check 2>&1 | tee runs/_logs/p8c_check.log
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || stop "the pre-flight failed (exit $rc). Nothing was queued. Send me the output above."
echo "pre-flight passed."

echo "== 2. the background job"
if what="$(busy)"; then
  echo "$what is running. The suite job will wait until it has finished, then start by itself."
else
  echo "the GPU is free. The suite job starts at once."
fi
INH=()
if command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep:idle --who=P8C --why=probe true >/dev/null 2>&1; then
  INH=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who=fleetstate --why="P8C suite runs")
else
  echo "note: systemd-inhibit is not usable. Turn off sleep in the system settings by hand."
fi
nohup ${INH[@]+"${INH[@]}"} bash "$ROOT/scripts/run_p8c.sh" --worker "$WORKERS" >> runs/_logs/launcher_p8c.log 2>&1 &
echo "$!" > "$PIDF"
echo "started in the background (pid $!)."
echo "Estimate, not measured for these runs: Table E1 gives 2.06 +- 0.53 GPU hours per run for this architecture on folds 0 and 1, so about 10 to 14 hours for the 7 runs, plus up to about 2 hours of integrated gradients."
echo "Watch it:  tail -f runs/_logs/launcher_p8c.log"
echo "Status:    $PY -m train.run_p8c --stage suite --status"
