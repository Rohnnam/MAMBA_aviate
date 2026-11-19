#!/usr/bin/env bash
# P8E run: the clean audit of the F* out-of-fold data and Table AU1 (P8.15 to P8.18, G8.7, R8.3; DEC-65).
# From the repository root:   bash scripts/run_p8e.sh
#   foreground (seconds, CPU only): checks, the guard of G8.7 on this repository (python -m audit.run_clean --check-lock), the time estimate, then the background job is started.
#   background (hours; the long part is the integrated gradients of the 9156 DEV flights):
#   1. the DTW tables of DEV folds 1, 2 and 3 if they are missing (python -m audit.p8_prep dtw --fold k; about 7 to 14 minutes each; fold 0 exists).
#   2. python -m audit.run_clean   -> docs/results/AU1.md, docs/results/P8_clean.json, docs/results/P8_flight_status.csv.
#      The integrated gradients are cached per fold in runs/P8_cache/clean_m_dev<k>.npz.
#   3. if the program says ok (exit 0), the three records are committed by explicit path. Otherwise nothing is committed.
# The laptop must stay on, plugged in, with the lid open. This script asks the system not to sleep when systemd-inhibit exists.
# Safe to run again after a stop: the DTW tables and the integrated-gradient caches are kept, and a cache of other weights stops the run.
# Watch it:  tail -f runs/_logs/launcher_p8e.log
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
OUT1=docs/results/AU1.md
OUT2=docs/results/P8_clean.json
OUT3=docs/results/P8_flight_status.csv
PIDF=runs/_logs/p8e.pid
GPU_JOBS="${P8E_GPU_JOBS:-[p]ython[0-9.]* -m (audit\.p8_checks|audit\.oof|audit\.p8_controls|audit\.p8_instances|train\.train_|train\.run_p)}"
mkdir -p runs/_logs

if [ "${1:-}" = "--worker" ]; then
  echo "== worker start $(date -Iseconds)"
  for k in 1 2 3; do
    echo "== 1. DTW table of DEV fold $k  $(date -Iseconds)"
    if ! "$PY" -m audit.p8_prep dtw --fold "$k"; then
      echo "STOP: the DTW table of fold $k did not finish. Nothing was committed. Rerun:  bash scripts/run_p8e.sh   (finished tables are kept). Send me the last 40 lines of runs/_logs/launcher_p8e.log."
      exit 1
    fi
  done
  echo "== 2. clean audit  $(date -Iseconds)"
  "$PY" -m audit.run_clean
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "STOP: audit.run_clean says exit $rc. Nothing was committed. Send me the last 60 lines of runs/_logs/launcher_p8e.log."
    exit 1
  fi
  echo "== 3. commit  $(date -Iseconds)"
  git add -f -- "$OUT1" "$OUT2" "$OUT3"
  if git diff --cached --quiet -- "$OUT1" "$OUT2" "$OUT3"; then
    echo "records already committed."
  else
    git commit -q -F - -- "$OUT1" "$OUT2" "$OUT3" <<MSG || { echo "git commit failed."; exit 2; }
P8.E: clean audit of the F* out-of-fold data, per fold and pooled, status of each DEV flight, Table AU1 (DEC-65)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
    git --no-pager log --oneline -1
  fi
  echo "== worker done $(date -Iseconds)"
  echo
  echo "P8E DONE. Paste back the table above and attach $OUT1. Do not run anything else yet."
  exit 0
fi

for f in audit/run_clean.py audit/p8e_core.py audit/p8e_au1.py audit/p8e_checks.py audit/p8_prep.py audit/p8_instances.py; do
  [ -f "$f" ] || stop "$f is missing. Install package P8E first."
done
git rev-parse -q --verify refs/tags/lock-P8a >/dev/null || stop "tag lock-P8a is missing."
grep -q '^## DEC-65$' docs/decisions.md || stop "DEC-65 is not in docs/decisions.md. Install package P8E first."
if git ls-files --error-unmatch -- "$OUT1" >/dev/null 2>&1; then
  echo "The record $OUT1 is already committed. Not run again (R7)."
  exit 0
fi
for f in runs/P8_oof/F_dev0.npz runs/P8_oof/F_dev1.npz runs/P8_oof/F_dev2.npz runs/P8_oof/F_dev3.npz runs/P8_cache/flight_table_dev.npz runs/P8_cache/dtw_dev0.npz docs/results/P8B_controls.json docs/results/P8_oof.json; do
  [ -f "$f" ] || stop "$f is missing."
done
if [ -f "$PIDF" ]; then
  old="$(cat "$PIDF" 2>/dev/null || true)"
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    case "$(tr '\0' ' ' < "/proc/$old/cmdline" 2>/dev/null)" in
      *run_p8e.sh*) stop "the clean-audit job is already running (pid $old). Watch it:  tail -f runs/_logs/launcher_p8e.log" ;;
    esac
  fi
fi
if pgrep -f "$GPU_JOBS" >/dev/null; then stop "another P8 or training job is running. Wait until it has finished."; fi

echo "== 1. the guard (G8.7) on this repository  $(date -Iseconds)"
"$PY" -m audit.run_clean --check-lock || stop "the thresholds are not locked (see the line above). Nothing was started."
echo "== 2. time estimate"
"$PY" -m audit.run_clean --estimate
echo "== 3. the background job"
INH=()
if command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep:idle --who=P8E --why=probe true >/dev/null 2>&1; then
  INH=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who=fleetstate --why="P8E clean audit")
else
  echo "note: systemd-inhibit is not usable. Turn off sleep in the system settings by hand."
fi
nohup ${INH[@]+"${INH[@]}"} bash "$ROOT/scripts/run_p8e.sh" --worker >> runs/_logs/launcher_p8e.log 2>&1 &
echo "$!" > "$PIDF"
echo "started in the background (pid $!)."
echo "Watch it:  tail -f runs/_logs/launcher_p8e.log"
