#!/usr/bin/env bash
# P5. Start the runs of one stage in the background. Run from the repo root:  bash scripts/run_p5.sh 1
# The laptop must stay on, plugged in, with the lid open. This script asks the system not to sleep.
# Optional second argument: batch loading processes, for example  bash scripts/run_p5.sh 4 3  (default 2 since DEC-45: the timing check of 2026-11-08 found 2 the best on this laptop;
# 0 is the setting of every run before that, and gives the same batches).
# Safe to run again after a stop: complete runs are skipped, a half-done run resumes.
set -u
STAGE="${1:?usage: bash scripts/run_p5.sh <stage> [workers]}"
WORKERS="${2:-2}"
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
PY="${FLEETSTATE_PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY="$(command -v python)"
mkdir -p runs/_logs
if pgrep -f "train.run_p5" >/dev/null; then
  echo "STOP: the launcher is already running. See: tail -f runs/_logs/launcher_p5.log"
  exit 1
fi
if command -v systemd-inhibit >/dev/null 2>&1; then
  INHIBIT=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who=fleetstate --why="P5 training runs")
else
  echo "note: systemd-inhibit is not found. Turn off sleep in the system settings by hand."
  INHIBIT=()
fi
nohup ${INHIBIT[@]+"${INHIBIT[@]}"} "$PY" -m train.run_p5 --stage "$STAGE" --num-workers "$WORKERS" >> runs/_logs/launcher_p5.log 2>&1 &
echo "started (pid $!). Watch it:  tail -f runs/_logs/launcher_p5.log"
echo "Status:  $PY -m train.run_p5 --stage $STAGE --status"
