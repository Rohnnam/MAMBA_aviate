#!/usr/bin/env bash
# P3.10. Start the 16 runs of Table P3-A in the background. Run from the repo root:  bash scripts/run_p3a.sh
# The laptop must stay on, plugged in, with the lid open. This script asks the system not to sleep.
# Safe to run again after a stop: complete runs are skipped, a half-done run resumes.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
PY="${FLEETSTATE_PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY="$(command -v python)"
mkdir -p runs/_logs
if pgrep -f "train.run_table_p3a" >/dev/null; then
  echo "STOP: the launcher is already running. See: tail -f runs/_logs/launcher.log"
  exit 1
fi
if command -v systemd-inhibit >/dev/null 2>&1; then
  INHIBIT=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who=fleetstate --why="P3 training runs")
else
  echo "note: systemd-inhibit is not found. Turn off sleep in the system settings by hand."
  INHIBIT=()
fi
nohup ${INHIBIT[@]+"${INHIBIT[@]}"} "$PY" -m train.run_table_p3a >> runs/_logs/launcher.log 2>&1 &
echo "started (pid $!). Watch it:  tail -f runs/_logs/launcher.log"
echo "Status:  $PY -m train.run_table_p3a --status"
