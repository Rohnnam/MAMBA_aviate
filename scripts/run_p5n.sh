#!/usr/bin/env bash
# P5.11. Start the six N-CMAPSS runs (F*-N and A0-N, seeds 0, 1, 2) in the background. Run from the repo root:  bash scripts/run_p5n.sh
# The laptop must stay on, plugged in, with the lid open. This script asks the system not to sleep.
# Needs docs/results/P5N_preflight.json (the installer makes it; otherwise:  python -m train.run_p5n --preflight).
# Safe to run again after a stop: complete runs are skipped, a half-done run resumes.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
PY="${FLEETSTATE_PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY="$(command -v python)"
mkdir -p runs/_logs
if pgrep -f "train.run_p5" >/dev/null; then
  echo "STOP: a launcher is already running (the NGAFID launcher and this one share the GPU). See: tail -f runs/_logs/launcher_p5n.log"
  exit 1
fi
if command -v systemd-inhibit >/dev/null 2>&1; then
  INHIBIT=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who=fleetstate --why="P5 N-CMAPSS runs")
else
  echo "note: systemd-inhibit is not found. Turn off sleep in the system settings by hand."
  INHIBIT=()
fi
nohup ${INHIBIT[@]+"${INHIBIT[@]}"} "$PY" -m train.run_p5n >> runs/_logs/launcher_p5n.log 2>&1 &
echo "started (pid $!). Watch it:  tail -f runs/_logs/launcher_p5n.log"
echo "Status:  $PY -m train.run_p5n --status"
