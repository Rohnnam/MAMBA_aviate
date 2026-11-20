#!/usr/bin/env bash
# P10.1. The two final fits (F* and A0, all DEV flights, seed 0; DEC-74). Run from the repo root:
#   bash scripts/run_p10.sh --smoke     first: 64 flights, 1 epoch, both models, in the foreground (checks the real model and data on the GPU; makes no model)
#   bash scripts/run_p10.sh             then: the two real fits in the background (F*, then A0). The laptop must stay on, plugged in, with the lid open.
#   bash scripts/run_p10.sh --status    where the two runs are
# Safe to run again after a stop: a complete run is skipped, a half-done run resumes at its last finished epoch.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
PY="${FLEETSTATE_PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY="$(command -v python)"
case "${1:-}" in
  --smoke)  exec "$PY" -u -m train.train_p10 --smoke --num-workers 2 ;;
  --status) exec "$PY" -m train.train_p10 --status ;;
  "") ;;
  *) echo "usage: bash scripts/run_p10.sh [--smoke | --status]"; exit 1 ;;
esac
mkdir -p runs/_logs
if pgrep -f "train.train_p10" >/dev/null; then
  echo "STOP: the fits are already running. See: tail -f runs/_logs/p10.log"
  exit 1
fi
if command -v systemd-inhibit >/dev/null 2>&1; then
  INHIBIT=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who=fleetstate --why="P10 final fits")
else
  echo "note: systemd-inhibit is not found. Turn off sleep in the system settings by hand."
  INHIBIT=()
fi
nohup ${INHIBIT[@]+"${INHIBIT[@]}"} "$PY" -u -m train.train_p10 --model all --num-workers 2 >> runs/_logs/p10.log 2>&1 &
echo "started (pid $!). Watch it:  tail -f runs/_logs/p10.log"
echo "Status:  bash scripts/run_p10.sh --status"
