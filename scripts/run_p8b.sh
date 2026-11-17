#!/usr/bin/env bash
# P8B run: the control models of P8.2 and P8.3 (DEC-61). From the repository root:   bash scripts/run_p8b.sh [workers]
#   foreground (a few minutes), then background (many hours):
#   1. checks, then a smoke run of each variant: 64 TRAIN flights, 64 VAL flights, one epoch, in runs/_p8_smoke/. It tests the whole path with the real model. Not a result.
#   2. (background) the DTW cost table of DEV fold 0, for P8.11. python -m audit.p8_prep dtw --fold 0   (about 14 minutes; skipped when the file exists)
#   3. (background) the 4 control runs: oponly and mononly, DEV folds 0 and 1, seed 0.   python -m train.run_p8 --stage controls
#   4. (background) the record R8.2 and the controls part of G8.5: docs/results/P8B_controls.json. Committed by explicit path only if all 4 runs are complete and check out.
# Optional argument: batch loading processes (default 2, the setting of the P5 runs).
# The laptop must stay on, plugged in, with the lid open. This script asks the system not to sleep when systemd-inhibit exists.
# Safe to run again after a stop: complete runs are skipped, a half-done run resumes at its last finished epoch, the DTW file is not made twice.
# Do not start it while another GPU job runs (for example scripts/run_p8a.sh): wait until that job has finished.
# Watch it:  tail -f runs/_logs/launcher_p8b.log        Status:  python -m train.run_p8 --stage controls --status
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
RECORD=docs/results/P8B_controls.json
mkdir -p runs/_logs

if [ "${1:-}" = "--worker" ]; then
  W="${2:-2}"
  echo "== worker start $(date -Iseconds)"
  echo "== 2. DTW table of DEV fold 0  $(date -Iseconds)"
  if "$PY" -m audit.p8_prep dtw --fold 0; then
    DTW_STATE="ok"
  else
    DTW_STATE="FAILED (the controls go on; run it later by hand:  $PY -m audit.p8_prep dtw --fold 0)"
    echo "WARNING: the DTW table did not finish. $DTW_STATE"
  fi
  echo "== 3. control runs  $(date -Iseconds)"
  "$PY" -m train.run_p8 --stage controls --num-workers "$W"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "STOP: the control runs stopped (exit $rc). No record was made. See the log of the failed run in runs/_logs/. Send me the last 40 lines of that log."
    exit 1
  fi
  echo "== 4. record R8.2 and G8.5 (controls part)  $(date -Iseconds)"
  "$PY" -m audit.p8_controls
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "STOP: the record says not ok (exit $rc). Nothing was committed. Send me the output above and $RECORD."
    exit 1
  fi
  git add -f -- "$RECORD"
  if git diff --cached --quiet -- "$RECORD"; then
    echo "record already committed."
  else
    git commit -q -F - -- "$RECORD" <<MSG || { echo "git commit failed."; exit 2; }
P8.B: control runs of P8.2 and P8.3 (operational-only, monitoring-only), R8.2, G8.5 controls part (DEC-61)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
    git --no-pager log --oneline -1
  fi
  echo "DTW table of fold 0: $DTW_STATE"
  echo "== worker done $(date -Iseconds)"
  echo
  echo "P8B DONE. Paste back the table above and attach $RECORD. Do not run anything else yet."
  exit 0
fi

WORKERS="${1:-2}"
case "$WORKERS" in ''|*[!0-9]*) stop "the argument must be a number of workers, for example: bash scripts/run_p8b.sh 2" ;; esac
for f in train/train_p8.py train/run_p8.py audit/p8_controls.py audit/p8_plant.py audit/p8_prep.py; do
  [ -f "$f" ] || stop "$f is missing. Install package P8B first."
done
git rev-parse -q --verify refs/tags/lock-P7 >/dev/null || stop "tag lock-P7 is missing."
grep -q '^## DEC-61$' docs/decisions.md || stop "DEC-61 is not in docs/decisions.md. Install package P8B first."
if git ls-files --error-unmatch -- "$RECORD" >/dev/null 2>&1; then
  echo "The record $RECORD is already committed. Not run again."
  exit 0
fi
for r in A1x_d64_m1_lr1e-3_dev0_s0 A1x_d64_m1_lr1e-3_dev1_s0; do
  [ -f "runs/$r/metrics.json" ] || stop "runs/$r/metrics.json is missing (the F* run of the same fold)."
done
[ -f runs/P8_cache/flight_table_dev.npz ] || echo "note: runs/P8_cache/flight_table_dev.npz is missing. The DTW step will fail; the controls still run. Run scripts/run_p8a.sh first to make it."
# Is this script's own background job still running? (a file with its process id; the process must still be this script)
PIDF=runs/_logs/p8b.pid
if [ -f "$PIDF" ]; then
  old="$(cat "$PIDF" 2>/dev/null || true)"
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    case "$(tr '\0' ' ' < "/proc/$old/cmdline" 2>/dev/null)" in
      *run_p8b.sh*) stop "the control runs are already running (pid $old). Watch them:  tail -f runs/_logs/launcher_p8b.log" ;;
    esac
  fi
fi
# Another job that uses the GPU (the bracket in [p] keeps pgrep from matching its own command line)
if pgrep -f '[p]ython[0-9.]* -m (audit\.p8_checks|audit\.oof|audit\.p8_prep|train\.train_|train\.run_p)' >/dev/null; then
  stop "another P8 or training job is running (see: pgrep -af 'python -m'). Wait until it has finished, then run this again."
fi

echo "== 1. smoke run of each variant (real model, 64 flights, one epoch)  $(date -Iseconds)"
for v in oponly mononly; do
  "$PY" -m train.train_p8 --variant "$v" --fold 0 --smoke --num-workers "$WORKERS" 2>&1 | tee -a runs/_logs/p8b_smoke.log
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || { echo "STOP: the smoke run of $v failed (exit $rc). No control run was started. Send me the output above."; exit 1; }
done
echo "smoke runs passed."

INH=()
if command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep:idle --who=P8B --why=probe true >/dev/null 2>&1; then
  INH=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who=fleetstate --why="P8B control runs")
else
  echo "note: systemd-inhibit is not usable. Turn off sleep in the system settings by hand."
fi
nohup ${INH[@]+"${INH[@]}"} bash "$ROOT/scripts/run_p8b.sh" --worker "$WORKERS" >> runs/_logs/launcher_p8b.log 2>&1 &
echo "$!" > "$PIDF"
echo "started in the background (pid $!). About 14 minutes of DTW, then 4 runs. Table E1 gives 2.06 +- 0.53 GPU hours per run for this architecture on folds 0 and 1, so expect about 6 to 10 hours in all (not measured for the controls)."
echo "Watch it:  tail -f runs/_logs/launcher_p8b.log"
echo "Status:    $PY -m train.run_p8 --stage controls --status"
