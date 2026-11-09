#!/usr/bin/env bash
# P6.10 to P6.13: Table PB1 and Rule C1, the causal check, the variance split (DEC-50, DEC-53). Run from the repository root:  bash scripts/run_p6d.sh
# Order: audit.pb1 (NumPy, needs PB_checks.json with G6.1 and G6.2 passed), then audit.causal and audit.variance (torch, F*-N seed 0, one pass each).
# Log: runs/p6d.log (append). The records are committed (explicit paths, git add -f), also when a number is unwelcome: a result is a result. Nothing is
# re-run to change a result. A step whose records are already committed is not run again (R6). If a step stops, nothing after it is run.
set -uo pipefail
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
mkdir -p runs
LOG=runs/p6d.log
R=docs/results
tracked() { git ls-files --error-unmatch -- "$1" >/dev/null 2>&1; }
commit_records() {
  msg="$1"; shift
  git add -f -- "$@"
  if git diff --cached --quiet; then
    echo "records already committed."
  else
    git commit -q -F - <<MSG
$msg

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
    git --no-pager log --oneline -1
  fi
}

echo "== PB1, PB4, plan of the causal check $(date -Iseconds)" | tee -a "$LOG"
if tracked $R/PB1.json && tracked $R/PB2_plan.json; then
  echo "PB1 and PB4 are already committed. Not run again." | tee -a "$LOG"
else
  "$PY" -m audit.pb1 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || { echo "STOP: audit.pb1 stopped (exit $rc). Nothing was committed. Send me the output above."; exit 1; }
  commit_records "P6.10, P6.13: Table PB1 and Rule C1 run on the nine representations (PB1, PB4, plan of the causal check)" \
    $R/PB1.md $R/PB1.json $R/PB4.md $R/PB4.json $R/PB2_plan.json
fi

echo "== causal check $(date -Iseconds)" | tee -a "$LOG"
if tracked $R/PB2.json; then
  echo "PB2 is already committed. Not run again." | tee -a "$LOG"
else
  "$PY" -m audit.causal 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || { echo "STOP: audit.causal stopped (exit $rc). PB1 and PB4 are committed, PB2 is not. Send me the output above."; exit 1; }
fi

echo "== variance split $(date -Iseconds)" | tee -a "$LOG"
if tracked $R/PB3.json; then
  echo "PB3 is already committed. Not run again." | tee -a "$LOG"
else
  "$PY" -m audit.variance 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || { echo "STOP: audit.variance stopped (exit $rc). PB2 is written but not committed. Send me the output above."; exit 1; }
fi
commit_records "P6.11, P6.12: causal check and variance split run on F*-N seed 0 (PB2, PB3)" $R/PB2.md $R/PB2.json $R/PB3.md $R/PB3.json

verdict="$("$PY" -c "
import json
d = json.load(open('$R/PB4.json'))['rule_c1']
f = lambda r: 'TRUE' if r['c1'] else 'FALSE'
print('Rule C1 ' + f(d['eval']) + ' (3 EVAL units), R6.4b ' + f(d['secondary']) + ' (unit 11)')
")" || { echo "STOP: $R/PB4.json cannot be read."; exit 1; }
echo "== done $(date -Iseconds)" | tee -a "$LOG"
echo
echo "P6D DONE: $verdict. Paste back the whole output above and attach $R/PB1.md, PB2.md, PB3.md and PB4.md. Do not run anything else yet."
