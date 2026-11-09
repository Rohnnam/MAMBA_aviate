#!/usr/bin/env bash
# P6.7, P6.9: the W summaries from the raw file, the targets, G6.2 and G6.1 (DEC-50, DEC-52). Run from the repository root:  bash scripts/run_p6c.sh
# No model output and no representation is read. Log: runs/p6c_checks.log (append). The three record files are committed (explicit paths), also when a check FAILS:
# a failed check is a result. If a check fails, P6 stops and nothing is redrawn or tuned.
set -uo pipefail
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
mkdir -p runs
LOG=runs/p6c_checks.log
echo "== W summaries from the raw file $(date -Iseconds)" | tee -a "$LOG"
"$PY" scripts/build_p6_wsummaries.py 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "STOP: scripts/build_p6_wsummaries.py failed (exit $rc). Nothing was committed. Send me the output above."; exit 1; }

echo "== targets, G6.2, G6.1 $(date -Iseconds)" | tee -a "$LOG"
"$PY" -m audit.synthetic 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -le 1 ] || { echo "STOP: audit.synthetic stopped (exit $rc). Nothing was committed. Send me the output above."; exit 1; }
verdict="$("$PY" -c "
import json
d = json.load(open('docs/results/PB_checks.json'))
f = lambda b: 'PASS' if b else 'FAIL'
print('G6.2 ' + f(d['g62']['pass']) + ', G6.1 ' + f(d['g61']['pass']))
")" || { echo "STOP: docs/results/PB_checks.json cannot be read."; exit 1; }
echo "== $verdict"

git add -f -- docs/results/PB_checks.md docs/results/PB_checks.json docs/results/P6_inputs.sha256
if git diff --cached --quiet; then
  echo "records already committed."
else
  git commit -q -F - <<MSG
P6.7-P6.9: W summaries, targets, synthetic checks run: $verdict (PB_checks records, P6_inputs manifest)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
  git --no-pager log --oneline -1
fi
echo "== done $(date -Iseconds)" | tee -a "$LOG"
echo
if [ "$rc" -eq 0 ]; then
  echo "CHECKS DONE: $verdict. Paste back the whole output above and the file docs/results/PB_checks.md. Do not run anything else yet."
else
  echo "CHECKS DONE: $verdict. A CHECK FAILED, so P6 stops here. Paste back the whole output above and docs/results/PB_checks.md. Do not run anything else."
fi
