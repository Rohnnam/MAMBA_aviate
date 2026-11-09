#!/usr/bin/env bash
# P7C run (DEC-57). From the repository root:   bash scripts/run_p7c.sh
#   python -m audit.er1: Table ER1 (R7.1) and the plot R7.2. It needs G6.1 / G6.2, G7.1 / G7.2 and G7.3 on record, the 3 F*-N files and the 7 P7 files equal to their hash lists,
#   and it must reproduce PB1.json for F*-N seeds 0 to 2 (1e-5) before any variant is probed. Nothing is written when it stops.
#   Then the three records are committed (git add -f, explicit paths), also when a number is unwelcome: a result is a result.
#   Written: docs/results/ER1.md, docs/results/ER1.json, docs/results/ER1_plot.svg. Log: runs/p7c.log (append).
# If docs/results/ER1.json is already committed, nothing is run again (DEC-57 h). It takes seconds (NumPy probes, 100 LEACE fits).
# Exit code 0: done. 1: audit.er1 stopped. 2: STOP before it started.
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
for f in audit/er1.py audit/erasure.py audit/p7_checks.py audit/pb1.py; do
  [ -f "$f" ] || stop "$f is missing. Install package P7C first."
done
git rev-parse -q --verify refs/tags/lock-P6 >/dev/null || stop "tag lock-P6 is missing."
R=docs/results
tracked() { git ls-files --error-unmatch -- "$1" >/dev/null 2>&1; }
if tracked $R/ER1.json; then
  echo "ER1 is already committed ($R/ER1.json). Not run again."
  exit 0
fi
for f in $R/P7_runs.json $R/P7_checks.json $R/P7_representations.sha256 $R/PB1.json; do
  [ -f "$f" ] || stop "$f is missing. Run the earlier steps first (scripts/run_p7a.sh, scripts/run_p7b.sh)."
done
mkdir -p runs
LOG=runs/p7c.log
echo "== ER1 $(date -Iseconds)" | tee -a "$LOG"
"$PY" -m audit.er1 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "STOP: audit.er1 stopped (exit $rc). Nothing was committed. Send me the output above."; exit 1; }

echo "== record $(date -Iseconds)" | tee -a "$LOG"
git add -f -- $R/ER1.md $R/ER1.json $R/ER1_plot.svg
if git diff --cached --quiet -- $R/ER1.md $R/ER1.json $R/ER1_plot.svg; then
  echo "records already committed."
else
  git commit -q -F - -- $R/ER1.md $R/ER1.json $R/ER1_plot.svg <<MSG || { echo "git commit failed."; exit 2; }
P7.C: Table ER1 and plot R7.2 (DEC-57)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
  git --no-pager log --oneline -1
fi
echo "== done $(date -Iseconds)" | tee -a "$LOG"
echo
echo "P7C DONE. Paste back the whole output above and attach $R/ER1.md and $R/ER1_plot.svg. Do not run anything else yet."
