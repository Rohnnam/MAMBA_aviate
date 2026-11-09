#!/usr/bin/env bash
# P6.3 and P6.4: extract the representations of the nine models (DEC-50 d, DEC-51). Run from the repository root:  bash scripts/run_p6b.sh
# A model whose file exists is skipped. Log: runs/p6b_extract.log (append). When all nine files exist, the two record files are committed (explicit paths).
set -uo pipefail
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
mkdir -p runs
echo "== extract $(date -Iseconds)" | tee -a runs/p6b_extract.log
"$PY" -m audit.extract 2>&1 | tee -a runs/p6b_extract.log
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "STOP: audit.extract failed (exit $rc). Nothing was committed. Send me the output above."; exit 1; }
n="$(wc -l < docs/results/P6_representations.sha256)"
[ "$n" -eq 9 ] || { echo "STOP: the manifest lists $n files, expected 9. Nothing was committed."; exit 1; }
sha256sum -c docs/results/P6_representations.sha256 >/dev/null || { echo "STOP: a representation file differs from the manifest."; exit 1; }
git add -f -- docs/results/PB0.md docs/results/P6_representations.sha256
if git diff --cached --quiet; then
  echo "records already committed."
else
  git commit -q -F - <<MSG
P6.3-P6.4: representations of the nine models extracted (PB0 records, SHA-256 manifest)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
  git --no-pager log --oneline -1
fi
echo "== done $(date -Iseconds)" | tee -a runs/p6b_extract.log
echo
echo "EXTRACTION DONE. Paste back the whole output above and the file docs/results/PB0.md."
