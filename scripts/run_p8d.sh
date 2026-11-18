#!/usr/bin/env bash
# P8D run: the calibration of the audit thresholds (P8.12, P8.13), G8.6, R8.1 and the weights manifest of P8a (DEC-63). From the repository root:   bash scripts/run_p8d.sh
# CPU only, no model, a few seconds to a minute (an estimate). It does not start anything in the background and does not use the GPU.
#   1. checks (DEC-63 is in docs/decisions.md, the records of P8A, P8B and P8C are there).
#   2. calibration 1, as written (the grids of the PLAN, 324 combinations):  scripts/calibrate.py --out docs/results/P8_thresholds_aswritten.yaml --record docs/results/P8_calibration_aswritten.json
#   3. calibration 2, widened grids (DEC-63, 5616 combinations):             scripts/calibrate.py --grids configs/p8_grids_widened.yaml   -> configs/audit_thresholds.yaml, docs/results/P8_calibration.json
#   4. G8.6: both calibrations are made again and compared with the files on disk (calibrate.py --check).
#   5. the weights manifest docs/results/P8a_weights.sha256 (15 models; each hash must equal the one in its record).
#   6. R8.1: docs/results/R8_1.json and R8_1.md.
#   7. the eight files are committed by explicit path, only if every step passed. This is not the lock (P8.14); that is a separate step after you have read the result.
# Safe to run again: the calibration is deterministic (the same input gives the same bytes). Nothing is deleted.
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
OUTS="configs/audit_thresholds.yaml configs/p8_grids_widened.yaml docs/results/P8_calibration.json docs/results/P8_calibration_aswritten.json docs/results/P8_thresholds_aswritten.yaml docs/results/R8_1.json docs/results/R8_1.md docs/results/P8a_weights.sha256"

for f in scripts/calibrate.py audit/p8_r81.py audit/p8_manifest.py configs/p8_grids_widened.yaml; do
  [ -f "$f" ] || stop "$f is missing. Install package P8D first."
done
git rev-parse -q --verify refs/tags/lock-P7 >/dev/null || stop "tag lock-P7 is missing."
grep -q '^## DEC-63$' docs/decisions.md || stop "DEC-63 is not in docs/decisions.md. Install package P8D first."
for f in docs/results/P8_instances.json docs/results/P8C_suite.json docs/results/P8B_controls.json docs/results/P8_oof.json; do
  [ -f "$f" ] || stop "$f is missing."
done
git ls-files --error-unmatch -- docs/results/P8_instances.json >/dev/null 2>&1 || stop "docs/results/P8_instances.json is not committed (package P8C)."
if git ls-files --error-unmatch -- docs/results/R8_1.json >/dev/null 2>&1; then
  echo "The record docs/results/R8_1.json is already committed. Not run again."
  exit 0
fi

echo "== 1. calibration 1, as written (the grids of the PLAN)  $(date -Iseconds)"
"$PY" scripts/calibrate.py --out docs/results/P8_thresholds_aswritten.yaml --record docs/results/P8_calibration_aswritten.json || stop "calibration 1 failed (exit $?). Nothing was committed. Send me the output above."
echo "== 2. calibration 2, widened grids (DEC-63)  $(date -Iseconds)"
"$PY" scripts/calibrate.py --grids configs/p8_grids_widened.yaml || stop "calibration 2 failed (exit $?). Nothing was committed. Send me the output above."
echo "== 3. G8.6"
"$PY" scripts/calibrate.py --grids configs/p8_grids_widened.yaml --check || stop "G8.6 FAILED for the widened calibration. Nothing was committed. Send me the output above."
"$PY" scripts/calibrate.py --out docs/results/P8_thresholds_aswritten.yaml --record docs/results/P8_calibration_aswritten.json --check || stop "the check of calibration 1 FAILED. Nothing was committed. Send me the output above."
echo "== 4. weights manifest"
"$PY" -m audit.p8_manifest || stop "the weights manifest failed. Nothing was committed. Send me the output above."
echo "== 5. R8.1"
"$PY" -m audit.p8_r81 || stop "R8.1 failed. Nothing was committed. Send me the output above."
echo
cat docs/results/R8_1.md
echo
echo "== 6. commit"
for f in $OUTS; do [ -f "$f" ] || stop "$f was not made. Nothing was committed."; done
git add -f -- $OUTS || stop "git add failed."
if git diff --cached --quiet -- $OUTS; then
  echo "records already committed."
else
  git commit -q -F - -- $OUTS <<MSG || stop "git commit failed."
P8.D: calibration of the audit thresholds as written and on widened grids, G8.6, R8.1, weights manifest of P8a (DEC-63)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
  git --no-pager log --oneline -1
fi
echo
echo "P8D DONE. Paste back all of the text above and attach docs/results/R8_1.md. Do not lock yet: the lock of P8a is a separate step."
