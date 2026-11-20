#!/usr/bin/env bash
# P9B run: G9.1, the issue-head scores, the conformal calibration, R9.1 (DEC-69). From the repository root:   bash scripts/run_p9b.sh
#   1. checks (DEC-69 is in docs/decisions.md, the inputs of P6 and P8 are there, P9 is not locked, free disk space).
#   2. G9.1: the synthetic check, 1,000 trials in 8 cells.   CPU, NumPy only, an estimate of about a minute.   It stops here if G9.1 fails (R11: send me the output).
#   3. issue scores: one fp32 forward pass of each of the four F* fold models over its own VAL flights (2,289 flights each).   GPU if there is one.
#      Nothing is trained and nothing in runs/ is changed; the new files go to runs/P9_issue/ (not in git).
#   4. calibration: grounding/calibration.json (the quantiles) and docs/results/P9_conformal.json (leave-one-fold-out on DEV, R9.1 on N-CMAPSS EVAL).   CPU.
#   5. the five records are committed by explicit path, only if every step passed. This is not the lock of P9.
# Safe to run again: G9.1 and the calibration are deterministic; a fold of step 3 whose file exists is checked again, not computed again. Nothing is deleted.
# The HOLDOUT is not read (R14); the N-CMAPSS EVAL cycles only measure coverage (R15).
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
OUTS="docs/results/P9_g91.json docs/results/P9_issue_scores.json docs/results/P9_issue_scores.sha256 docs/results/P9_conformal.json grounding/calibration.json"
MIN_FREE_GIB=2

for f in grounding/conformal.py grounding/g91.py grounding/issue_scores.py grounding/calibrate.py; do
  [ -f "$f" ] || stop "$f is missing. Install package P9B first."
done
git rev-parse -q --verify refs/tags/lock-P8b >/dev/null || stop "tag lock-P8b is missing."
if git rev-parse -q --verify refs/tags/lock-P9 >/dev/null; then stop "tag lock-P9 exists. grounding/ is locked."; fi
grep -q '^## DEC-69$' docs/decisions.md || stop "DEC-69 is not in docs/decisions.md. Install package P9B first. (The numbers are made only after DEC-69 is written: R8.)"
for k in 0 1 2 3; do
  [ -f "runs/P8_oof/F_dev$k.npz" ] || stop "runs/P8_oof/F_dev$k.npz is missing (P8.1)."
  [ -f "runs/A1x_d64_m1_lr1e-3_dev${k}_s0/best.pt" ] || stop "runs/A1x_d64_m1_lr1e-3_dev${k}_s0/best.pt is missing."
done
for f in runs/P6_reps/FstarN_ds02_s0.npz docs/results/P6_representations.sha256 docs/results/P8_oof.json configs/plan_constants.yaml; do
  [ -f "$f" ] || stop "$f is missing."
done
if git ls-files --error-unmatch -- docs/results/P9_conformal.json >/dev/null 2>&1; then
  echo "The record docs/results/P9_conformal.json is already committed. Not run again."
  exit 0
fi
free_kb="$(df -Pk . | awk 'NR==2{print $4}')"
[ "${free_kb:-0}" -ge $((MIN_FREE_GIB * 1024 * 1024)) ] || stop "less than $MIN_FREE_GIB GiB free on the disk of the repository (Ubuntu does not boot if / or /home is full). Nothing was written."

echo "== 1. G9.1, the synthetic check  $(date -Iseconds)"
"$PY" -m grounding.g91 || stop "G9.1 FAILED (exit $?). Nothing was committed. Send me the output above. (R11: I fix defects of the code; the window and the design are not changed.)"
echo "== 2. issue scores, forward passes of the four F* fold models  $(date -Iseconds)"
"$PY" -m grounding.issue_scores || stop "the issue-score step failed (exit $?). Nothing was committed. Send me the output above."
echo "== 3. calibration  $(date -Iseconds)"
"$PY" -m grounding.calibrate || stop "the calibration failed (exit $?). Nothing was committed. Send me the output above."
echo "== 4. the records say ok"
"$PY" - <<'PYEOF' || stop "a record does not say ok. Nothing was committed. Send me the output above."
import json
for f in ("docs/results/P9_g91.json", "docs/results/P9_issue_scores.json"):
    r = json.load(open(f, encoding="utf-8"))
    assert r["ok"] is True, f"{f}: ok is {r['ok']}"
    print(f, "ok")
c = json.load(open("grounding/calibration.json", encoding="utf-8"))
import math
assert c["alpha"] == 0.1
for q in (c["ngafid"]["lac_binary"]["qhat"], c["ngafid"]["aps_issue"]["qhat"], c["ncmapss_rul"]["qhat"]):
    assert math.isfinite(q), "a quantile is not finite"
print("grounding/calibration.json: alpha", c["alpha"], "| n_cal lac", c["ngafid"]["lac_binary"]["n_cal"], "aps", c["ngafid"]["aps_issue"]["n_cal"], "rul", c["ncmapss_rul"]["n_cal"])
PYEOF
echo
echo "== 5. commit"
for f in $OUTS; do [ -f "$f" ] || stop "$f was not made. Nothing was committed."; done
git add -f -- $OUTS || stop "git add failed."
if git diff --cached --quiet -- $OUTS; then
  echo "records already committed."
else
  git commit -q -F - -- $OUTS <<MSG || stop "git commit failed."
P9.B: G9.1, issue-head scores of the F* fold models, conformal calibration, R9.1 (DEC-69)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
  git --no-pager log --oneline -1
fi
echo
echo "P9B DONE. Paste back all of the text above. This is not the lock of P9."
