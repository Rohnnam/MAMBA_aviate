#!/usr/bin/env bash
# P8A run (DEC-59). From the repository root:   bash scripts/run_p8a.sh
#   1. G8.1, G8.3, G8.2 on made-up data (seconds).                          python -m audit.p8_checks --synthetic
#   2. The flight table of the 9156 DEV flights and its record (minutes).   python -m audit.p8_prep table
#   3. P8.1: R and predictions of F* (seed 0) out of fold, 4 folds (minutes, GPU), with the bf16 reproduction check.   python -m audit.oof
#   4. G8.4: integrated-gradients completeness on 20 flights of DEV fold 0 (tens of minutes, GPU).                    python -m audit.p8_checks --g84
# No model is trained. Nothing here reads the HOLDOUT. Safe to run again: finished steps are skipped (files exist; G8.4 when already on record).
# Written records (committed at the end, only if every step passed): docs/results/P8A_checks.json, P8_oof.json, P8_flight_table.json.
# Not committed: runs/P8_oof/*.npz, runs/P8_cache/*.npz (they are rebuilt from the weights and the cache; their hashes are in the records).
# Exit code 0: done. 1: a step stopped. 2: STOP before it started.
# The laptop must stay on and awake during step 4. This script asks the system not to sleep when systemd-inhibit exists.
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
for f in audit/p8_checks.py audit/p8_prep.py audit/oof.py audit/p8_model.py; do
  [ -f "$f" ] || stop "$f is missing. Install package P8A first."
done
git rev-parse -q --verify refs/tags/lock-P7 >/dev/null || stop "tag lock-P7 is missing."
for r in A1x_d64_m1_lr1e-3_dev0_s0 A1x_d64_m1_lr1e-3_dev1_s0 A1x_d64_m1_lr1e-3_dev2_s0 A1x_d64_m1_lr1e-3_dev3_s0; do
  for f in best.pt config.yaml metrics.json val_predictions.npz; do
    [ -f "runs/$r/$f" ] || stop "runs/$r/$f is missing."
  done
done
R=docs/results
RECS="$R/P8A_checks.json $R/P8_oof.json $R/P8_flight_table.json"
tracked() { git ls-files --error-unmatch -- "$1" >/dev/null 2>&1; }
if tracked $R/P8A_checks.json && tracked $R/P8_oof.json && tracked $R/P8_flight_table.json; then
  echo "The P8A records are already committed. Not run again."
  exit 0
fi
mkdir -p runs
LOG=runs/p8a.log
INH=""
if command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep:idle --who=P8A --why=probe true >/dev/null 2>&1; then
  INH="systemd-inhibit --what=sleep:idle --who=P8A --why=P8A-run"
fi
export PYTHONUNBUFFERED=1

echo "== 1. synthetic gates G8.1 to G8.3  $(date -Iseconds)" | tee -a "$LOG"
"$PY" -m audit.p8_checks --synthetic 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "STOP: a synthetic gate failed (exit $rc). Nothing was committed. Send me the output above."; exit 1; }

echo "== 2. flight table  $(date -Iseconds)" | tee -a "$LOG"
$INH "$PY" -m audit.p8_prep table 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "STOP: the flight table stopped (exit $rc). Nothing was committed. Send me the output above."; exit 1; }

echo "== 3. out-of-fold R and predictions (P8.1)  $(date -Iseconds)" | tee -a "$LOG"
$INH "$PY" -m audit.oof 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "STOP: audit.oof stopped (exit $rc). Nothing was committed. Send me the output above."; exit 1; }

echo "== 4. G8.4 integrated-gradients completeness  $(date -Iseconds)" | tee -a "$LOG"
if "$PY" - <<'PYEOF'
import json, sys
try:
    d = json.load(open("docs/results/P8A_checks.json"))
    sys.exit(0 if d["gates"].get("G8.4", {}).get("ok") else 1)
except Exception:
    sys.exit(1)
PYEOF
then
  echo "G8.4 is already on record as passed. Not run again." | tee -a "$LOG"
else
  $INH "$PY" -m audit.p8_checks --g84 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || { echo "STOP: G8.4 did not pass (exit $rc). Nothing was committed. Send me the output above and docs/results/P8A_checks.json."; exit 1; }
fi

echo "== 5. the three records are all ok?  $(date -Iseconds)" | tee -a "$LOG"
"$PY" - <<'PYEOF' || { echo "STOP: a record says not ok. Nothing was committed. Send me the output above."; exit 1; }
import json
bad = []
for f in ("docs/results/P8A_checks.json", "docs/results/P8_oof.json"):
    d = json.load(open(f))
    print(f, "ok =", d["ok"])
    if not d["ok"]:
        bad.append(f)
d = json.load(open("docs/results/P8A_checks.json"))
need = {"G8.1", "G8.2", "G8.3", "G8.4"}
if not need <= set(d["gates"]):
    bad.append("P8A_checks.json lacks " + ",".join(sorted(need - set(d["gates"]))))
t = json.load(open("docs/results/P8_flight_table.json"))
print("docs/results/P8_flight_table.json:", t["n_flights"], "flights,", t["n_with_profile"], "with a profile")
if t["n_flights"] != 9156:
    bad.append("flight table has %d flights, not 9156" % t["n_flights"])
if bad:
    raise SystemExit("; ".join(bad))
PYEOF

echo "== 6. record $(date -Iseconds)" | tee -a "$LOG"
git add -f -- $RECS
if git diff --cached --quiet -- $RECS; then
  echo "records already committed."
else
  git commit -q -F - -- $RECS <<MSG || { echo "git commit failed."; exit 2; }
P8.A: records of G8.1 to G8.4, the out-of-fold file (P8.1) and the flight table (DEC-59)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
  git --no-pager log --oneline -1
fi
echo "== done $(date -Iseconds)" | tee -a "$LOG"
echo
echo "P8A DONE. Paste back the whole output above and attach $R/P8_oof.json and $R/P8A_checks.json. Do not run anything else yet."
