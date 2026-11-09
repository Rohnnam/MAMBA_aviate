#!/usr/bin/env bash
# P7A run (DEC-55 f, h). From the repository root:   bash scripts/run_p7a.sh
#   1. audit.p7_checks: G7.1 (GRL gradient) and G7.2 (LEACE) on the real representation of F*-N seed 0. Writes docs/results/P7_checks.json and .md.
#   2. smoke test of the two launchers on the real data (GRL lambda 1, regime normalization): 2 epochs, 64 TRAIN and 32 VAL cycles, into a temporary folder.
#      Nothing is written into runs/. The EVAL units are not read. This only shows that the launchers run on the real data and how long an epoch takes.
#   3. commits docs/results/P7_checks.json and P7_checks.md (by explicit path, git add -f). A failed gate is committed too: it is a record.
# Exit code 0: both gates pass and both smoke runs ran. 1: a gate failed or a smoke run failed. 2: STOP (a file is missing or disagrees).
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
for f in audit/erasure.py audit/p7_checks.py train/train_p7.py models/p7_models.py; do
  [ -f "$f" ] || stop "$f is missing. Install package P7A first."
done
[ -f runs/P6_reps/FstarN_ds02_s0.npz ] || stop "runs/P6_reps/FstarN_ds02_s0.npz is missing."
git rev-parse -q --verify refs/tags/lock-P6 >/dev/null || stop "tag lock-P6 is missing."

echo "== 1. G7.1 and G7.2 (real F*-N seed 0 representation, dev rows only) $(date -Iseconds)"
"$PY" -m audit.p7_checks
rc_gate=$?
[ $rc_gate -ne 2 ] || stop "audit.p7_checks stopped. Nothing was written. Send me the output."

echo
echo "== 2. smoke test of the launchers on the real data"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/p7a_smoke.XXXXXX")"
echo "temporary folder (not in the repository): $TMP"
rc_smoke=0
t0=$(date +%s)
"$PY" -m train.train_p7 --variant grl --lam 1 --batch-size 16 --max-epochs 2 --limit-train 64 --limit-val 32 --runs-root "$TMP" 2>&1 | tee "$TMP/grl.log"
r=${PIPESTATUS[0]}; [ $r -eq 0 ] || { echo "the GRL smoke run failed (exit $r)."; rc_smoke=1; }
t1=$(date +%s)
"$PY" -m train.train_p7 --variant regime --batch-size 16 --max-epochs 2 --limit-train 64 --limit-val 32 --runs-root "$TMP" 2>&1 | tee "$TMP/regime.log"
r=${PIPESTATUS[0]}; [ $r -eq 0 ] || { echo "the regime smoke run failed (exit $r)."; rc_smoke=1; }
t2=$(date +%s)
echo "smoke timings: GRL run $((t1 - t0)) s (includes start-up), regime run $((t2 - t1)) s (includes the k-means fit on the dev steps and start-up)"
if [ $rc_smoke -eq 0 ]; then
  P7A_TMP="$TMP" "$PY" - <<'PYEOF' || rc_smoke=1
import json, os, sys
from pathlib import Path
import torch
from audit import erasure

tmp = Path(os.environ["P7A_TMP"])
bad = 0
for rid in ("GRL_l1_ds02_s0", "REGN_ds02_s0"):
    run = tmp / rid
    need = ["config.yaml", "commit.txt", "env.txt", "last.pt", "best.pt", "val_predictions.npz", "metrics.json"] + (["regime_normalizer.npz"] if rid.startswith("REGN") else [])
    miss = [f for f in need if not (run / f).exists()]
    extra = [f for f in ("eval_metrics.json", "eval_predictions.npz") if (run / f).exists()]
    m = json.loads((run / "metrics.json").read_text())
    print(f"{rid}: files {'all there' if not miss else 'MISSING ' + str(miss)}; EVAL files {'none' if not extra else 'FOUND ' + str(extra)}; n_params {m['n_params']}; epochs {m['epochs_run']}; best epoch {m['best_epoch']}; val RMSE {m['val']['rmse']:.3f}")
    if rid.startswith("GRL"):
        print(f"    adversary params {m['grl']['adversary_params']}, val adversary loss at the best epoch {m['grl']['val_adv_loss_at_best_epoch']:.4f}")
    else:
        rn = erasure.RegimeNormalizer.load(run / "regime_normalizer.npz")
        print(f"    regimes k = {rn.k}, dev steps per regime {rn.counts.tolist()}, inertia {rn.inertia:.1f}")
    bad += bool(miss) + bool(extra) + (m["n_params"] != 207105)
sys.exit(1 if bad else 0)
PYEOF
fi

echo
echo "== 3. record"
if [ -f docs/results/P7_checks.json ] && [ -f docs/results/P7_checks.md ]; then
  git add -f -- docs/results/P7_checks.json docs/results/P7_checks.md
  if git diff --cached --quiet -- docs/results/P7_checks.json docs/results/P7_checks.md; then
    echo "docs/results/P7_checks.json and .md are already committed with these bytes."
  else
    if [ $rc_gate -eq 0 ]; then subj="P7.gates: G7.1 and G7.2 pass (DEC-55 f)"; else subj="P7.gates: G7.1/G7.2 record, a gate FAILED (DEC-55 f)"; fi
    git commit -q -m "$subj" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti" -- docs/results/P7_checks.json docs/results/P7_checks.md \
      && echo "committed: $(git --no-pager log -1 --format='%h %s')" || { echo "git commit failed."; exit 2; }
  fi
fi
echo
if [ $rc_gate -eq 0 ] && [ $rc_smoke -eq 0 ]; then
  echo "P7A RUN: G7.1 PASS, G7.2 PASS, both smoke runs ran. Paste this whole output back."
  exit 0
fi
[ $rc_gate -eq 0 ] || echo "P7A RUN: a gate FAILED (exit code $rc_gate). P7B does not start. Paste this whole output back."
[ $rc_smoke -eq 0 ] || echo "P7A RUN: a smoke run failed. Paste this whole output back."
exit 1
