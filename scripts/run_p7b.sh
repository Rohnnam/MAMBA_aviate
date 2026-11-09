#!/usr/bin/env bash
# P7B run (DEC-56). From the repository root:   bash scripts/run_p7b.sh
#   0. G7.1 and G7.2 must be on record for the files in use (docs/results/P7_checks.json), else STOP.
#   1. The seven trainings, seed 0, batch 16: GRL lambda 0.01, 0.1, 0.3, 1, 3 (P7.2), F4 = GRL lambda 10 (P7.3), regime normalization (P7.5).
#      A finished run is skipped. An interrupted run resumes from last.pt (same seed, same data, so the same numbers). A run that stops with an error is not repeated
#      with other settings: the script stops there and shows the end of the log. Full log: runs/p7b_train.log (append).
#   2. python -m audit.p7_extract: G7.3 (all seven runs complete), then R and the RUL of every cycle (TRAIN, VAL, EVAL) of each run into runs/P7_reps (not in git).
#   3. Commits docs/results/P7_runs.json, P7_runs.md and P7_representations.sha256 (git add -f, explicit paths).
# No probe, no CR, no CE is computed here. That is P7C.
# Exit code 0: G7.3 passes and the seven files exist. 1: a training run failed or G7.3 fails. 2: STOP.
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
for f in audit/p7_extract.py train/train_p7.py models/p7_models.py audit/erasure.py; do
  [ -f "$f" ] || stop "$f is missing. Install package P7B first."
done
git rev-parse -q --verify refs/tags/lock-P6 >/dev/null || stop "tag lock-P6 is missing."
mkdir -p runs

echo "== 0. G7.1 and G7.2 on record"
"$PY" -m audit.p7_extract --gates-only || stop "G7.1 and G7.2 are not on record for the files in use. Run scripts/run_p7a.sh first."

echo
echo "== 1. the seven trainings $(date -Iseconds)"
RUNS=("grl 0.01" "grl 0.1" "grl 0.3" "grl 1" "grl 3" "f4" "regime")
for spec in "${RUNS[@]}"; do
  set -- $spec
  variant="$1"; lam="${2:-}"
  args=(--variant "$variant" --batch-size 16 --num-workers 2)
  [ -z "$lam" ] || args+=(--lam "$lam")
  t0=$(date +%s)
  echo "-- ${args[*]}   (started $(date +%H:%M:%S))"
  tmp="$(mktemp "${TMPDIR:-/tmp}/p7b_run.XXXXXX")"
  echo "== ${args[*]} $(date -Iseconds)" >> runs/p7b_train.log
  "$PY" -m train.train_p7 "${args[@]}" > "$tmp" 2>&1
  rc=$?
  cat "$tmp" >> runs/p7b_train.log
  if [ $rc -ne 0 ]; then
    echo "the run failed (exit $rc). End of its output:"
    tail -n 40 "$tmp"
    echo "STOP: not repeated. Send me the output. A rerun of this script resumes this run from last.pt."
    exit 1
  fi
  tail -n 24 "$tmp"
  echo "   done in $(( $(date +%s) - t0 )) s"
  rm -f "$tmp"
done

echo
echo "== 2. G7.3 and the extraction $(date -Iseconds)"
"$PY" -m audit.p7_extract
rc_ext=$?
[ $rc_ext -ne 2 ] || stop "the extraction stopped. Nothing was committed. Send me the output."
echo
[ ! -f docs/results/P7_runs.md ] || cat docs/results/P7_runs.md

echo
echo "== 3. record"
files="docs/results/P7_runs.json docs/results/P7_runs.md"
[ -f docs/results/P7_representations.sha256 ] && files="$files docs/results/P7_representations.sha256"
git add -f -- $files
if git diff --cached --quiet -- $files; then
  echo "the record files are already committed with these bytes."
else
  if [ $rc_ext -eq 0 ]; then subj="P7.B: seven runs complete (G7.3), representations extracted (DEC-56)"; else subj="P7.B: G7.3 record, a run is not complete (DEC-56)"; fi
  git commit -q -m "$subj" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti" -- $files \
    && echo "committed: $(git --no-pager log -1 --format='%h %s')" || { echo "git commit failed."; exit 2; }
fi
echo
if [ $rc_ext -eq 0 ]; then
  echo "P7B RUN: G7.3 PASS, 7 representation files in runs/P7_reps. Paste this whole output back."
  exit 0
fi
echo "P7B RUN: G7.3 FAIL. Paste this whole output back."
exit 1
