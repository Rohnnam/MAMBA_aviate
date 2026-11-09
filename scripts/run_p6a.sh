#!/usr/bin/env bash
# P6.1 and P6.2: train F1 and F2 (DEC-50 c). Run from the repository root:  bash scripts/run_p6a.sh
# A finished run is skipped. An interrupted run resumes from last.pt. Log: runs/p6a_train.log (append).
set -euo pipefail
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
mkdir -p runs
for m in f1 f2; do
  echo "== $m $(date -Iseconds)" | tee -a runs/p6a_train.log
  "$PY" -m train.train_p6 --model "$m" --seed 0 --batch-size 16 --num-workers 2 2>&1 | tee -a runs/p6a_train.log
done
echo "== done $(date -Iseconds)" | tee -a runs/p6a_train.log
