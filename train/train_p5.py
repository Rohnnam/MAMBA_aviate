"""P5. Train one model on one NGAFID fold. Same script as train/train_ngafid.py (locked), with the P5 grid model names registered first (models/grid.py, DEC-37).

    python -m train.train_p5 --model A3x_d128_w128_m1 --kind dev --fold 0 --seed 0 --batch-size 8 --lr 3.0e-4 --run-id A3x_d128_w128_m1_lr3e-4_dev0_s0

Every argument is that of train.train_ngafid. Nothing else changes: the optimizer, the schedule, the loss, the early stop and the run directory are those of P3.
"""
from __future__ import annotations

import models.grid  # noqa: F401  registers the grid names in models.registry
from train.train_ngafid import main

if __name__ == "__main__":
    raise SystemExit(main())
