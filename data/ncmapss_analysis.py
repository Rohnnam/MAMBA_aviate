"""P2.9. Reader of the N-CMAPSS analysis file: theta (T) and X_v, for the probe bench (P6) only.

The model loader (data/ncmapss.py) does not import this module and never opens the analysis file.
No model, no dataset, and no training script may import this module. G2.7 tests that the model side has no path to it.

Arrays (segment order = the order of the model file):
    theta_cycle_mean  (S, n_theta) float64   mean of the theta rows of the cycle. The rows are the raw rows (before downsampling).
    theta             (R, n_theta) float32   block mean with the same blocks as W and X_s
    x_v               (R, n_xv) float32      block mean with the same blocks as W and X_s
    offsets, unit, cycle, split, downsample, theta_names, x_v_names
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from data import ncmapss as nc

ANALYSIS_KEYS = ("theta", "x_v", "theta_cycle_mean", "offsets", "unit", "cycle", "split", "downsample", "theta_names", "x_v_names")


def load_analysis(cache_dir=None, splits_path=None) -> dict:
    splits = nc.load_splits(splits_path)
    _, name = nc.file_names(splits["subset"])
    path = Path(cache_dir or nc.CACHE_DIR) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run scripts/build_ncmapss_cache.py.")
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in ANALYSIS_KEYS if k not in z.files]
        extra = [k for k in z.files if k not in ANALYSIS_KEYS]
        if missing or extra:
            raise ValueError(f"{path}: missing arrays {missing}, unexpected arrays {extra}")
        return {k: z[k] for k in ANALYSIS_KEYS}
