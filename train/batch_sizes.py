"""The batch size of each model in the NGAFID runs of P3, from the result files (DEC-26 and DEC-28).

A0 (and the F* runs of later phases) use the batch size of P3.7. InceptionTime uses the result of the same rule applied to it alone (DEC-28).
"""
from __future__ import annotations

import json
from pathlib import Path

from utils.runlog import REPO_ROOT

FILES = {"A0": "docs/results/P3_7_batch_size.json", "InceptionTime": "docs/results/P3_9_inception_batch_size.json"}


def batch_size_for(model, root=None):
    if model not in FILES:
        raise KeyError(f"no batch size file for model {model!r}. Known: {sorted(FILES)}")
    path = Path(root or REPO_ROOT) / FILES[model]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    chosen = json.loads(path.read_text(encoding="utf-8")).get("chosen")
    if not isinstance(chosen, int) or chosen < 1:
        raise ValueError(f"{path} has no chosen batch size. FB3.1 may apply. Stop.")
    return chosen
