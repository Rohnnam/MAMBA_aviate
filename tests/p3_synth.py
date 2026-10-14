"""Synthetic NGAFID-like data for the P3 tests. Items have the keys of data.datasets.NgafidDataset.item."""
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

GROUP_SIZES = {"operational": 3, "monitoring": 4, "mixed": 2}


def make_groups(sizes=GROUP_SIZES):
    out, start = {}, 0
    for g in ("operational", "monitoring", "mixed"):
        out[g] = torch.arange(start, start + sizes[g], dtype=torch.long)
        start += sizes[g]
    return out


class SynthDS(Dataset):
    """Flights of 8..40 steps. y_binary depends on the monitoring channels, y_class on the operational ones."""

    def __init__(self, n=64, seed=0, n_classes=3):
        rng = np.random.default_rng(seed)
        c = sum(GROUP_SIZES.values())
        self.items = []
        for i in range(n):
            t = int(rng.integers(8, 41))
            yb = int(i % 2)
            x = rng.normal(size=(t, c)).astype(np.float32)
            x[:, 3:7] += (1.5 if yb else -1.5)  # monitoring channels carry the binary signal
            yc = 0
            if yb:
                yc = 1 + int(i // 2) % n_classes
                x[:, 0] += 2.0 * (yc - 2)  # operational channel 0 carries the class
            miss = rng.random(size=(t, c)) < 0.05
            x = np.where(miss, 0.0, x).astype(np.float32)
            self.items.append({
                "x": x, "miss": miss, "phase": rng.integers(0, 6, size=t).astype(np.int64),
                "y_binary": yb, "y_class": yc, "master_index": 1000 + i, "fold": 1,
            })
        self.by_id = {it["master_index"]: it for it in self.items}
        self.ids = [it["master_index"] for it in self.items]  # like NgafidDataset: the length and the order come from ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.by_id[self.ids[i]]


class Dummy(nn.Module):
    """A tiny model that reads every P3.5 input: x and m of the three groups, phase, length_mask, length."""

    def __init__(self, group_sizes, d=16, n_issue=19):
        super().__init__()
        self.sizes = group_sizes
        n_in = 2 * sum(group_sizes.values())
        self.inp = nn.Linear(n_in, d)
        self.phase = nn.Embedding(6, d)
        self.len_w = nn.Linear(1, d)
        self.mid = nn.Linear(d, d)
        self.bin = nn.Linear(d, 1)
        self.iss = nn.Linear(d, n_issue)
        self.config = {"model": "DUMMY"}

    def forward(self, inputs):
        g = ("operational", "monitoring", "mixed")
        x = torch.cat([inputs[f"x_{k}"] for k in g] + [inputs[f"m_{k}"].to(inputs["x_operational"].dtype) for k in g], dim=-1)
        h = torch.relu(self.inp(x) + self.phase(inputs["phase"]))
        m = inputs["length_mask"].to(h.dtype).unsqueeze(-1)
        r = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        r = torch.relu(self.mid(r + self.len_w(torch.log1p(inputs["length"].to(h.dtype)).unsqueeze(-1))))
        return {"binary_logit": self.bin(r).squeeze(-1), "issue_logits": self.iss(r), "R": r}


def make_store(n_per=6):
    """DEV flights in predefined folds 1..4 (6 each), HOLDOUT = fold 0 (6 flights). Random folds: flights taken round-robin."""
    headers, dev, hold = {}, [], []
    mi = 0
    for fold in range(5):
        for _ in range(n_per):
            mi += 1
            headers[mi] = SimpleNamespace(fold=fold)
            (hold if fold == 0 else dev).append(mi)
    dev_folds = {str(k): [i for i in dev if headers[i].fold == k + 1] for k in range(4)}
    random_folds = {str(k): dev[k::4] for k in range(4)}
    splits = {
        "dev": dev, "holdout": hold, "dev_folds": dev_folds, "random_folds": random_folds, "n_dev_folds": 4,
        "dev_fold_to_predefined_fold": {"0": 1, "1": 2, "2": 3, "3": 4},
    }
    return SimpleNamespace(
        splits=splits, headers=headers, holdout=frozenset(hold), dev=tuple(dev), n_channels=9,
        groups={"operational": [0, 1, 2], "monitoring": [3, 4, 5, 6], "mixed": [7, 8]},
    )


