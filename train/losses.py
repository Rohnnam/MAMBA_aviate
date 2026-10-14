"""P3.4. The loss of the NGAFID training runs.

    loss = LOSS_WEIGHT_BINARY * BCE(binary_logit, y_binary)                  over all flights of the batch
         + LOSS_WEIGHT_ISSUE  * CE(issue_logits[before], y_class[before]-1)  over the before-flights only

y_binary 1 = before maintenance. y_class is the issue class 1..19 for a before-flight and 0 for an after-flight,
so the index of the issue head is y_class - 1. An after-flight has no issue target and adds nothing to the second term.
A batch without a before-flight has a second term of 0. A model without an `issue_logits` output (InceptionTime) has a second term of 0.
The loss always runs in float32, also under autocast.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def check_targets(y_binary, y_class, n_issue):
    """Stop on a label that does not fit the encoding. Cheap, so it runs on every batch."""
    if not bool(((y_binary == 0) | (y_binary == 1)).all()):
        raise ValueError("y_binary must be 0 or 1")
    before = y_binary == 1
    if bool((y_class[before] < 1).any()) or bool((y_class[before] > n_issue).any()):
        raise ValueError(f"a before-flight has y_class outside 1..{n_issue}")
    if bool((y_class[~before] != 0).any()):
        raise ValueError("an after-flight has y_class other than 0")


def fleet_loss(out, y_binary, y_class, w_binary=1.0, w_issue=1.0, check=True):
    """(total, parts). parts holds detached float32 tensors: bce, ce, n_before."""
    logit = out["binary_logit"].float()
    y_binary = y_binary.to(logit.device)
    y_class = y_class.to(logit.device)
    bce = F.binary_cross_entropy_with_logits(logit, y_binary.to(logit.dtype))
    before = y_binary == 1
    n_before = int(before.sum())
    issue = out.get("issue_logits")
    if issue is None:
        ce = logit.sum() * 0.0
    else:
        issue = issue.float()
        if check:
            check_targets(y_binary, y_class, issue.shape[1])
        if n_before:
            ce = F.cross_entropy(issue[before], (y_class[before] - 1).long())
        else:
            ce = issue.sum() * 0.0
    total = float(w_binary) * bce + float(w_issue) * ce
    return total, {"bce": bce.detach(), "ce": ce.detach(), "n_before": n_before}
