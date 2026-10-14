"""P3.6. Metrics of Table B1. All values come from scikit-learn.

binary (all VAL flights; positive class = before maintenance)
    auroc               roc_auc_score of the probability. NaN when the flights have only one class.
    balanced_accuracy   at threshold 0.5 (probability >= 0.5 is "before")
    f1                  F1 of the positive class at threshold 0.5
issue (the true before-flights only; prediction = argmax of the 19 logits, class = index + 1)
    macro_f1            mean F1 over the classes that occur among the true before-flights of the set. A class that never
                        occurs in the truth is not averaged in. A class that is predicted but never true does not add a term.
    issue_accuracy
A model without an issue head has macro_f1 = None.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

NAN = float("nan")


def auroc(y_true, score):
    y = np.asarray(y_true).astype(int)
    if np.unique(y).size < 2:
        return NAN
    return float(roc_auc_score(y, np.asarray(score, dtype=np.float64)))


def binary_metrics(y_true, prob, threshold=0.5):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=np.float64)
    pred = (p >= threshold).astype(int)
    one_class = np.unique(y).size < 2
    return {
        "auroc": auroc(y, p),
        "balanced_accuracy": NAN if one_class else float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "n": int(y.size),
        "n_positive": int(y.sum()),
    }


def issue_metrics(y_true, y_pred):
    """y_true, y_pred: issue classes (1..19) of the true before-flights."""
    t = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    if t.size == 0:
        return {"macro_f1": NAN, "issue_accuracy": NAN, "n_before": 0, "n_issue_classes": 0}
    labels = sorted(int(c) for c in np.unique(t))
    return {
        "macro_f1": float(f1_score(t, p, labels=labels, average="macro", zero_division=0)),
        "issue_accuracy": float((t == p).mean()),
        "n_before": int(t.size),
        "n_issue_classes": len(labels),
    }


def all_metrics(y_binary, prob, y_class=None, issue_logits=None):
    """One flat dict: the binary metrics, plus the issue metrics when the model has an issue head."""
    out = binary_metrics(y_binary, prob)
    if issue_logits is None or y_class is None:
        out.update({"macro_f1": None, "issue_accuracy": None, "n_before": int((np.asarray(y_binary) == 1).sum()), "n_issue_classes": None})
        return out
    yb = np.asarray(y_binary).astype(int)
    before = yb == 1
    pred = np.asarray(issue_logits)[before].argmax(axis=1) + 1
    out.update(issue_metrics(np.asarray(y_class)[before], pred))
    return out
