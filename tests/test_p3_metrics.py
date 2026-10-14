"""G3.2. Metric unit checks (P3.6). Hand-computed values and an independent numpy AUROC."""
import math

import numpy as np
import pytest

from train import metrics as tm


def rank_auroc(y, s):
    """Independent AUROC: the share of (positive, negative) pairs ordered right, ties count one half."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return wins / (pos.size * neg.size)


def test_auroc_hand_values():
    assert tm.auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)  # the textbook example
    assert tm.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert tm.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert tm.auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_auroc_single_class_is_nan():
    assert math.isnan(tm.auroc([1, 1, 1], [0.2, 0.3, 0.9]))
    assert math.isnan(tm.auroc([0, 0], [0.2, 0.3]))


def test_auroc_matches_independent_implementation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, size=60)
        s = np.round(rng.random(60), 1)  # rounding makes ties
        if y.min() == y.max():
            continue
        assert tm.auroc(y, s) == pytest.approx(rank_auroc(y, s), abs=1e-12)


def test_binary_metrics_hand_values():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    p = [0.9, 0.6, 0.2, 0.7, 0.4, 0.1, 0.3, 0.5]  # predictions at 0.5: 1 1 0 1 0 0 0 1
    m = tm.binary_metrics(y, p)
    # TP 2, FN 1, FP 2 (0.7 and 0.5), TN 3. recall 2/3, specificity 3/5.
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 3 / 5) / 2)
    assert m["f1"] == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))  # 2TP / (2TP + FP + FN) = 4/7
    assert (m["n"], m["n_positive"]) == (8, 3)


def test_threshold_is_inclusive_at_half():
    m = tm.binary_metrics([1, 0], [0.5, 0.5])  # both predicted 1
    assert m["f1"] == pytest.approx(2 / 3) and m["balanced_accuracy"] == pytest.approx(0.5)


def test_f1_zero_when_nothing_is_predicted_positive():
    assert tm.binary_metrics([1, 0, 1], [0.1, 0.2, 0.3])["f1"] == 0.0


def test_balanced_accuracy_one_class_is_nan():
    assert math.isnan(tm.binary_metrics([1, 1], [0.9, 0.8])["balanced_accuracy"])


def test_issue_macro_f1_hand_value():
    t = [1, 1, 2, 2, 3]
    p = [1, 2, 2, 2, 1]
    # class 1: TP 1, FP 1, FN 1 -> F1 0.5. class 2: TP 2, FP 1, FN 0 -> 0.8. class 3: TP 0 -> 0.
    m = tm.issue_metrics(t, p)
    assert m["macro_f1"] == pytest.approx((0.5 + 0.8 + 0.0) / 3)
    assert m["issue_accuracy"] == pytest.approx(3 / 5)
    assert m["n_issue_classes"] == 3


def test_issue_macro_f1_ignores_classes_missing_from_truth():
    m = tm.issue_metrics([1, 1, 2], [1, 3, 2])  # class 3 is predicted, never true: no term for it
    assert m["n_issue_classes"] == 2
    assert m["macro_f1"] == pytest.approx((2 * 1 / (2 * 1 + 0 + 1) + 1.0) / 2)  # class 1: TP1 FN1 -> 2/3


def test_issue_perfect_and_empty():
    assert tm.issue_metrics([4, 5, 6], [4, 5, 6])["macro_f1"] == 1.0
    assert math.isnan(tm.issue_metrics([], [])["macro_f1"])


def test_all_metrics_uses_only_before_flights_and_shifts_the_index():
    yb = np.array([1, 1, 0, 0, 1])
    yc = np.array([2, 5, 0, 0, 19])
    prob = np.array([0.9, 0.8, 0.1, 0.2, 0.7])
    logits = np.zeros((5, 19))
    logits[0, 1] = 5   # predicts class 2: right
    logits[1, 4] = 5   # predicts class 5: right
    logits[4, 18] = 5  # predicts class 19: right
    logits[2, 0] = 9   # after-flights: must not count
    logits[3, 7] = 9
    m = tm.all_metrics(yb, prob, yc, logits)
    assert m["macro_f1"] == 1.0 and m["issue_accuracy"] == 1.0 and m["n_before"] == 3
    assert m["auroc"] == 1.0 and m["balanced_accuracy"] == 1.0 and m["f1"] == 1.0


def test_all_metrics_without_issue_head():
    m = tm.all_metrics([1, 0], [0.9, 0.1])
    assert m["macro_f1"] is None and m["auroc"] == 1.0
