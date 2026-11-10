"""P8. Balanced accuracy, AUROC and the matched-pair drop, against scikit-learn where it is installed."""
import numpy as np
import pytest

from audit import p8_metrics as pm


def test_balanced_accuracy_hand_example():
    y = np.array([1, 1, 1, 1, 0, 0])
    p = np.array([0.9, 0.5, 0.4, 0.1, 0.2, 0.7])
    # recall(before) = 2/4 (0.9, 0.5 >= 0.5), recall(after) = 1/2
    assert pm.balanced_accuracy(y, p) == pytest.approx(0.5 * (0.5 + 0.5))
    assert np.isnan(pm.balanced_accuracy(np.ones(3), np.ones(3)))


def test_equal_to_scikit_learn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(20, 200))
        y = (rng.random(n) < rng.uniform(0.2, 0.8)).astype(int)
        p = np.clip(rng.random(n) * 0.6 + 0.4 * y * rng.random(n), 0, 1)
        p = np.round(p, 2)  # ties on purpose
        if y.min() == y.max():
            continue
        assert pm.balanced_accuracy(y, p) == pytest.approx(sk.balanced_accuracy_score(y, (p >= 0.5).astype(int)), abs=1e-12)
        assert pm.auroc(y, p) == pytest.approx(sk.roc_auc_score(y, p), abs=1e-12)


def test_matched_pair_drop():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.9, 0.1, 0.1, 0.1, 0.9])
    all_ba = pm.balanced_accuracy(y, p)
    rows = [0, 2]  # both right
    assert pm.matched_pair_drop(y, p, rows) == pytest.approx(all_ba - 1.0)
    assert np.isnan(pm.matched_pair_drop(y, p, [0, 1]))  # only one class
    assert np.isnan(pm.matched_pair_drop(y, p, []))
