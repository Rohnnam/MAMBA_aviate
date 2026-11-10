"""Made-up data for the tests of P8. No real flight, no model. NumPy only."""
import numpy as np


def profiles(nb, na, n=32, seed=0, shift=0.0):
    """(nb, n, 2) and (na, n, 2): smooth random walks; the after set is the before set plus noise and `shift`."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(max(nb, na), n, 2)).cumsum(axis=1) * 0.1
    before = base[:nb]
    after = base[:na] + shift + rng.normal(size=(na, n, 2)) * 0.01
    return before, after


def states_with_label(direction, n=600, d=20, strength=4.0, seed=0, top_eig=None):
    """States S (n, d) with a known covariance spectrum (diagonal, decreasing) and a label that depends on the coordinate `direction`.

    The coordinate `direction` is a principal direction of S by construction (the covariance is diagonal). The label is
    Bernoulli(sigmoid(strength * s_dir / sd_dir)). Returns (S, y, eigenvalues).
    """
    rng = np.random.default_rng(seed)
    eig = np.array(top_eig if top_eig is not None else [25.0, 16.0, 9.0] + [1.0 * 0.8**i for i in range(d - 3)], dtype=np.float64)
    s = rng.normal(size=(n, d)) * np.sqrt(eig)[None, :]
    z = strength * s[:, direction] / np.sqrt(eig[direction])
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return s, y, eig


def exact_covariance_states(eig, n=None, seed=0):
    """Rows whose sample covariance (ddof 0) is exactly diag(eig): Q has orthonormal columns, scaled by sqrt(n * eig)."""
    eig = np.asarray(eig, dtype=np.float64)
    d = eig.size
    n = n or 4 * d
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, d)))
    q = q - q.mean(axis=0, keepdims=True)  # QR columns are not exactly centered; remove the mean, then re-orthonormalize
    q, _ = np.linalg.qr(q)
    return q * np.sqrt(n * eig)[None, :]
