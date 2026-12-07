"""Gaussian-weighted k-NN regression as in kernel TQL (STATUS 2026-12-07 L1/L3): weights exp(-d^2 / 2 sigma^2) over the
k nearest training points in train-standardized feature space."""
import numpy as np

KS, SIGMAS = (5, 10, 25, 50), (0.25, 0.5, 1.0, 2.0)


class Scaler:
    def __init__(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12

    def __call__(self, X):
        return (X - self.mu) / self.sd


def predict(Xtr, Ytr, Xte, k, sigma):
    """Xtr (n, d), Ytr (n,) or (n, m) targets, Xte (q, d) -> (q,) or (q, m)."""
    d2 = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d2, 1)[:, :k]
    w = np.exp(-np.take_along_axis(d2, idx, 1) / (2 * sigma ** 2)) + 1e-12
    w /= w.sum(1, keepdims=True)
    Y = Ytr[idx]
    return (w[..., None] * Y).sum(1) if Y.ndim == 3 else (w * Y).sum(1)
