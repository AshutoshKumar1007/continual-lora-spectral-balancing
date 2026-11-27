"""
Centered Kernel Alignment (CKA) for representation similarity.

References:
    Kornblith et al., "Similarity of Neural Network Representations Revisited", ICML 2019.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _to_numpy(x) -> np.ndarray:
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=float)


def linear_cka(X, Y) -> float:
    """Linear CKA similarity in [0, 1] between (n, p) and (n, q) representations."""
    X = _to_numpy(X)
    Y = _to_numpy(Y)
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    hsic_xy = np.linalg.norm(X.T @ Y, "fro") ** 2
    hsic_xx = np.linalg.norm(X.T @ X, "fro") ** 2
    hsic_yy = np.linalg.norm(Y.T @ Y, "fro") ** 2

    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-12:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def _rbf_kernel(X: np.ndarray, sigma: float | None = None) -> np.ndarray:
    sq_dists = (
        np.sum(X ** 2, axis=1, keepdims=True)
        + np.sum(X ** 2, axis=1, keepdims=True).T
        - 2.0 * (X @ X.T)
    )
    sq_dists = np.maximum(sq_dists, 0.0)

    if sigma is None:
        pos = sq_dists[sq_dists > 0]
        if pos.size == 0:
            sigma = 1.0
        else:
            sigma = float(np.sqrt(np.median(pos) / 2.0))
            if sigma < 1e-10:
                sigma = 1.0

    return np.exp(-sq_dists / (2.0 * sigma ** 2))


def _center_kernel(K: np.ndarray) -> np.ndarray:
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def kernel_cka(X, Y, sigma: float | None = None) -> float:
    """RBF-kernel CKA similarity in [0, 1]."""
    X = _to_numpy(X)
    Y = _to_numpy(Y)

    K = _center_kernel(_rbf_kernel(X, sigma))
    L = _center_kernel(_rbf_kernel(Y, sigma))

    hsic = np.sum(K * L)
    norm_k = np.sqrt(np.sum(K * K))
    norm_l = np.sqrt(np.sum(L * L))

    denom = norm_k * norm_l
    if denom < 1e-12:
        return 0.0
    return float(np.clip(hsic / denom, 0.0, 1.0))


def compute_layer_cka_matrix(
    representations_before: dict[str, np.ndarray],
    representations_after: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute linear CKA similarity for each shared layer between two model states."""
    return {
        layer: linear_cka(representations_before[layer], representations_after[layer])
        for layer in representations_before
        if layer in representations_after
    }
