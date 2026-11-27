"""
Spectral analysis tools for LoRA updates.

Core diagnostic metrics:
  - SIR (Spectral Imbalance Ratio): sigma_1 / sigma_r (with rank-collapse safeguard)
  - Spectral entropy: H = -sum p_i log p_i, where p_i = sigma_i^2 / sum sigma_j^2
  - Effective rank: exp(H)
  - SCI (Rényi-2 Spectral Concentration Index): sum p_i^2 in [1/r, 1]
  - Rényi-2 effective rank: 1 / SCI in [1, r]
  - Top-k energy concentration: sum_{i<=k} sigma_i^2 / sum sigma_j^2
  - Cross-task subspace overlap: ||U_s^T U_t||_F^2 / r (works for both U and V)
  - Top-1 directional alignment: (u_{s,1}^T u_{t,1})^2
  - Grassmann distance & principal angles between subspaces
"""

from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _to_numpy(x) -> np.ndarray:
    """Convert tensor or array-like to 1D/2D float64 numpy array."""
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=float)


def compute_sir(singular_values: np.ndarray) -> float:
    """
    Spectral Imbalance Ratio: sigma_1 / sigma_r.

    Rank-collapse safeguard: does NOT drop zeros; instead floors sigma_r at 1e-8
    and caps at 1e8 so rank-1 collapsed spectra do not falsely return 1.0.
    """
    s = np.sort(np.abs(_to_numpy(singular_values)))[::-1]
    if len(s) < 2 or s[0] <= 1e-12:
        return 1.0
    return float(min(s[0] / max(float(s[-1]), 1e-8), 1e8))


def compute_spectral_entropy(singular_values) -> float:
    """Spectral entropy: H = -sum p_i log p_i where p_i = sigma_i^2 / sum sigma_j^2."""
    s = _to_numpy(singular_values)
    s_sq = s ** 2
    total = s_sq.sum()
    if total < 1e-12:
        return 0.0
    p = s_sq / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def compute_effective_rank(singular_values) -> float:
    """Shannon effective rank: exp(H) in [1, r] (0 for zero matrix)."""
    s = _to_numpy(singular_values)
    if np.sum(s ** 2) < 1e-12:
        return 0.0
    return float(np.exp(compute_spectral_entropy(s)))


def compute_sci(singular_values) -> float:
    """
    Rényi-2 Spectral Concentration Index: sum_i p_i^2 in [1/r, 1].
    1/r = perfectly uniform spectrum; 1.0 = rank-1 collapse.
    """
    s = _to_numpy(singular_values)
    s_sq = s ** 2
    total = s_sq.sum()
    if total < 1e-12:
        return 0.0
    p = s_sq / total
    return float(np.sum(p ** 2))


def compute_effective_rank_r2(singular_values) -> float:
    """Rényi-2 effective rank: 1 / SCI in [1, r]."""
    sci = compute_sci(singular_values)
    if sci < 1e-12:
        return 0.0
    return float(1.0 / sci)


def compute_top_k_energy(singular_values, k: int = 1) -> float:
    """Top-k energy concentration: sum_{i<=k} sigma_i^2 / sum sigma_j^2."""
    s = np.sort(np.abs(_to_numpy(singular_values)))[::-1]
    s_sq = s ** 2
    total = s_sq.sum()
    if total < 1e-12:
        return 0.0
    return float(s_sq[:k].sum() / total)


def compute_subspace_overlap(U_s, U_t, r: int | None = None) -> float:
    """
    Cross-task subspace overlap: ||U_s^T U_t||_F^2 / r in [0, 1].
    Works identically for left singular matrices U (m x r) and right V (n x r).
    """
    U_s = _to_numpy(U_s)
    U_t = _to_numpy(U_t)
    if r is None:
        r = min(U_s.shape[1], U_t.shape[1])
    if r <= 0:
        return 0.0

    U_s = U_s[:, :r]
    U_t = U_t[:, :r]
    overlap = U_s.T @ U_t
    return float(np.clip(np.linalg.norm(overlap, "fro") ** 2 / r, 0.0, 1.0))


def compute_top1_alignment(U_s, U_t) -> float:
    """Squared cosine similarity (u_{s,1}^T u_{t,1})^2 between dominant singular directions."""
    u1 = _to_numpy(U_s)[:, 0]
    u2 = _to_numpy(U_t)[:, 0]
    n1 = np.linalg.norm(u1)
    n2 = np.linalg.norm(u2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos = float(np.dot(u1, u2) / (n1 * n2))
    return float(np.clip(cos * cos, 0.0, 1.0))


def compute_principal_angles(U_s, U_t, r: int | None = None) -> list[float]:
    """Principal angles between two subspaces in radians, sorted ascending."""
    U_s = _to_numpy(U_s)
    U_t = _to_numpy(U_t)
    if r is None:
        r = min(U_s.shape[1], U_t.shape[1])

    U_s = U_s[:, :r]
    U_t = U_t[:, :r]
    M = U_s.T @ U_t
    _, sigma, _ = np.linalg.svd(M)
    sigma = np.clip(sigma, -1.0, 1.0)
    angles = np.arccos(sigma)
    return sorted(angles.tolist())


def compute_grassmann_distance(U_s, U_t, r: int | None = None) -> float:
    """Grassmann geodesic distance sqrt(sum theta_i^2) between subspaces."""
    angles = compute_principal_angles(U_s, U_t, r)
    return float(np.sqrt(np.sum(np.array(angles) ** 2)))


def compute_pair_subspace_metrics(svd_s: dict, svd_t: dict, use_delta: bool = True) -> dict[str, float]:
    """Compute both output-space (U) and input-space (V) overlap between two task SVDs."""
    u_key = "delta_U" if (use_delta and "delta_U" in svd_s and "delta_U" in svd_t) else "U"
    vh_key = "delta_Vh" if (use_delta and "delta_Vh" in svd_s and "delta_Vh" in svd_t) else "Vh"

    U_s, U_t = _to_numpy(svd_s[u_key]), _to_numpy(svd_t[u_key])
    V_s, V_t = _to_numpy(svd_s[vh_key]).T, _to_numpy(svd_t[vh_key]).T

    return {
        "overlap_U": compute_subspace_overlap(U_s, U_t),
        "overlap_V": compute_subspace_overlap(V_s, V_t),
        "top1_overlap_U": compute_top1_alignment(U_s, U_t),
        "top1_overlap_V": compute_top1_alignment(V_s, V_t),
        "grassmann_U": compute_grassmann_distance(U_s, U_t),
        "grassmann_V": compute_grassmann_distance(V_s, V_t),
    }


def analyze_layer_spectrum(singular_values) -> dict[str, float]:
    """Compute all spectral metrics for a single layer."""
    s = np.sort(np.abs(_to_numpy(singular_values)))[::-1]
    return {
        "sir": compute_sir(s),
        "spectral_entropy": compute_spectral_entropy(s),
        "effective_rank": compute_effective_rank(s),
        "sci": compute_sci(s),
        "effective_rank_r2": compute_effective_rank_r2(s),
        "top1_energy": compute_top_k_energy(s, k=1),
        "top2_energy": compute_top_k_energy(s, k=2),
        "norm": float(np.linalg.norm(s)),
        "max_sv": float(s[0]) if len(s) > 0 else 0.0,
        "min_sv": float(s[-1]) if len(s) > 0 else 0.0,
        "mean_sv": float(s.mean()) if len(s) > 0 else 0.0,
    }
