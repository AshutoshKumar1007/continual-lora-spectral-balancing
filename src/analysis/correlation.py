"""
Statistical correlation between spectral metrics and forgetting.

Handles constant-array edge cases cleanly without returning NaNs.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _safe_corr(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 1.0
    if method == "spearman":
        corr, p_val = stats.spearmanr(x, y)
    elif method == "pearson":
        corr, p_val = stats.pearsonr(x, y)
    else:
        raise ValueError(f"Unknown method: {method}")
    if np.isnan(corr) or np.isnan(p_val):
        return 0.0, 1.0
    return float(corr), float(p_val)


def spectral_forgetting_correlation(
    spectral_metrics: dict[str, list[float]],
    forgetting_values: list[float],
    method: str = "spearman",
    significance: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Compute Spearman or Pearson correlation between spectral metrics and forgetting."""
    results = {}
    y = np.asarray(forgetting_values, dtype=float)

    for metric_name, values in spectral_metrics.items():
        x = np.asarray(values, dtype=float)
        assert len(x) == len(y), (
            f"Length mismatch: {metric_name} has {len(x)}, forgetting has {len(y)}"
        )
        corr, p_val = _safe_corr(x, y, method=method)
        results[metric_name] = {
            "correlation": corr,
            "p_value": p_val,
            "significant": bool(p_val < significance),
            "n": int(len(x)),
        }

    return results


def layer_level_correlation(
    per_layer_metric: dict[str, list[float]],
    per_layer_forgetting: dict[str, list[float]],
    method: str = "spearman",
    significance: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Per-layer correlation between a layer metric and forgetting across observations."""
    results = {}
    for layer_name, vals in per_layer_metric.items():
        if layer_name not in per_layer_forgetting:
            continue
        x = np.asarray(vals, dtype=float)
        y = np.asarray(per_layer_forgetting[layer_name], dtype=float)
        if len(x) < 3 or len(x) != len(y):
            continue
        corr, p_val = _safe_corr(x, y, method=method)
        results[layer_name] = {
            "correlation": corr,
            "p_value": p_val,
            "significant": bool(p_val < significance),
            "n": int(len(x)),
        }
    return results


def multi_metric_analysis(
    spectral_features: np.ndarray,
    forgetting_values: np.ndarray,
    feature_names: list[str] | None = None,
) -> dict:
    """Standardized OLS regression: forgetting ~ standardized spectral features."""
    from numpy.linalg import lstsq

    X_raw = np.asarray(spectral_features, dtype=float)
    y = np.asarray(forgetting_values, dtype=float)
    n, _ = X_raw.shape

    std = X_raw.std(axis=0)
    std_safe = np.where(std > 1e-12, std, 1.0)
    X_norm = (X_raw - X_raw.mean(axis=0)) / std_safe

    X = np.column_stack([np.ones(n), X_norm])
    beta, _, _, _ = lstsq(X, y, rcond=None)

    y_pred = X @ beta
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / (ss_tot + 1e-12)

    result: dict = {
        "r_squared": float(r_squared),
        "intercept": float(beta[0]),
        "standardized_coefficients": beta[1:].tolist(),
        "n": int(n),
    }
    if feature_names:
        result["feature_names"] = feature_names
    return result
