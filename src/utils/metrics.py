"""
Continual-learning evaluation metrics.

Notation (following Lopez-Paz & Ranzato, 2017):
    a_{i,j}  = accuracy on task j after training on task i (0-indexed)
    T        = total number of tasks

Metrics:
    AA  — Average Accuracy after all tasks:   (1/T) sum_j a_{T-1,j}
    BWT — Backward Transfer (forgetting):     (1/(T-1)) sum_{j<T-1} (a_{T-1,j} - a_{j,j})
    FWT — Forward Transfer:                   (1/(T-1)) sum_{j>0} (a_{j-1,j} - a_{0,j}^zeroshot)
    Pairwise forgetting F_{j->t}:             a_{t-1,j} - a_{t,j} for j < t
    Plasticity gap (with oracle):             oracle_j - a_{j,j}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def compute_cl_metrics(
    acc_matrix: np.ndarray,
    baseline_accs: np.ndarray | None = None,
    oracle_accs: np.ndarray | None = None,
) -> dict:
    """
    Compute continual-learning metrics from an accuracy matrix.

    Parameters
    ----------
    acc_matrix : np.ndarray, shape (T, T)
        acc_matrix[i, j] = accuracy on task j after training through task i.
    baseline_accs : np.ndarray, shape (T,), optional
        Zero-shot accuracy a_{0, j}^zs before any fine-tuning. If None, defaults to zeros.
    oracle_accs : np.ndarray, shape (T,), optional
        Independent single-task LoRA accuracy on each task. Used to compute plasticity gap.
    """
    T = acc_matrix.shape[0]
    assert acc_matrix.shape == (T, T), f"Expected ({T},{T}), got {acc_matrix.shape}"

    final_accs = acc_matrix[-1, :]
    aa = float(np.mean(final_accs))

    if T > 1:
        bwt = float(np.mean([acc_matrix[-1, j] - acc_matrix[j, j] for j in range(T - 1)]))
    else:
        bwt = 0.0

    if baseline_accs is None:
        baseline_accs = np.zeros(T)
    if T > 1:
        fwt = float(np.mean([acc_matrix[j - 1, j] - baseline_accs[j] for j in range(1, T)]))
    else:
        fwt = 0.0

    per_task_forgetting = [
        float(acc_matrix[j, j] - acc_matrix[-1, j])
        for j in range(T)
    ]

    result: dict = {
        "AA": aa,
        "BWT": bwt,
        "FWT": fwt,
        "per_task_acc": final_accs.tolist(),
        "per_task_peak_acc": np.diag(acc_matrix).tolist(),
        "per_task_forgetting": per_task_forgetting,
    }

    if oracle_accs is not None:
        oracle_arr = np.asarray(oracle_accs, dtype=float)
        plasticity_gap = [float(oracle_arr[j] - acc_matrix[j, j]) for j in range(T)]
        result["oracle_acc"] = oracle_arr.tolist()
        result["plasticity_gap"] = plasticity_gap
        result["mean_plasticity_gap"] = float(np.mean(plasticity_gap))

    return result


def compute_pairwise_forgetting(acc_matrix: np.ndarray) -> np.ndarray:
    """
    Compute step-wise pairwise forgetting matrix F of shape (T, T).

    For j < t: F[t, j] = a_{t-1, j} - a_{t, j} (positive = training task t degraded task j).
    Entries with j >= t are NaN.
    """
    T = acc_matrix.shape[0]
    pairwise = np.full((T, T), np.nan, dtype=float)
    for t in range(1, T):
        for j in range(t):
            pairwise[t, j] = float(acc_matrix[t - 1, j] - acc_matrix[t, j])
    return pairwise


def average_accuracy_at_step(acc_matrix: np.ndarray, step: int) -> float:
    """AA after training on task `step` (0-indexed)."""
    return float(np.mean(acc_matrix[step, : step + 1]))


def load_reference_accs(
    reference_dir: str | Path | None,
    order_idx: int,
    seed: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load zeroshot and oracle diagonal accuracies for `(order_idx, seed)` if present."""
    if not reference_dir:
        return None, None
    ref_root = Path(reference_dir)
    baseline_accs, oracle_accs = None, None
    zs_path = ref_root / f"zeroshot_order{order_idx}_seed{seed}" / "final_results.json"
    if zs_path.exists():
        with open(zs_path) as f:
            baseline_accs = np.array(json.load(f)["acc_matrix"])[-1, :]
    or_path = ref_root / f"oracle_order{order_idx}_seed{seed}" / "final_results.json"
    if or_path.exists():
        with open(or_path) as f:
            oracle_accs = np.diag(np.array(json.load(f)["acc_matrix"]))
    return baseline_accs, oracle_accs
