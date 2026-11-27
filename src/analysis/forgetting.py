"""
Per-task forgetting, pairwise interference, and layer vulnerability analysis.
"""

from __future__ import annotations

import numpy as np


def compute_per_task_forgetting(acc_matrix: np.ndarray) -> dict[str, np.ndarray]:
    """
    Compute total forgetting metrics for each task.

    Parameters
    ----------
    acc_matrix : (T, T) array
        acc_matrix[i, j] = accuracy on task j after training on task i.
    """
    diag = np.diag(acc_matrix)
    final = acc_matrix[-1, :]
    abs_forget = diag - final
    rel_forget = np.divide(abs_forget, diag, out=np.zeros_like(abs_forget, dtype=float), where=diag > 0)

    return {
        "absolute_forgetting": abs_forget,
        "relative_forgetting": rel_forget,
        "peak_accuracy": diag,
        "final_accuracy": final,
    }


def compute_pairwise_interference(acc_matrix: np.ndarray) -> list[dict[str, float]]:
    """
    Extract every sequential interference observation (j -> t) where j < t:
        F_{j -> t} = a_{t-1, j} - a_{t, j}
    """
    T = acc_matrix.shape[0]
    records: list[dict[str, float]] = []
    for t in range(1, T):
        for j in range(t):
            records.append({
                "victim_idx": int(j),
                "inflictor_idx": int(t),
                "acc_before": float(acc_matrix[t - 1, j]),
                "acc_after": float(acc_matrix[t, j]),
                "forgetting": float(acc_matrix[t - 1, j] - acc_matrix[t, j]),
            })
    return records


def compute_forgetting_trajectory(acc_matrix: np.ndarray, task_idx: int) -> np.ndarray:
    """Return accuracy trajectory on `task_idx` from `task_idx` onward."""
    return acc_matrix[task_idx:, task_idx].copy()


def identify_vulnerable_tasks(acc_matrix: np.ndarray, threshold: float = 0.1) -> list[int]:
    """Identify tasks suffering absolute forgetting above `threshold`, descending."""
    abs_forget = compute_per_task_forgetting(acc_matrix)["absolute_forgetting"]
    sorted_idx = np.argsort(abs_forget)[::-1]
    return [int(i) for i in sorted_idx if abs_forget[i] > threshold]


def identify_vulnerable_layers(
    per_task_spectra: dict[str, dict[str, dict[str, float]]],
    overlap_per_layer: dict[str, float] | None = None,
) -> list[tuple[str, dict[str, float]]]:
    """
    Rank layers by spectral vulnerability across tasks.

    Uses bounded, noise-robust metrics instead of raw |delta SIR|:
      - mean_sci        : average Rényi-2 spectral concentration in [1/r, 1]
      - mean_top1       : average dominant singular mode energy fraction in [1/r, 1]
      - entropy_deficit : 1 - H / log(r) in [0, 1]
      - mean_overlap    : average cross-task subspace overlap (if provided)
      - vulnerability_score : 0.5 * mean_sci + 0.5 * mean_overlap (or mean_sci if overlap absent)
    """
    if not per_task_spectra:
        return []

    task_keys = sorted(per_task_spectra.keys())
    layer_names = sorted(per_task_spectra[task_keys[0]].keys())

    ranked: list[tuple[str, dict[str, float]]] = []
    for layer in layer_names:
        scis, top1s, entropies, eff_ranks, norms = [], [], [], [], []
        for tk in task_keys:
            m = per_task_spectra[tk].get(layer)
            if not m:
                continue
            scis.append(m.get("sci", 0.0))
            top1s.append(m.get("top1_energy", 0.0))
            entropies.append(m.get("spectral_entropy", 0.0))
            eff_ranks.append(m.get("effective_rank", 0.0))
            norms.append(m.get("norm", 0.0))

        if not scis:
            continue

        mean_sci = float(np.mean(scis))
        mean_top1 = float(np.mean(top1s))
        mean_ent = float(np.mean(entropies))
        mean_overlap = float(overlap_per_layer[layer]) if (overlap_per_layer and layer in overlap_per_layer) else 0.0
        vuln_score = (0.5 * mean_sci + 0.5 * mean_overlap) if overlap_per_layer else mean_sci

        ranked.append((
            layer,
            {
                "vulnerability_score": vuln_score,
                "mean_sci": mean_sci,
                "mean_top1_energy": mean_top1,
                "mean_entropy": mean_ent,
                "mean_effective_rank": float(np.mean(eff_ranks)),
                "mean_norm": float(np.mean(norms)),
                "mean_overlap": mean_overlap,
            },
        ))

    ranked.sort(key=lambda item: item[1]["vulnerability_score"], reverse=True)
    return ranked
