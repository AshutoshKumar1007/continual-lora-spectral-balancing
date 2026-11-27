from src.analysis.spectral import (
    analyze_layer_spectrum,
    compute_effective_rank,
    compute_effective_rank_r2,
    compute_grassmann_distance,
    compute_pair_subspace_metrics,
    compute_principal_angles,
    compute_sci,
    compute_sir,
    compute_spectral_entropy,
    compute_subspace_overlap,
    compute_top1_alignment,
    compute_top_k_energy,
)
from src.analysis.forgetting import (
    compute_forgetting_trajectory,
    compute_pairwise_interference,
    compute_per_task_forgetting,
    identify_vulnerable_layers,
    identify_vulnerable_tasks,
)
from src.analysis.correlation import (
    layer_level_correlation,
    multi_metric_analysis,
    spectral_forgetting_correlation,
)
from src.analysis.cka import (
    compute_layer_cka_matrix,
    kernel_cka,
    linear_cka,
)

__all__ = [
    "analyze_layer_spectrum",
    "compute_sir",
    "compute_spectral_entropy",
    "compute_effective_rank",
    "compute_sci",
    "compute_effective_rank_r2",
    "compute_top_k_energy",
    "compute_subspace_overlap",
    "compute_top1_alignment",
    "compute_grassmann_distance",
    "compute_principal_angles",
    "compute_pair_subspace_metrics",
    "compute_per_task_forgetting",
    "compute_pairwise_interference",
    "compute_forgetting_trajectory",
    "identify_vulnerable_tasks",
    "identify_vulnerable_layers",
    "spectral_forgetting_correlation",
    "layer_level_correlation",
    "multi_metric_analysis",
    "linear_cka",
    "kernel_cka",
    "compute_layer_cka_matrix",
]
