"""
O-LoRA orthogonal regularization and subspace diagnostics.

Implements the orthogonality constraint from O-LoRA (Wang et al., EMNLP 2023):
    L_orth = lambda_orth * sum_{j < t} ||A_j A_t^T||_F^2
(in PEFT shape convention where A in R^{r x n}, so rows define input subspaces).

Optionally supports:
  - L2 penalty on active LoRA parameters (lambda_l2 * sum (||A_t||_F^2 + ||B_t||_F^2))
  - Orthogonal initialization of A_t onto the orthogonal complement of span({A_j}_{j<t})
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


class OrthoRegularizer:
    """
    O-LoRA regularizer storing frozen past tasks' A matrices and computing
    differentiable orthogonality penalties against active task A matrices.
    """

    def __init__(
        self,
        lambda_orth: float = 0.5,
        lambda_l2: float = 0.0,
        ortho_norm: str = "l1",
    ):
        self.lambda_orth = float(lambda_orth)
        self.lambda_l2 = float(lambda_l2)
        # "l1": sum|A_t A_j^T|  (matches official cmnfriend/O-LoRA code)
        # "fro_sq": sum (A_t A_j^T)^2  (squared Frobenius, as written in the O-LoRA paper)
        self.ortho_norm = str(ortho_norm).lower()
        self.past_A_matrices: list[dict[str, torch.Tensor]] = []

    def register_task(self, lora_matrices: dict[str, dict[str, Any]]) -> None:
        """
        Snapshot and freeze A matrices from a completed task on CPU.

        Call after finishing training on task t (before merging/resetting for task t+1).
        """
        snapshot = {
            layer: mats["A"].detach().float().cpu()
            for layer, mats in lora_matrices.items()
        }
        self.past_A_matrices.append(snapshot)
        logger.debug(
            "Registered task %d A matrices (%d layers)",
            len(self.past_A_matrices) - 1, len(snapshot),
        )

    def compute_loss(
        self,
        current_matrices: dict[str, dict[str, Any]],
        device: torch.device | str = "cuda",
    ) -> torch.Tensor:
        """
        Compute differentiable O-LoRA orthogonality loss (+ optional L2).

        IMPORTANT: `current_matrices` must hold live (non-detached) `A` tensors.
        """
        total = torch.tensor(0.0, device=device, dtype=torch.float32)

        if self.past_A_matrices and self.lambda_orth > 0.0:
            ortho_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
            for layer_name, mats in current_matrices.items():
                A_curr = mats["A"].float()  # (r, n)
                for past_A_dict in self.past_A_matrices:
                    if layer_name in past_A_dict:
                        A_past = past_A_dict[layer_name].to(device=device, dtype=torch.float32)
                        overlap = A_curr @ A_past.T  # (r, r)
                        if self.ortho_norm == "fro_sq":
                            ortho_sum = ortho_sum + torch.sum(overlap * overlap)
                        else:  # "l1" (official O-LoRA)
                            ortho_sum = ortho_sum + torch.sum(torch.abs(overlap))
            total = total + self.lambda_orth * ortho_sum

        if self.lambda_l2 > 0.0:
            l2_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
            for mats in current_matrices.values():
                A_curr = mats["A"].float()
                B_curr = mats["B"].float()
                l2_sum = l2_sum + torch.sum(A_curr * A_curr) + torch.sum(B_curr * B_curr)
            total = total + self.lambda_l2 * l2_sum

        return total

    def project_orthogonal_init(self, model: Any, adapter_name: str | None = None) -> None:
        """
        Project current trainable A_t rows onto the orthogonal complement of
        previous tasks' A subspaces, preserving row norms.
        """
        if not self.past_A_matrices:
            return
        from src.models.lora_utils import _get_adapter_name, _iter_lora_modules

        for layer_name, mod in _iter_lora_modules(model):
            adp = _get_adapter_name(mod, adapter_name)
            if adp not in mod.lora_A:
                continue
            past_list = [d[layer_name] for d in self.past_A_matrices if layer_name in d]
            if not past_list:
                continue
            A_param = mod.lora_A[adp].weight
            with torch.no_grad():
                A_f = A_param.detach().float()
                row_norms = torch.linalg.norm(A_f, dim=1, keepdim=True)
                P = torch.cat(past_list, dim=0).to(device=A_f.device, dtype=torch.float32)  # (k*r, n)
                Q, _ = torch.linalg.qr(P.T, mode="reduced")  # (n, k_eff) orthonormal basis
                A_proj = A_f - (A_f @ Q) @ Q.T
                new_norms = torch.linalg.norm(A_proj, dim=1, keepdim=True).clamp(min=1e-8)
                A_proj = A_proj * (row_norms / new_norms)
                A_param.data.copy_(A_proj.to(A_param.dtype))

    @property
    def num_registered_tasks(self) -> int:
        return len(self.past_A_matrices)


def compute_subspace_utilization(
    past_A_matrices: list[dict[str, torch.Tensor]],
    total_dim: int | None = None,
) -> dict[str, float]:
    """
    Measure fraction of available input dimension consumed across registered tasks.
    """
    if not past_A_matrices:
        return {}

    layers = list(past_A_matrices[0].keys())
    utilization = {}

    for layer in layers:
        all_A = torch.cat([d[layer].float() for d in past_A_matrices], dim=0)
        _, S, _ = torch.linalg.svd(all_A, full_matrices=False)

        S_sq = S ** 2
        total = S_sq.sum()
        if total < 1e-12:
            utilization[layer] = 0.0
            continue
        p = S_sq / total
        p = p[p > 0]
        entropy = -torch.sum(p * torch.log(p))
        eff_rank = float(torch.exp(entropy))

        dim = total_dim or all_A.shape[1]
        utilization[layer] = eff_rank / dim

    return utilization
