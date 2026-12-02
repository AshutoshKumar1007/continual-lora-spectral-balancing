"""
Spectral balancing interventions and spectral extraction callbacks.

Provides TWO distinct spectral balancing mechanisms for clean factorial comparison:
  1. `SpectralRegularizer` (`mode="spectral_reg"`):
     Differentiable, SVD-free Rényi-2 Spectral Concentration Index (SCI) penalty:
         M = (B^T B)(A A^T)   (tiny r x r)
         L_spec = lambda_spec * mean_l [ (tr(M^2) - (1/r) tr(M)^2) / (tr(M)^2 + eps^2) ]
     Zero iff all r singular values are equal; smooth at B=0; zero SVD backward NaNs;
     fully compatible with AdamW momentum and O-LoRA.

  2. `SpectralBalanceCallback` (`mode="post_equalize"`):
     Discrete rank-r SVD singular value equalization applied at configurable intervals
     (step, 10_steps, 50_steps, epoch, task), optionally resetting AdamW moments on
     reparameterized layers.

  3. `SpectralExtractionCallback`:
     Extracts thin QR+SVD snapshots after each task — saving BOTH the active adapter
     spectrum (U, S, Vh) and (for SeqFT) the per-task increment delta_W_t = W_t - W_{t-1}.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from src.models.lora_utils import (
    _layer_matches,
    compute_diff_svd,
    compute_svd,
    extract_lora_matrices,
    spectral_balance,
)

logger = logging.getLogger(__name__)


class SpectralRegularizer:
    """
    Differentiable, SVD-free spectral balancing penalty on rank-r LoRA updates.

    Minimizes the normalized excess Rényi-2 spectral concentration:
        L_spec(B, A) = (tr(M^2) - (1/r) tr(M)^2) / (tr(M)^2 + eps^2)
    where M = (B^T B)(A A^T) in R^{r x r}.
    """

    def __init__(
        self,
        lambda_spec: float = 0.5,
        target_layers: list[str] | None = None,
        eps: float = 1e-4,
    ):
        self.lambda_spec = float(lambda_spec)
        self.target_layers = target_layers
        self.eps_sq = float(eps) ** 2

    def compute_loss(
        self,
        current_matrices: dict[str, dict[str, Any]],
        device: torch.device | str = "cuda",
    ) -> torch.Tensor:
        """Compute average spectral concentration loss across targeted layers."""
        if self.lambda_spec <= 0.0:
            return torch.tensor(0.0, device=device, dtype=torch.float32)

        losses = []
        for layer_name, mats in current_matrices.items():
            if not _layer_matches(layer_name, self.target_layers):
                continue

            B = mats["B"].float()  # (m, r)
            A = mats["A"].float()  # (r, n)
            r = A.shape[0]
            if r <= 1:
                continue

            G_B = B.T @ B  # (r, r)
            G_A = A @ A.T  # (r, r)
            M = G_B @ G_A  # (r, r); eigenvalues are sigma_i^2(B A)

            tr1 = torch.trace(M)
            tr2 = torch.trace(M @ M)

            # Excess SCI in [0, 1 - 1/r]; zero at B=0 or when all sigma_i are equal
            excess = (tr2 - (tr1 * tr1) / float(r)) / (tr1 * tr1 + self.eps_sq)
            losses.append(torch.clamp(excess, min=0.0))

        if not losses:
            return torch.tensor(0.0, device=device, dtype=torch.float32)

        return self.lambda_spec * torch.stack(losses).mean()


class SpectralBalanceCallback:
    """
    Training callback that applies discrete rank-r SVD spectral balancing.

    Parameters
    ----------
    frequency : str
        One of: "step", "10_steps", "50_steps", "epoch", "task"
    mode : str
        "equalize"
    preserve_norm : bool
        Keep ||delta_W||_F unchanged
    alpha_blend : float
        1.0 = full equalization, <1.0 = partial blend toward uniform spectrum
    reset_optimizer_state : bool
        Reset AdamW running moments on modified LoRA params to prevent basis mismatch
    target_layers : list[str] | None
        Restrict balancing to matching layer names/substrings; None = all layers.
    """

    def __init__(
        self,
        frequency: str = "epoch",
        mode: str = "equalize",
        preserve_norm: bool = True,
        alpha_blend: float = 1.0,
        reset_optimizer_state: bool = True,
        target_layers: list[str] | None = None,
    ):
        self.frequency = frequency
        self.mode = mode
        self.preserve_norm = preserve_norm
        self.alpha_blend = alpha_blend
        self.reset_optimizer_state = reset_optimizer_state
        self.target_layers = target_layers
        self.balance_count = 0
        self.stats_history: list[dict] = []

    def on_task_start(self, trainer: Any, task_idx: int, task_name: str) -> None:
        pass

    def on_step(self, trainer: Any, task_idx: int, global_step: int) -> None:
        if self.frequency == "step":
            self._apply(trainer)
        elif self.frequency == "10_steps" and global_step % 10 == 0:
            self._apply(trainer)
        elif self.frequency == "50_steps" and global_step % 50 == 0:
            self._apply(trainer)

    def on_epoch_end(self, trainer: Any, task_idx: int, epoch: int) -> None:
        if self.frequency == "epoch":
            self._apply(trainer)

    def on_task_end(self, trainer: Any, task_idx: int, task_name: str) -> None:
        if self.frequency == "task":
            self._apply(trainer)

    def _apply(self, trainer: Any) -> None:
        stats = spectral_balance(
            trainer.model,
            mode=self.mode,
            preserve_norm=self.preserve_norm,
            target_layers=self.target_layers,
            alpha_blend=self.alpha_blend,
        )

        if self.reset_optimizer_state and getattr(trainer, "optimizer", None) is not None and stats:
            opt = trainer.optimizer
            for name, param in trainer.model.named_parameters():
                if not param.requires_grad:
                    continue
                if any(name == layer or name.startswith(f"{layer}.") for layer in stats):
                    if param in opt.state:
                        opt.state[param].clear()

        self.balance_count += 1
        self.stats_history.append(stats)

        if stats:
            avg_sir_before = sum(v["sir_before"] for v in stats.values()) / len(stats)
            avg_sir_after = sum(v["sir_after"] for v in stats.values()) / len(stats)
            logger.debug(
                "Spectral balance #%d: avg SIR %.2f -> %.2f (%d layers)",
                self.balance_count, avg_sir_before, avg_sir_after, len(stats),
            )


class SpectralExtractionCallback:
    """
    Extracts and saves exact thin QR+SVD spectral snapshots after each task.

    For sequential methods sharing one adapter (SeqFT), also computes and stores
    the per-task update increment delta_W_t = W_t - W_{t-1} (exact rank-2r SVD).
    For task-isolated methods (O-LoRA, Oracle), delta_W_t equals the task adapter.
    """

    def __init__(self, save_dir: str | Path = "results/spectral_data"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._prev_matrices: dict[str, dict[str, Any]] | None = None

    def on_task_start(self, trainer: Any, task_idx: int, task_name: str) -> None:
        pass

    def on_step(self, trainer: Any, task_idx: int, global_step: int) -> None:
        pass

    def on_epoch_end(self, trainer: Any, task_idx: int, epoch: int) -> None:
        pass

    def on_task_end(self, trainer: Any, task_idx: int, task_name: str) -> None:
        logger.info("  Extracting spectral data for task %d (%s)...", task_idx, task_name)

        matrices = extract_lora_matrices(trainer.model)
        svd_data = compute_svd(matrices, compute_full=False, include_delta_w=False)

        method_name = trainer.config.get("method", {}).get("name", "seqft")
        if method_name in ("olora", "oracle") or self._prev_matrices is None:
            diff_svd = svd_data
        else:
            diff_svd = compute_diff_svd(matrices, self._prev_matrices)

        save_path = self.save_dir / f"task_{task_idx}_{task_name}"
        save_path.mkdir(parents=True, exist_ok=True)

        for layer_name, data in svd_data.items():
            layer_safe = layer_name.replace(".", "_")
            d_data = diff_svd[layer_name]
            torch.save(
                {
                    "layer_name": layer_name,
                    "U": data["U"].cpu(),
                    "S": data["S"].cpu(),
                    "Vh": data["Vh"].cpu(),
                    "rank": data["rank"],
                    "scaling": data["scaling"],
                    "delta_U": d_data["U"].cpu(),
                    "delta_S": d_data["S"].cpu(),
                    "delta_Vh": d_data["Vh"].cpu(),
                },
                save_path / f"{layer_safe}.pt",
            )

        for layer_name, mats in matrices.items():
            layer_safe = layer_name.replace(".", "_")
            torch.save(
                {
                    "layer_name": layer_name,
                    "A": mats["A"].cpu(),
                    "B": mats["B"].cpu(),
                    "scaling": mats["scaling"],
                },
                save_path / f"{layer_safe}_AB.pt",
            )

        if method_name not in ("olora", "oracle"):
            self._prev_matrices = {
                k: {"A": v["A"].cpu(), "B": v["B"].cpu(), "scaling": v["scaling"]}
                for k, v in matrices.items()
            }

        logger.info("  Spectral data saved -> %s (%d layers)", save_path, len(svd_data))
