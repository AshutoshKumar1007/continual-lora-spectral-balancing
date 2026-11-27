"""
General-purpose training callbacks.

Handles logging, checkpointing, metric tracking, and early stopping.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class BaseCallback:
    """Base class — override what you need."""

    def on_task_start(self, trainer: Any, task_idx: int, task_name: str) -> None:
        pass

    def on_task_end(self, trainer: Any, task_idx: int, task_name: str) -> None:
        pass

    def on_step(self, trainer: Any, task_idx: int, global_step: int) -> None:
        pass

    def on_epoch_end(self, trainer: Any, task_idx: int, epoch: int) -> None:
        pass


class MetricTrackingCallback(BaseCallback):
    """Track and save accuracy matrix + CL metrics after each task."""

    def __init__(self, output_dir: str | Path = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def on_task_end(self, trainer: Any, task_idx: int, task_name: str) -> None:
        from src.utils.metrics import average_accuracy_at_step, compute_cl_metrics

        partial = trainer.acc_matrix[: task_idx + 1, : task_idx + 1]
        aa_running = average_accuracy_at_step(trainer.acc_matrix, task_idx)

        summary: dict[str, Any] = {
            "task_idx": task_idx,
            "task_name": task_name,
            "aa_running": float(aa_running),
            "acc_matrix_partial": partial.tolist(),
        }

        if task_idx == trainer.num_tasks - 1:
            summary["final_metrics"] = compute_cl_metrics(
                trainer.acc_matrix,
                baseline_accs=getattr(trainer, "baseline_accs", None),
                oracle_accs=getattr(trainer, "oracle_accs", None),
            )

        path = self.output_dir / f"metrics_after_task_{task_idx}.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("  Metrics saved -> %s", path)


class EarlyStopCallback(BaseCallback):
    """Monitor per-epoch task loss and track plateau state."""

    def __init__(self, patience: int = 2, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self._best_loss = float("inf")
        self._no_improve_count = 0
        self.should_stop = False

    def on_task_start(self, trainer: Any, task_idx: int, task_name: str) -> None:
        self._best_loss = float("inf")
        self._no_improve_count = 0
        self.should_stop = False

    def on_epoch_end(self, trainer: Any, task_idx: int, epoch: int) -> None:
        loss = getattr(trainer, "last_epoch_loss", float("inf"))
        if loss < self._best_loss - self.min_delta:
            self._best_loss = loss
            self._no_improve_count = 0
        else:
            self._no_improve_count += 1
            if self._no_improve_count >= self.patience:
                self.should_stop = True
                logger.info("EarlyStopCallback triggered at epoch %d (loss=%.4f)", epoch + 1, loss)


class LoggingCallback(BaseCallback):
    """Pretty-print progress to the logger."""

    def on_task_start(self, trainer: Any, task_idx: int, task_name: str) -> None:
        logger.info("\n+------------------------------------------+")
        logger.info("|  Task %d/%d: %-30s  |", task_idx + 1, trainer.num_tasks, task_name)
        logger.info("+------------------------------------------+")

    def on_task_end(self, trainer: Any, task_idx: int, task_name: str) -> None:
        from src.utils.metrics import average_accuracy_at_step

        aa = average_accuracy_at_step(trainer.acc_matrix, task_idx)
        logger.info("  Task %s complete — running AA: %.4f", task_name, aa)
