"""
Core continual-learning training loop.

Supports:
  - zeroshot : pretrained evaluation baseline (true a_{0,j} for FWT)
  - oracle   : independent per-task LoRA from W_0 (plasticity upper bound)
  - seqft    : sequential shared LoRA fine-tuning
  - olora    : frozen past adapters (via exact merge-and-reset) + OrthoRegularizer
  - spectral_reg / post_equalize : Phase 3 spectral balancing interventions
  - Lightweight CKA representation drift probes on held-out samples
"""

from __future__ import annotations

import logging
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.analysis.cka import linear_cka
from src.data.benchmark import CLBenchmark, normalize_answer
from src.models.lora_model import get_lora_config
from src.models.lora_utils import (
    extract_lora_matrices,
    merge_and_reset_lora,
    reset_lora_weights,
)
from src.training.orthogonal import OrthoRegularizer
from src.training.spectral_balance import SpectralBalanceCallback, SpectralRegularizer
from src.utils.logging import MetricLogger
from src.utils.metrics import compute_cl_metrics

logger = logging.getLogger(__name__)


class CLTrainer:
    """Continual Learning trainer for sequential NLP task adaptation."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        benchmark: CLBenchmark,
        config: dict,
        callbacks: list | None = None,
        device: str | torch.device | None = None,
        output_dir: str | Path = "experiments",
        baseline_accs: np.ndarray | None = None,
        oracle_accs: np.ndarray | None = None,
    ):
        compute_cfg = config.get("compute", {})
        if device is None:
            cfg_device = str(compute_cfg.get("device", "auto"))
            if cfg_device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = cfg_device
        self.device = torch.device(device)
        self.num_workers = int(compute_cfg.get("num_workers", 0))
        self.pin_memory = bool(compute_cfg.get("pin_memory", False)) and (self.device.type == "cuda")
        if self.device.type == "cuda":
            allow_tf32 = bool(compute_cfg.get("allow_tf32", True))
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.backends.cudnn.allow_tf32 = allow_tf32

        self.is_quantized = bool(
            getattr(model, "is_loaded_in_4bit", False)
            or getattr(model, "is_loaded_in_8bit", False)
        )
        self.model = model if self.is_quantized else model.to(self.device)
        self.tokenizer = tokenizer
        self.benchmark = benchmark
        self.config = config
        self.callbacks = callbacks or []
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.baseline_accs = baseline_accs
        self.oracle_accs = oracle_accs

        train_cfg = config.get("training", {})
        self.batch_size = int(
            train_cfg.get("batch_size", train_cfg.get("per_device_batch_size", 8))
        )
        self.eval_batch_size = int(train_cfg.get("eval_batch_size", self.batch_size * 2))
        self.grad_accum = int(train_cfg.get("gradient_accumulation_steps", 2))
        self.epochs_per_task = int(
            train_cfg.get("num_epochs", train_cfg.get("epochs_per_task", 3))
        )
        self.lr = float(train_cfg.get("learning_rate", 3e-4))
        self.weight_decay = float(train_cfg.get("weight_decay", 0.01))
        self.warmup_ratio = float(train_cfg.get("warmup_ratio", 0.06))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        self.eval_max_new_tokens = int(train_cfg.get("eval_max_new_tokens", 16))
        self.model_type = config.get("model", {}).get("type", "seq2seq")

        dtype_str = str(config.get("model", {}).get("dtype", "float32")).lower()
        if self.device.type == "cuda" and dtype_str in ("float16", "fp16"):
            self.amp_dtype: torch.dtype | None = torch.float16
        elif (
            self.device.type == "cuda"
            and dtype_str in ("bfloat16", "bf16")
            and torch.cuda.is_bf16_supported()
        ):
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = None
        self.use_grad_scaler = self.amp_dtype == torch.float16

        self.num_tasks = len(benchmark)
        self.acc_matrix = np.zeros((self.num_tasks, self.num_tasks), dtype=float)
        self.last_epoch_loss: float = float("inf")
        self.optimizer: torch.optim.Optimizer | None = None
        self.active_adapter_name: str = "default"

        # Method configuration
        method_cfg = config.get("method", {})
        self.method_name = method_cfg.get("name", "seqft")
        self.ortho_reg = OrthoRegularizer(
            lambda_orth=float(method_cfg.get("lambda_orth", 0.5)),
            lambda_l2=float(method_cfg.get("lambda_l2", 0.0)),
            ortho_norm=str(method_cfg.get("ortho_norm", "l1")),
        )
        self.orthogonal_init = bool(method_cfg.get("orthogonal_init", False))

        sb_cfg = config.get("spectral_balance", {})
        sb_enabled = bool(sb_cfg.get("enabled", False))
        sb_mode = sb_cfg.get("mode", "none")
        if sb_enabled and sb_mode == "spectral_reg":
            self.spec_reg: SpectralRegularizer | None = SpectralRegularizer(
                lambda_spec=float(sb_cfg.get("lambda_spec", 0.5)),
                target_layers=sb_cfg.get("target_layers"),
            )
        else:
            self.spec_reg = None

        # CKA probe configuration
        cka_cfg = config.get("cka", {})
        self.cka_enabled = bool(cka_cfg.get("enabled", False))
        self.cka_probe_samples = int(cka_cfg.get("num_probe_samples", 128))
        self._cka_baselines: dict[str, dict[str, np.ndarray]] = {}
        self.cka_drift_history: list[dict[str, dict[str, float]]] = []

    def train(self) -> dict:
        """Run the full continual-learning training & evaluation loop."""
        logger.info("=" * 60)
        logger.info("Starting CL training (%s): %d tasks", self.method_name, self.num_tasks)
        logger.info("=" * 60)

        run_start = time.time()
        metric_logger = MetricLogger(
            run_name=f"train_{self.method_name}",
            log_dir=self.output_dir / "logs",
        )
        all_eval_datasets: dict[str, Any] = {}
        zeroshot_accs = np.zeros(self.num_tasks, dtype=float)

        try:
            # Evaluate zero-shot accuracy upfront if method == "zeroshot" or if configured
            tasks_data = list(self.benchmark)
            for idx, task_name, _, eval_ds in tasks_data:
                all_eval_datasets[task_name] = eval_ds

            if self.method_name == "zeroshot":
                for eval_idx, (eval_name, eval_dataset) in enumerate(all_eval_datasets.items()):
                    acc = self._evaluate(eval_dataset)
                    for row in range(eval_idx, self.num_tasks):
                        self.acc_matrix[row, eval_idx] = acc
                    zeroshot_accs[eval_idx] = acc
                    logger.info("  Zero-shot %s: %.4f", eval_name, acc)
                metrics = compute_cl_metrics(self.acc_matrix, baseline_accs=zeroshot_accs)
                metrics["elapsed_seconds"] = float(time.time() - run_start)
                np.save(self.output_dir / "acc_matrix.npy", self.acc_matrix)
                return metrics

            for task_idx, task_name, train_ds, eval_ds in tasks_data:
                logger.info(
                    "\n%s TASK %d/%d: %s %s",
                    "=" * 20, task_idx + 1, self.num_tasks, task_name, "=" * 20,
                )

                if task_idx > 0:
                    self._transition_to_next_task(task_idx)

                for cb in self.callbacks:
                    cb.on_task_start(self, task_idx, task_name)

                self._train_task(task_idx, task_name, train_ds, metric_logger)

                # Evaluate on seen tasks (for oracle, only evaluate current independent task)
                eval_items = list(all_eval_datasets.items())
                if self.method_name == "oracle":
                    acc = self._evaluate(eval_ds)
                    self.acc_matrix[task_idx, task_idx] = acc
                    logger.info("  Oracle Eval task %s: %.4f", task_name, acc)
                else:
                    for eval_idx in range(task_idx + 1):
                        eval_name, eval_dataset = eval_items[eval_idx]
                        acc = self._evaluate(eval_dataset)
                        self.acc_matrix[task_idx, eval_idx] = acc
                        logger.info("  Eval task %s: %.4f", eval_name, acc)

                # Lightweight CKA representation drift probe
                if self.cka_enabled and self.method_name not in ("oracle", "zeroshot"):
                    self._update_cka_drift(task_idx, task_name, eval_items[: task_idx + 1])

                for cb in self.callbacks:
                    cb.on_task_end(self, task_idx, task_name)

                self._save_checkpoint(task_idx, task_name)

            # Save final oracle vector if oracle mode
            if self.method_name == "oracle":
                self.oracle_accs = np.diag(self.acc_matrix).copy()

            metrics = compute_cl_metrics(
                self.acc_matrix,
                baseline_accs=self.baseline_accs,
                oracle_accs=self.oracle_accs,
            )
            metrics["elapsed_seconds"] = float(time.time() - run_start)

            logger.info("\n" + "=" * 40)
            logger.info("FINAL CL METRICS (%s):", self.method_name)
            logger.info("  Average Accuracy (AA): %.4f", metrics["AA"])
            logger.info("  Backward Transfer (BWT): %.4f", metrics["BWT"])
            logger.info("  Forward Transfer (FWT): %.4f", metrics["FWT"])
            logger.info("  Elapsed: %.1fs", metrics["elapsed_seconds"])
            logger.info("=" * 40)

            np.save(self.output_dir / "acc_matrix.npy", self.acc_matrix)
            if self.cka_drift_history:
                import json
                with open(self.output_dir / "cka_drift.json", "w") as f:
                    json.dump(self.cka_drift_history, f, indent=2)

            return metrics
        finally:
            metric_logger.close()

    def _transition_to_next_task(self, task_idx: int) -> None:
        """Prepare adapter state when advancing from task `task_idx - 1` to `task_idx`."""
        if self.method_name == "olora":
            prev_mats = extract_lora_matrices(
                self.model, adapter_name=self.active_adapter_name, live_tensors=False
            )
            self.ortho_reg.register_task(prev_mats)

            if not self.is_quantized:
                merge_and_reset_lora(self.model, adapter_name=self.active_adapter_name)
            else:
                # Multi-adapter fallback for 4-bit/8-bit QLoRA where base weights cannot be merged in-place
                new_adp = f"task_{task_idx}"
                lora_cfg = get_lora_config(self.config)
                self.model.add_adapter(new_adp, lora_cfg)
                for name, param in self.model.named_parameters():
                    if ".lora_" in name:
                        param.requires_grad = (f".{new_adp}." in name)
                all_adps = ["default"] + [f"task_{j}" for j in range(1, task_idx + 1)]
                self.model.base_model.set_adapter(all_adps)
                self.active_adapter_name = new_adp

            if self.orthogonal_init:
                self.ortho_reg.project_orthogonal_init(
                    self.model, adapter_name=self.active_adapter_name
                )
        elif self.method_name == "oracle":
            reset_lora_weights(self.model, adapter_name=self.active_adapter_name)

    def _train_task(
        self,
        task_idx: int,
        task_name: str,
        train_ds: Any,
        metric_logger: MetricLogger,
    ) -> None:
        """Train on a single task."""
        dataloader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
        if len(dataloader) == 0:
            raise ValueError(f"Empty dataloader for task {task_name}")

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("No trainable parameters found in model")

        optimizer = torch.optim.AdamW(
            trainable_params, lr=self.lr, weight_decay=self.weight_decay
        )
        self.optimizer = optimizer

        steps_per_epoch = math.ceil(len(dataloader) / self.grad_accum)
        total_steps = max(1, steps_per_epoch * self.epochs_per_task)
        warmup_steps = int(total_steps * self.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        scaler = torch.amp.GradScaler("cuda", enabled=self.use_grad_scaler) if hasattr(
            torch, "amp"
        ) and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=self.use_grad_scaler)

        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        global_step = 0
        num_batches = len(dataloader)

        for epoch in range(self.epochs_per_task):
            epoch_loss = 0.0
            epoch_ortho_loss = 0.0
            epoch_spec_loss = 0.0
            epoch_start = time.time()
            accum_counter = 0

            for batch_idx, batch in enumerate(dataloader):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                # Calculate exact divisor for this accumulation window (handles tail window cleanly)
                if accum_counter == 0:
                    remaining = num_batches - batch_idx
                    window_size = min(self.grad_accum, remaining)

                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=self.amp_dtype)
                    if self.amp_dtype is not None
                    else nullcontext()
                )
                with amp_ctx:
                    outputs = self.model(**batch)
                    task_loss = outputs.loss

                # Regularizers computed in fp32 on live LoRA weights
                reg_loss = torch.tensor(0.0, device=self.device, dtype=torch.float32)
                need_live = (
                    (self.method_name == "olora" and (task_idx > 0 or self.ortho_reg.lambda_l2 > 0))
                    or (self.spec_reg is not None)
                )
                if need_live:
                    live_mats = extract_lora_matrices(
                        self.model, adapter_name=self.active_adapter_name, live_tensors=True
                    )
                    if self.method_name == "olora":
                        o_loss = self.ortho_reg.compute_loss(live_mats, device=self.device)
                        reg_loss = reg_loss + o_loss
                        epoch_ortho_loss += float(o_loss.detach())
                    if self.spec_reg is not None:
                        s_loss = self.spec_reg.compute_loss(live_mats, device=self.device)
                        reg_loss = reg_loss + s_loss
                        epoch_spec_loss += float(s_loss.detach())

                total_loss = task_loss.float() + reg_loss
                scaled_loss = total_loss / float(window_size)
                scaler.scale(scaled_loss).backward()
                accum_counter += 1
                epoch_loss += float(task_loss.detach())

                is_window_end = (accum_counter == window_size) or (batch_idx + 1 == num_batches)
                if is_window_end:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                    scale_before = scaler.get_scale() if self.use_grad_scaler else 1.0
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if not self.use_grad_scaler or scaler.get_scale() >= scale_before:
                        scheduler.step()
                    global_step += 1
                    accum_counter = 0

                    for cb in self.callbacks:
                        cb.on_step(self, task_idx, global_step)

            avg_loss = epoch_loss / max(num_batches, 1)
            self.last_epoch_loss = avg_loss
            elapsed = time.time() - epoch_start
            logger.info(
                "  Epoch %d/%d — task_loss: %.4f | ortho: %.4f | spec: %.4f (%.1fs)",
                epoch + 1, self.epochs_per_task,
                avg_loss,
                epoch_ortho_loss / max(num_batches, 1),
                epoch_spec_loss / max(num_batches, 1),
                elapsed,
            )
            metric_logger.log(
                step=global_step,
                phase=f"task_{task_idx}_{task_name}_epoch_{epoch}",
                task_loss=avg_loss,
                ortho_loss=epoch_ortho_loss / max(num_batches, 1),
                spec_loss=epoch_spec_loss / max(num_batches, 1),
            )

            for cb in self.callbacks:
                cb.on_epoch_end(self, task_idx, epoch)

        # Apply task-end discrete spectral balancing before evaluation/extraction
        for cb in self.callbacks:
            if isinstance(cb, SpectralBalanceCallback) and cb.frequency == "task":
                cb._apply(self)

        self.optimizer = None

    @torch.no_grad()
    def _evaluate(self, eval_ds: Any) -> float:
        """Evaluate generation exact-match accuracy on a held-out task dataset."""
        self.model.eval()
        dataloader = DataLoader(
            eval_ds,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id or 0

        correct = 0
        total = 0

        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].clone()
            labels[labels == -100] = pad_id

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": self.eval_max_new_tokens,
            }
            if self.model_type == "causal":
                gen_kwargs["pad_token_id"] = pad_id

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=self.amp_dtype)
                if self.amp_dtype is not None
                else nullcontext()
            )
            with amp_ctx:
                outputs = self.model.generate(**gen_kwargs)
            if self.model_type == "causal":
                outputs = outputs[:, input_ids.shape[1] :]

            preds = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            targets = self.tokenizer.batch_decode(labels, skip_special_tokens=True)

            for pred, target in zip(preds, targets):
                if normalize_answer(pred) == normalize_answer(target):
                    correct += 1
                total += 1

        self.model.train()
        return correct / max(total, 1)

    @torch.no_grad()
    def _update_cka_drift(
        self,
        task_idx: int,
        current_task_name: str,
        seen_eval_items: list[tuple[str, Any]],
    ) -> None:
        """
        Capture mean-pooled encoder/hidden representations on a fixed probe batch
        for each seen task and measure linear CKA drift relative to when each task
        was first learned.
        """
        self.model.eval()
        drift_record: dict[str, dict[str, float]] = {}

        for seen_idx, (seen_name, seen_ds) in enumerate(seen_eval_items):
            n_probe = min(self.cka_probe_samples, len(seen_ds))
            if n_probe < 4:
                continue
            probe_loader = DataLoader(
                seen_ds.select(range(n_probe)),
                batch_size=self.eval_batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
            )
            layer_chunks: dict[str, list[np.ndarray]] = {}

            for batch in probe_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=self.amp_dtype)
                    if self.amp_dtype is not None
                    else nullcontext()
                )
                with amp_ctx:
                    if self.model_type == "seq2seq":
                        encoder = self.model.get_encoder()
                        enc_out = encoder(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            output_hidden_states=True,
                            return_dict=True,
                        )
                        hidden_states = enc_out.hidden_states
                    else:
                        out = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            output_hidden_states=True,
                            return_dict=True,
                        )
                        hidden_states = out.hidden_states

                # Probe ~4 evenly spaced blocks across depth
                n_layers = len(hidden_states) - 1
                probe_indices = sorted(set([1, max(1, n_layers // 3), max(1, 2 * n_layers // 3), n_layers]))
                mask_f = attention_mask.unsqueeze(-1).float()
                denom = mask_f.sum(dim=1).clamp(min=1.0)
                for li in probe_indices:
                    pooled = (hidden_states[li].float() * mask_f).sum(dim=1) / denom
                    key = f"block_{li}"
                    layer_chunks.setdefault(key, []).append(pooled.cpu().numpy())

            reps = {k: np.concatenate(v, axis=0) for k, v in layer_chunks.items()}
            if seen_idx == task_idx:
                self._cka_baselines[seen_name] = reps
                drift_record[seen_name] = {k: 1.0 for k in reps}
            elif seen_name in self._cka_baselines:
                base_reps = self._cka_baselines[seen_name]
                drift_record[seen_name] = {
                    k: linear_cka(base_reps[k], reps[k]) for k in reps if k in base_reps
                }

        self.cka_drift_history.append({
            "after_task_idx": task_idx,
            "after_task_name": current_task_name,
            "cka_similarity": drift_record,
        })
        self.model.train()

    def _save_checkpoint(self, task_idx: int, task_name: str) -> None:
        """Save PEFT adapter checkpoint after each task."""
        import json

        ckpt_dir = self.output_dir / "checkpoints" / f"task_{task_idx}_{task_name}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(ckpt_dir))
        if self.method_name == "olora" and not self.is_quantized:
            with open(ckpt_dir / "adapter_note.json", "w") as f:
                json.dump(
                    {
                        "method": "olora",
                        "task_idx": task_idx,
                        "task_name": task_name,
                        "note": "Contains task_t adapter; prior tasks 0..t-1 are merged in base weights and saved in spectral_data/*_AB.pt.",
                    },
                    f,
                    indent=2,
                )
        logger.info("  Checkpoint saved -> %s", ckpt_dir)
