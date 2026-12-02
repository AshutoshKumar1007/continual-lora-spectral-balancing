"""
LoRA weight extraction, thin QR+SVD decomposition, spectral balancing, and task-boundary operations.

Key mathematical improvements:
  1. Exact rank-r SVD of delta_W = scaling * B @ A via thin QR decomposition:
       B = Q_B R_B, A^T = Q_A R_A  =>  SVD(R_B R_A^T) on (r x r)
     Eliminates (m x n) roundoff noise singular values and reduces storage >100x.
  2. Exact rank-2r SVD of task-increment delta_W_t = W_curr - W_prev via stacked QR+SVD.
  3. True rank-r spectral balancing with target_layers filtering and alpha blending.
  4. Merge-and-reset adapter transitions for O-LoRA (frozen sum of past adapters)
     and reset-to-base transitions for independent single-task oracle evaluation.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _iter_lora_modules(model: Any):
    """Yield (module_name, module) for every PEFT LoRA layer in `model`."""
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            yield name, mod


def _get_adapter_name(mod: Any, adapter_name: str | None = None) -> str:
    if adapter_name is not None:
        return adapter_name
    active = getattr(mod, "active_adapters", None)
    if isinstance(active, (list, tuple)) and active:
        return str(active[0])
    active_single = getattr(mod, "active_adapter", None)
    if isinstance(active_single, str):
        return active_single
    return "default"


def _layer_matches(layer_name: str, target_layers: list[str] | None) -> bool:
    """Check whether `layer_name` matches any target name or sanitized stem."""
    if target_layers is None:
        return True
    layer_stem = layer_name.replace(".", "_")
    return any(tl in layer_name or tl in layer_stem for tl in target_layers)


def extract_lora_matrices(
    model: Any,
    adapter_name: str | None = None,
    live_tensors: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    Extract LoRA A, B matrices and scaling factor from every adapted layer.

    Parameters
    ----------
    adapter_name : str | None
        Adapter to extract. Defaults to the layer's active adapter.
    live_tensors : bool
        If True, returns the live nn.Parameter tensors without detaching
        (required for differentiable regularizers during training).
    """
    matrices: dict[str, dict[str, Any]] = {}
    for name, mod in _iter_lora_modules(model):
        adp = _get_adapter_name(mod, adapter_name)
        if adp not in mod.lora_A or adp not in mod.lora_B:
            continue
        A_param = mod.lora_A[adp].weight
        B_param = mod.lora_B[adp].weight
        scaling = 1.0
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and adp in mod.scaling:
            scaling = float(mod.scaling[adp])

        matrices[name] = {
            "A": A_param if live_tensors else A_param.detach().clone(),
            "B": B_param if live_tensors else B_param.detach().clone(),
            "scaling": scaling,
        }

    if not matrices:
        # Fallback parameter scan (e.g. custom mock modules)
        for name, param in model.named_parameters():
            if ".lora_A." in name and name.endswith(".weight"):
                adp = adapter_name or name.split(".lora_A.")[1].split(".")[0]
                suffix = f".lora_A.{adp}.weight"
                if name.endswith(suffix):
                    key = name[: -len(suffix)]
                    matrices.setdefault(key, {"scaling": 1.0})["A"] = (
                        param if live_tensors else param.detach().clone()
                    )
            elif ".lora_B." in name and name.endswith(".weight"):
                adp = adapter_name or name.split(".lora_B.")[1].split(".")[0]
                suffix = f".lora_B.{adp}.weight"
                if name.endswith(suffix):
                    key = name[: -len(suffix)]
                    matrices.setdefault(key, {"scaling": 1.0})["B"] = (
                        param if live_tensors else param.detach().clone()
                    )

    logger.debug("Extracted LoRA matrices from %d layers", len(matrices))
    return matrices


def _thin_qr_svd(B: torch.Tensor, A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact rank-r economy SVD of (B @ A) via thin QR decompositions.

    For B in R^{m x r} and A in R^{r x n} with r << min(m, n):
        B = Q_B R_B,   A^T = Q_A R_A
        B A = Q_B (R_B R_A^T) Q_A^T
    SVD is performed only on the tiny (r x r) core M = R_B @ R_A.T.
    Returns U (m, r), S (r,), Vh (r, n).
    """
    B_f = B.float()
    A_f = A.float()

    Q_B, R_B = torch.linalg.qr(B_f, mode="reduced")
    Q_A, R_A = torch.linalg.qr(A_f.T, mode="reduced")
    M = R_B @ R_A.T
    U_m, S, Vh_m = torch.linalg.svd(M, full_matrices=False)

    U = Q_B @ U_m
    Vh = Vh_m @ Q_A.T
    return U, S, Vh


def compute_svd(
    lora_matrices: dict[str, dict[str, Any]],
    compute_full: bool = False,
    apply_scaling: bool = True,
    include_delta_w: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    Compute exact rank-r SVD of delta_W = scaling * (B @ A) for each adapted layer.

    When `compute_full=False` (default), uses thin QR+SVD so singular vectors
    have shape (m, r) and (r, n), and `S` has exact length `r` (no zero-padding ghosts).
    """
    svd_results: dict[str, dict[str, Any]] = {}
    for layer_name, mats in lora_matrices.items():
        A = mats["A"].float()
        B = mats["B"].float()
        scaling = float(mats.get("scaling", 1.0)) if apply_scaling else 1.0
        r = int(A.shape[0])

        if compute_full:
            delta_w = scaling * (B @ A)
            U, S, Vh = torch.linalg.svd(delta_w, full_matrices=True)
        else:
            B_scaled = B * scaling
            U, S, Vh = _thin_qr_svd(B_scaled, A)
            delta_w = (B_scaled @ A) if include_delta_w else None

        entry: dict[str, Any] = {
            "U": U,
            "S": S,
            "Vh": Vh,
            "rank": r,
            "scaling": scaling,
        }
        if delta_w is not None:
            entry["delta_w"] = delta_w
        svd_results[layer_name] = entry

    return svd_results


def compute_diff_svd(
    curr_matrices: dict[str, dict[str, Any]],
    prev_matrices: dict[str, dict[str, Any]],
    apply_scaling: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    Compute exact rank-<=2r SVD of per-task difference:
        delta_W_t = s_curr B_curr A_curr - s_prev B_prev A_prev
    without forming dense (m x n) matrices.
    """
    diff_results: dict[str, dict[str, Any]] = {}
    for layer_name, curr in curr_matrices.items():
        A_c = curr["A"].float()
        B_c = curr["B"].float()
        s_c = float(curr.get("scaling", 1.0)) if apply_scaling else 1.0

        if layer_name in prev_matrices:
            prev = prev_matrices[layer_name]
            A_p = prev["A"].to(device=A_c.device, dtype=torch.float32)
            B_p = prev["B"].to(device=B_c.device, dtype=torch.float32)
            s_p = float(prev.get("scaling", 1.0)) if apply_scaling else 1.0
            B_cat = torch.cat([s_c * B_c, -s_p * B_p], dim=1)
            A_cat = torch.cat([A_c, A_p], dim=0)
        else:
            B_cat = s_c * B_c
            A_cat = A_c

        U, S, Vh = _thin_qr_svd(B_cat, A_cat)
        diff_results[layer_name] = {
            "U": U,
            "S": S,
            "Vh": Vh,
            "rank": int(S.shape[0]),
        }
    return diff_results


def spectral_balance(
    model: Any,
    mode: str = "equalize",
    preserve_norm: bool = True,
    target_layers: list[str] | None = None,
    alpha_blend: float = 1.0,
    adapter_name: str | None = None,
) -> dict[str, dict[str, float]]:
    """
    Apply rank-r spectral balancing to LoRA updates in-place.

    For each targeted layer with rank-r SVD (scaling * B @ A) = U diag(S) V^T:
      - If ||delta_W||_F < 1e-8 (e.g. uninitialized B=0), skips safely.
      - Computes target singular values:
            S_target = (||delta_W||_F / sqrt(r)) * 1   (if preserve_norm)
            S_blend  = (1 - alpha_blend) * S + alpha_blend * S_target
      - Refactors back into exact (m, r) and (r, n) LoRA parameters B_new, A_new
        accounting for LoRA `scaling = alpha / r`.
    """
    stats: dict[str, dict[str, float]] = {}

    for layer_name, mod in _iter_lora_modules(model):
        if not _layer_matches(layer_name, target_layers):
            continue

        adp = _get_adapter_name(mod, adapter_name)
        if adp not in mod.lora_A or adp not in mod.lora_B:
            continue

        A_param = mod.lora_A[adp].weight
        B_param = mod.lora_B[adp].weight
        scaling = 1.0
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and adp in mod.scaling:
            scaling = float(mod.scaling[adp])

        with torch.no_grad():
            B_f = B_param.detach().float()
            A_f = A_param.detach().float()
            # Compute SVD of unscaled B @ A (preserving LoRA scaling factor)
            U, S, Vh = _thin_qr_svd(B_f, A_f)
            r = int(A_f.shape[0])

            norm_before = float(torch.linalg.norm(S))
            if norm_before < 1e-8:
                continue

            sir_before = float(S[0] / max(float(S[-1]), 1e-8))

            if mode == "equalize":
                target_val = (norm_before / math.sqrt(r)) if preserve_norm else float(S.mean())
                S_target = torch.full_like(S, target_val)
                S_new = (1.0 - alpha_blend) * S + alpha_blend * S_target
                if preserve_norm:
                    new_norm = float(torch.linalg.norm(S_new))
                    if new_norm > 1e-10:
                        S_new = S_new * (norm_before / new_norm)
            else:
                raise ValueError(f"Unknown balancing mode: {mode}")

            sqrt_s = torch.sqrt(S_new.clamp(min=0.0))
            B_new = (U * sqrt_s.unsqueeze(0)).to(B_param.dtype)
            A_new = (sqrt_s.unsqueeze(1) * Vh).to(A_param.dtype)

            B_param.data.copy_(B_new)
            A_param.data.copy_(A_new)

            norm_after = float(torch.linalg.norm(S_new))
            sir_after = float(S_new[0] / max(float(S_new[-1]), 1e-8))

            stats[layer_name] = {
                "sir_before": sir_before,
                "sir_after": sir_after,
                "norm_before": norm_before * scaling,
                "norm_after": norm_after * scaling,
            }

    logger.debug(
        "Spectral balancing applied to %d layers (mode=%s, alpha=%.2f)",
        len(stats), mode, alpha_blend,
    )
    return stats


def _reset_lora_pair(mod: Any, adapter_name: str) -> None:
    """Reset a single module's LoRA parameters to standard Kaiming-A / zero-B init."""
    A_w = mod.lora_A[adapter_name].weight
    B_w = mod.lora_B[adapter_name].weight
    torch.nn.init.kaiming_uniform_(A_w, a=math.sqrt(5))
    torch.nn.init.zeros_(B_w)


def merge_and_reset_lora(model: Any, adapter_name: str | None = None) -> int:
    """
    Merge current LoRA adapter (scaling * B @ A) into frozen base Linear weights,
    then re-initialize (A, B) fresh for the next task (exact O-LoRA semantics).

    Mathematically preserves:
        W_eff = W_0 + sum_{j<=t} s * B_j A_j
    at O(1) memory and inference cost while freezing all past tasks' updates.
    """
    merged_count = 0
    for name, mod in _iter_lora_modules(model):
        adp = _get_adapter_name(mod, adapter_name)
        if adp not in mod.lora_A or adp not in mod.lora_B:
            continue

        base = getattr(mod, "base_layer", None)
        if base is None or not hasattr(base, "weight") or base.weight.dtype not in (
            torch.float32, torch.float16, torch.bfloat16
        ):
            raise RuntimeError(
                f"Cannot merge LoRA weights into base_layer of {name} (dtype={getattr(getattr(base, 'weight', None), 'dtype', None)}); "
                "use PEFT multi-adapter mode for quantized layers."
            )

        scaling = 1.0
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and adp in mod.scaling:
            scaling = float(mod.scaling[adp])

        with torch.no_grad():
            A_f = mod.lora_A[adp].weight.detach().float()
            B_f = mod.lora_B[adp].weight.detach().float()
            delta = (scaling * (B_f @ A_f)).to(base.weight.dtype)
            base.weight.data.add_(delta)
            _reset_lora_pair(mod, adp)
        merged_count += 1

    logger.info("Merged and reset %d LoRA layers for next O-LoRA task", merged_count)
    return merged_count


def reset_lora_weights(model: Any, adapter_name: str | None = None) -> int:
    """Reset LoRA (A, B) to fresh init WITHOUT merging (used for independent oracle tasks)."""
    count = 0
    for _, mod in _iter_lora_modules(model):
        adp = _get_adapter_name(mod, adapter_name)
        if adp in mod.lora_A and adp in mod.lora_B:
            with torch.no_grad():
                _reset_lora_pair(mod, adp)
            count += 1
    return count


def merge_lora_weights(model: Any) -> Any:
    """Merge LoRA adapters into base model weights and return unwrapped model."""
    merged = model.merge_and_unload()
    logger.info("LoRA weights merged into base model")
    return merged
