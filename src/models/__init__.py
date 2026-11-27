"""
Model construction and LoRA utilities.

Requires torch + transformers + peft — imported lazily so that
analysis-only code paths don't pull in GPU dependencies.
"""


def __getattr__(name):
    if name in ("build_model", "get_lora_config"):
        from src.models.lora_model import build_model, get_lora_config
        return locals()[name]
    if name in (
        "extract_lora_matrices",
        "compute_svd",
        "compute_diff_svd",
        "spectral_balance",
        "merge_and_reset_lora",
        "reset_lora_weights",
        "merge_lora_weights",
    ):
        from src.models import lora_utils
        return getattr(lora_utils, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "build_model",
    "get_lora_config",
    "extract_lora_matrices",
    "compute_svd",
    "compute_diff_svd",
    "spectral_balance",
    "merge_and_reset_lora",
    "reset_lora_weights",
    "merge_lora_weights",
]
