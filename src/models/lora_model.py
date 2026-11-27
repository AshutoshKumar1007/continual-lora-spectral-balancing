"""
Model construction: Seq2Seq (T5) + LoRA and Causal LM (LLaMA-2) + QLoRA (via PEFT).

All precision, quantization, and gradient-checkpointing specifications are
driven strictly by the resolved YAML configuration.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)


def get_lora_config(config: dict) -> LoraConfig:
    """Build a PEFT LoraConfig from the YAML config dict."""
    lora_cfg = config["lora"]
    model_type = config.get("model", {}).get("type", "seq2seq")
    task_type = TaskType.SEQ_2_SEQ_LM if model_type == "seq2seq" else TaskType.CAUSAL_LM

    rank = lora_cfg.get("r", lora_cfg.get("rank", 8))

    return LoraConfig(
        r=int(rank),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(lora_cfg.get("target_modules", ["q", "v"])),
        task_type=task_type,
        bias=lora_cfg.get("bias", "none"),
    )


def _resolve_dtype(config: dict) -> torch.dtype:
    """Resolve model dtype from config with hardware capability safety check."""
    model_cfg = config.get("model", {})
    dtype_str = model_cfg.get("dtype")
    if dtype_str is None:
        fp16 = model_cfg.get("fp16", config.get("training", {}).get("fp16", False))
        dtype_str = "float16" if fp16 else "float32"

    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    dtype = mapping.get(str(dtype_str).lower(), torch.float32)

    if dtype == torch.bfloat16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        logger.warning("bfloat16 requested in config, but device lacks native bf16; falling back to float32")
        dtype = torch.float32

    if dtype == torch.float16 and "t5" in model_cfg.get("name", "").lower():
        logger.warning(
            "T5 models are prone to fp16 overflow/NaN; float32 or bfloat16 is recommended in config"
        )

    return dtype


def _build_t5(config: dict) -> tuple[Any, Any]:
    """Build Seq2Seq model (e.g. T5-large) with LoRA."""
    model_cfg = config["model"]
    model_name = model_cfg["name"]
    dtype = _resolve_dtype(config)

    logger.info("Loading %s (dtype=%s)", model_name, dtype)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if model_cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    lora_config = get_lora_config(config)
    model = get_peft_model(model, lora_config)

    # Keep trainable LoRA adapters in float32 under low-precision base weights for optimizer stability
    if dtype in (torch.float16, torch.bfloat16):
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    model.print_trainable_parameters()
    return model, tokenizer


def _build_llama_qlora(config: dict) -> tuple[Any, Any]:
    """Build causal LLM (e.g. LLaMA-2-7B) with QLoRA (or full/bf16 LoRA per config)."""
    model_cfg = config["model"]
    model_name = model_cfg["name"]
    quant_cfg = model_cfg.get("quantization", {})
    compute_dtype = _resolve_dtype(config)
    if compute_dtype == torch.float32:
        # 4-bit QLoRA compute dtype should be fp16 or bf16 when quantized
        compute_dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else torch.float16
        )

    use_quant = bool(quant_cfg.get("enabled", True))
    if use_quant:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg.get("quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=quant_cfg.get("double_quant", True),
        )
        logger.info("Loading %s with 4-bit QLoRA (compute_dtype=%s)", model_name, compute_dtype)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=config.get("compute", {}).get("device_map", "auto"),
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=model_cfg.get("gradient_checkpointing", True),
        )
    else:
        dtype = _resolve_dtype(config)
        logger.info("Loading %s (dtype=%s, unquantized)", model_name, dtype)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        if model_cfg.get("gradient_checkpointing", False):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    lora_config = get_lora_config(config)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def build_model(config: dict) -> tuple[Any, Any]:
    """Build (peft_model, tokenizer) from config."""
    model_type = config.get("model", {}).get("type", "seq2seq")
    if model_type == "seq2seq":
        return _build_t5(config)
    if model_type == "causal":
        return _build_llama_qlora(config)
    raise ValueError(f"Unknown model type: {model_type}")
