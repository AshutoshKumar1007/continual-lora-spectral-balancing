#!/usr/bin/env python3
"""
Phase 4: Extended Validation

1. 15-task benchmark (`large_15task`) with best Phase 3 config + baselines
2. Optional LLaMA-2-7B QLoRA validation on 4-task benchmark
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.benchmark import CLBenchmark
from src.models.lora_model import build_model
from src.training.callbacks import LoggingCallback, MetricTrackingCallback
from src.training.spectral_balance import (
    SpectralBalanceCallback,
    SpectralExtractionCallback,
)
from src.training.trainer import CLTrainer
from src.utils.config import load_config, save_config
from src.utils.logging import dump_environment, setup_logging
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def find_best_phase3_config(phase3_dir: Path) -> dict:
    """Select the highest-AA balanced configuration from Phase 3 results."""
    results_file = phase3_dir / "phase3_all_results.json"
    if not results_file.exists():
        logger.warning("No Phase 3 results found at %s; using spectral_reg defaults", results_file)
        return {
            "method": "olora",
            "balance": True,
            "balance_mode": "spectral_reg",
            "lambda_spec": 0.5,
            "balance_frequency": "epoch",
            "target_layers": None,
        }

    with open(results_file) as f:
        all_results = json.load(f)

    balanced = [r for r in all_results if r.get("balance", False)] or all_results
    groups: dict[str, list[float]] = {}
    rep_map: dict[str, dict] = {}
    for r in balanced:
        key = (
            f"{r['method']}_{r.get('balance_mode', 'spectral_reg')}_"
            f"{r.get('lambda_spec')}_{r.get('balance_frequency')}_{r.get('layer_tag', 'all')}"
        )
        groups.setdefault(key, []).append(r["metrics"]["AA"])
        rep_map[key] = r

    best_key = max(groups, key=lambda k: float(np.mean(groups[k])))
    best = rep_map[best_key]
    logger.info("Best Phase 3 config: %s (AA=%.4f)", best_key, float(np.mean(groups[best_key])))

    return {
        "method": best["method"],
        "balance": best.get("balance", True),
        "balance_mode": best.get("balance_mode", "spectral_reg"),
        "lambda_spec": best.get("lambda_spec", 0.5),
        "balance_frequency": best.get("balance_frequency", "epoch"),
        "target_layers": best.get("target_layers"),
    }


def _configure_balancing(config: dict, best_config: dict) -> list:
    mode = best_config.get("balance_mode", "none")
    if not best_config.get("balance", False) or mode == "none":
        config["spectral_balance"] = {"enabled": False, "mode": "none"}
        return []

    sb = copy.deepcopy(config.get("spectral_balance", {}))
    sb["enabled"] = True
    sb["mode"] = mode
    sb["target_layers"] = best_config.get("target_layers")
    if mode == "spectral_reg":
        sb["lambda_spec"] = float(best_config.get("lambda_spec") or 0.5)
        config["spectral_balance"] = sb
        return []

    freq = best_config.get("balance_frequency") or "epoch"
    sb["frequency"] = freq
    config["spectral_balance"] = sb
    return [
        SpectralBalanceCallback(
            frequency=freq,
            mode="equalize",
            preserve_norm=bool(sb.get("preserve_norm", True)),
            reset_optimizer_state=bool(sb.get("reset_optimizer_state", True)),
            target_layers=best_config.get("target_layers"),
        )
    ]


def run_extended(
    base_config: dict,
    run_cfg: dict,
    seed: int,
    order_idx: int,
    output_root: str,
    skip_existing: bool = False,
) -> dict:
    """Single 15-task extended run."""
    config = copy.deepcopy(base_config)
    config.setdefault("project", {})["seed"] = seed

    method = run_cfg["method"]
    mode = run_cfg.get("balance_mode", "none") if run_cfg.get("balance", False) else "none"
    run_name = f"extended_{method}_{mode}_order{order_idx}_seed{seed}"
    output_dir = Path(output_root) / run_name
    results_path = output_dir / "final_results.json"

    if skip_existing and results_path.exists():
        with open(results_path) as f:
            print(f"  Skipping existing completed run: {run_name}")
            return json.load(f)

    set_seed(seed)
    log = setup_logging(run_name, log_dir=output_dir / "logs")
    log.info("Phase 4 extended run: %s", run_name)

    config["benchmark"]["name"] = "large_15task"
    m_cfg = config.get("method_configs", {}).get(method, {}).get("orthogonal", {})
    config["method"] = {
        "name": method,
        "lambda_orth": float(m_cfg.get("lambda_orth", 0.5)) if method == "olora" else 0.0,
    }

    extra_cbs = _configure_balancing(config, run_cfg)
    model, tokenizer = build_model(config)
    benchmark = CLBenchmark(config, tokenizer, order_idx=order_idx)

    callbacks = [
        LoggingCallback(),
        MetricTrackingCallback(output_dir=output_dir / "results"),
        SpectralExtractionCallback(save_dir=str(output_dir / "spectral_data")),
        *extra_cbs,
    ]

    trainer = CLTrainer(
        model=model,
        tokenizer=tokenizer,
        benchmark=benchmark,
        config=config,
        callbacks=callbacks,
        output_dir=output_dir,
    )
    metrics = trainer.train()

    results = {
        "run_name": run_name,
        "phase": "extended_15task",
        "method": method,
        "balance_mode": mode,
        "order_idx": order_idx,
        "seed": seed,
        "metrics": metrics,
        "acc_matrix": trainer.acc_matrix.tolist(),
    }
    with open(output_dir / "final_results.json", "w") as f:
        json.dump(results, f, indent=2)
    save_config(config, output_dir / "resolved_config.yaml")
    dump_environment(output_dir / "env.json")
    return results


def run_llama(
    base_config: dict,
    best_config: dict,
    seed: int,
    order_idx: int,
    output_root: str,
) -> dict:
    """LLaMA-2-7B QLoRA validation on standard_cl_4task benchmark."""
    config = copy.deepcopy(base_config)
    config.setdefault("project", {})["seed"] = seed

    run_name = f"llama_qlora_order{order_idx}_seed{seed}"
    output_dir = Path(output_root) / run_name

    set_seed(seed)
    log = setup_logging(run_name, log_dir=output_dir / "logs")
    log.info("Phase 4 LLaMA run: %s", run_name)

    llama_ext = config.get("llama_extension", {})
    config["model"] = copy.deepcopy(llama_ext.get("model", config["model"]))
    config["lora"] = copy.deepcopy(llama_ext.get("lora", config["lora"]))
    for k, v in llama_ext.get("training", {}).items():
        config["training"][k] = v
    config["benchmark"]["name"] = "standard_cl_4task"

    method = best_config["method"]
    config["method"] = {"name": method, "lambda_orth": 0.5 if method == "olora" else 0.0}
    extra_cbs = _configure_balancing(config, best_config)

    model, tokenizer = build_model(config)
    benchmark = CLBenchmark(config, tokenizer, order_idx=order_idx)

    callbacks = [
        LoggingCallback(),
        MetricTrackingCallback(output_dir=output_dir / "results"),
        SpectralExtractionCallback(save_dir=str(output_dir / "spectral_data")),
        *extra_cbs,
    ]

    trainer = CLTrainer(
        model=model,
        tokenizer=tokenizer,
        benchmark=benchmark,
        config=config,
        callbacks=callbacks,
        output_dir=output_dir,
    )
    metrics = trainer.train()

    results = {
        "run_name": run_name,
        "phase": "llama_qlora",
        "metrics": metrics,
        "acc_matrix": trainer.acc_matrix.tolist(),
    }
    with open(output_dir / "final_results.json", "w") as f:
        json.dump(results, f, indent=2)
    save_config(config, output_dir / "resolved_config.yaml")
    dump_environment(output_dir / "env.json")
    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Extended Validation")
    parser.add_argument("--config", default="configs/phase4_extended.yaml")
    parser.add_argument("--compute", default=None, help="Optional compute overlay YAML (e.g. configs/compute/l40s_48gb.yaml)")
    parser.add_argument("--device", default=None, help="Override compute.device (e.g. cuda:0, cpu)")
    parser.add_argument("--phase3-dir", default="experiments/phase3_intervention")
    parser.add_argument("--best-config", default=None, help="JSON file with best config")
    parser.add_argument("--llama", action="store_true", help="Include LLaMA-2 QLoRA run")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--order", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true", help="Resume: skip completed runs")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = load_config(args.config, compute_path=args.compute)
    if args.device:
        config.setdefault("compute", {})["device"] = args.device
    output_root = args.output or config.get("output", {}).get("results_dir", "experiments/phase4_extended")
    Path(output_root).mkdir(parents=True, exist_ok=True)
    setup_logging("phase4", log_dir=output_root)

    if args.best_config:
        with open(args.best_config) as f:
            best_config = json.load(f)
    else:
        best_config = find_best_phase3_config(Path(args.phase3_dir))

    seeds = [args.seed] if args.seed is not None else list(config.get("run_matrix", {}).get("seeds", [42]))
    orders = [args.order] if args.order is not None else list(config.get("run_matrix", {}).get("orders", [0]))

    matrix_methods = list(config.get("run_matrix", {}).get("methods", ["seqft", "olora", "olora_balanced_best"]))
    run_specs = []
    for m in matrix_methods:
        if m == "seqft":
            run_specs.append({"method": "seqft", "balance": False, "balance_mode": "none"})
        elif m == "olora":
            run_specs.append({"method": "olora", "balance": False, "balance_mode": "none"})
        elif m == "olora_balanced_best":
            run_specs.append(best_config)

    all_results = []
    for spec in run_specs:
        for order in orders:
            for seed in seeds:
                all_results.append(
                    run_extended(config, spec, seed, order, output_root, skip_existing=args.skip_existing)
                )

    if args.llama:
        for seed in seeds[:1]:
            all_results.append(run_llama(config, best_config, seed, 0, output_root))

    print(f"\n{'='*60}")
    print(f"Phase 4 Complete — {len(all_results)} runs")
    for r in all_results:
        print(f"  {r['run_name']}: AA={r['metrics']['AA']:.4f}")
    print(f"{'='*60}")

    merged = {}
    for res_file in sorted(Path(output_root).glob("*/final_results.json")):
        with open(res_file) as f:
            item = json.load(f)
        merged[item["run_name"]] = item
    agg_path = Path(output_root) / "phase4_all_results.json"
    with open(agg_path, "w") as f:
        json.dump(list(merged.values()), f, indent=2)


if __name__ == "__main__":
    main()
