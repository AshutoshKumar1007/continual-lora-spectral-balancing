#!/usr/bin/env python3
"""
Phase 3: Spectral Balancing Intervention (Factorial + Ablations)

Factorial: {SeqFT, O-LoRA} x {none, spectral_reg, post_equalize}
Ablations:
  - mechanism       : none vs spectral_reg (lambda_spec sweep) vs post_equalize
  - frequency       : step, 10_steps, 50_steps, epoch, task (for post_equalize)
  - layer_selection : all, top3_vulnerable, top5_vulnerable, early, late
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import os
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
from src.utils.metrics import load_reference_accs
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def _build_method_dict(config: dict, method: str) -> dict:
    m_cfg = config.get("method_configs", {}).get(method, {})
    ortho = m_cfg.get("orthogonal", {})
    return {
        "name": method,
        "lambda_orth": float(ortho.get("lambda_orth", 0.5)) if ortho.get("enabled", method == "olora") else 0.0,
        "lambda_l2": float(ortho.get("lambda_l2", 0.0)),
        "ortho_norm": str(ortho.get("ortho_norm", "l1")),
        "orthogonal_init": bool(ortho.get("orthogonal_init", False)),
    }


def run_single(
    base_config: dict,
    method: str,
    balance_mode: str,
    order_idx: int,
    seed: int,
    balance_frequency: str | None = None,
    lambda_spec: float | None = None,
    target_layers: list[str] | None = None,
    layer_tag: str | None = None,
    output_root: str = "experiments/phase3_intervention",
    phase1_dir: str | None = "experiments/phase1_diagnostic",
    skip_existing: bool = False,
) -> dict:
    """Execute a single Phase 3 intervention run on an isolated config copy."""
    config = copy.deepcopy(base_config)
    config.setdefault("project", {})["seed"] = seed

    sb_cfg = copy.deepcopy(config.get("spectral_balance", {}))
    freq = balance_frequency or str(sb_cfg.get("frequency", "epoch"))
    if balance_mode == "none":
        sb_cfg["enabled"] = False
        sb_cfg["mode"] = "none"
        mode_tag = "none"
    elif balance_mode == "spectral_reg":
        sb_cfg["enabled"] = True
        sb_cfg["mode"] = "spectral_reg"
        if lambda_spec is not None:
            sb_cfg["lambda_spec"] = float(lambda_spec)
        sb_cfg["target_layers"] = target_layers
        mode_tag = f"specreg_l{sb_cfg.get('lambda_spec', 0.5)}"
    elif balance_mode == "post_equalize":
        sb_cfg["enabled"] = True
        sb_cfg["mode"] = "post_equalize"
        sb_cfg["frequency"] = freq
        sb_cfg["target_layers"] = target_layers
        mode_tag = f"posteq_{freq}"
    else:
        raise ValueError(f"Unknown balance_mode: {balance_mode}")

    l_tag = layer_tag or ("all" if target_layers is None else f"layers_{len(target_layers)}")
    run_name = f"{method}_{mode_tag}_{l_tag}_order{order_idx}_seed{seed}"
    output_dir = Path(output_root) / run_name
    results_path = output_dir / "final_results.json"

    if skip_existing and results_path.exists():
        with open(results_path) as f:
            print(f"  Skipping existing completed run: {run_name}")
            return json.load(f)

    set_seed(seed)
    log = setup_logging(run_name, log_dir=output_dir / "logs")
    log.info("Phase 3 run: %s", run_name)

    config["method"] = _build_method_dict(config, method)
    config["spectral_balance"] = sb_cfg

    model, tokenizer = build_model(config)
    benchmark = CLBenchmark(config, tokenizer, order_idx=order_idx)
    baseline_accs, oracle_accs = load_reference_accs(phase1_dir, order_idx, seed)

    callbacks = [
        LoggingCallback(),
        MetricTrackingCallback(output_dir=output_dir / "results"),
        SpectralExtractionCallback(save_dir=str(output_dir / "spectral_data")),
    ]

    if balance_mode == "post_equalize":
        callbacks.append(
            SpectralBalanceCallback(
                frequency=freq,
                mode="equalize",
                preserve_norm=bool(sb_cfg.get("preserve_norm", True)),
                alpha_blend=float(sb_cfg.get("equalize_alpha", 1.0)),
                reset_optimizer_state=bool(sb_cfg.get("reset_optimizer_state", True)),
                target_layers=target_layers,
            )
        )

    trainer = CLTrainer(
        model=model,
        tokenizer=tokenizer,
        benchmark=benchmark,
        config=config,
        callbacks=callbacks,
        output_dir=output_dir,
        baseline_accs=baseline_accs,
        oracle_accs=oracle_accs,
    )
    metrics = trainer.train()

    results = {
        "run_name": run_name,
        "method": method,
        "balance": balance_mode != "none",
        "balance_mode": balance_mode,
        "balance_frequency": freq if balance_mode == "post_equalize" else None,
        "lambda_spec": sb_cfg.get("lambda_spec") if balance_mode == "spectral_reg" else None,
        "target_layers": target_layers,
        "layer_tag": l_tag,
        "order_idx": order_idx,
        "task_list": benchmark.task_list,
        "seed": seed,
        "metrics": metrics,
        "acc_matrix": trainer.acc_matrix.tolist(),
    }
    with open(output_dir / "final_results.json", "w") as f:
        json.dump(results, f, indent=2)
    save_config(config, output_dir / "resolved_config.yaml")
    dump_environment(output_dir / "env.json")
    return results


def load_vulnerable_layers(phase2_dir: Path, top_k: int = 3) -> list[str] | None:
    """Load top-K canonical layer names from Phase 2 analysis summary."""
    summary = phase2_dir / "phase2_analysis_summary.json"
    if not summary.exists():
        logger.warning("Phase 2 summary not found at %s; falling back to all layers", summary)
        return None

    with open(summary) as f:
        data = json.load(f)

    vulnerable = data.get("top_vulnerable_layers", [])
    if not vulnerable:
        return None
    return [v["layer"] for v in vulnerable[:top_k]]


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Spectral Balancing Intervention")
    parser.add_argument("--config", default="configs/phase3_intervention.yaml")
    parser.add_argument("--compute", default=None, help="Optional compute overlay YAML (e.g. configs/compute/l40s_48gb.yaml)")
    parser.add_argument("--device", default=None, help="Override compute.device (e.g. cuda:0, cpu)")
    parser.add_argument("--method", choices=["seqft", "olora"], default=None)
    parser.add_argument(
        "--balance-mode",
        choices=["none", "spectral_reg", "post_equalize"],
        default=None,
    )
    parser.add_argument("--order", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--ablation",
        choices=["mechanism", "frequency", "layer_selection"],
        default=None,
    )
    parser.add_argument("--phase1-dir", default="experiments/phase1_diagnostic")
    parser.add_argument("--phase2-dir", default="experiments/phase2_analysis")
    parser.add_argument("--skip-existing", action="store_true", help="Resume: skip runs that already have final_results.json")
    parser.add_argument("--skip-none", action="store_true", help="Skip 'none' baseline cells if already run in Phase 1")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = load_config(args.config, compute_path=args.compute)
    if args.device:
        config.setdefault("compute", {})["device"] = args.device
    output_root = args.output or config.get("output", {}).get("results_dir", "experiments/phase3_intervention")
    Path(output_root).mkdir(parents=True, exist_ok=True)
    log_name = f"phase3_{args.method}" if args.method else "phase3"
    setup_logging(log_name, log_dir=output_root)

    seeds = [args.seed] if args.seed is not None else list(config.get("run_matrix", {}).get("seeds", [42, 123, 456]))
    orders = [args.order] if args.order is not None else list(config.get("run_matrix", {}).get("orders", [0, 1, 2]))

    all_results = []

    if args.ablation == "mechanism":
        method = args.method or "olora"
        lam_vals = config.get("ablations", {}).get("mechanism", {}).get("lambda_spec_values", [0.1, 0.5, 1.0])
        for lam, order, seed in itertools.product(lam_vals, orders[:1], seeds[:1]):
            all_results.append(
                run_single(
                    config, method, "spectral_reg", order, seed,
                    lambda_spec=lam, output_root=f"{output_root}/ablation_mechanism",
                    phase1_dir=args.phase1_dir, skip_existing=args.skip_existing,
                )
            )
    elif args.ablation == "frequency":
        frequencies = config.get("ablations", {}).get("frequency", {}).get(
            "values", ["step", "10_steps", "50_steps", "epoch", "task"]
        )
        method = args.method or "olora"
        for freq, order, seed in itertools.product(frequencies, orders[:1], seeds[:1]):
            all_results.append(
                run_single(
                    config, method, "post_equalize", order, seed,
                    balance_frequency=freq, output_root=f"{output_root}/ablation_frequency",
                    phase1_dir=args.phase1_dir, skip_existing=args.skip_existing,
                )
            )
    elif args.ablation == "layer_selection":
        method = args.method or "olora"
        mode = args.balance_mode or config.get("spectral_balance", {}).get("mode", "spectral_reg")
        strategies = config.get("ablations", {}).get("layer_selection", {}).get("strategies", [])
        for strat, order, seed in itertools.product(strategies, orders[:1], seeds[:1]):
            name = strat["name"]
            layers_spec = strat["layers"]
            if layers_spec == "all":
                target_layers = None
            elif layers_spec == "auto_from_phase2":
                target_layers = load_vulnerable_layers(Path(args.phase2_dir), top_k=int(strat.get("top_k", 3)))
            else:
                target_layers = list(layers_spec)
            all_results.append(
                run_single(
                    config, method, mode, order, seed,
                    target_layers=target_layers, layer_tag=name,
                    output_root=f"{output_root}/ablation_layers",
                    phase1_dir=args.phase1_dir, skip_existing=args.skip_existing,
                )
            )
    else:
        methods = [args.method] if args.method else list(config.get("run_matrix", {}).get("methods", ["seqft", "olora"]))
        modes = [args.balance_mode] if args.balance_mode else list(
            config.get("run_matrix", {}).get("balance_modes", ["none", "spectral_reg", "post_equalize"])
        )
        if args.skip_none and args.balance_mode is None:
            modes = [m for m in modes if m != "none"]
        for method, mode, order, seed in itertools.product(methods, modes, orders, seeds):
            all_results.append(
                run_single(
                    config, method, mode, order, seed,
                    output_root=output_root, phase1_dir=args.phase1_dir,
                    skip_existing=args.skip_existing,
                )
            )

    print(f"\n{'='*60}")
    print(f"Phase 3 Complete — {len(all_results)} runs")
    for r in all_results:
        print(f"  {r['run_name']}: AA={r['metrics']['AA']:.4f}, BWT={r['metrics']['BWT']:.4f}")
    print(f"{'='*60}")

    merged = {}
    for res_file in sorted(Path(output_root).glob("*/final_results.json")):
        with open(res_file) as f:
            item = json.load(f)
        merged[item["run_name"]] = item
    agg_path = Path(output_root) / "phase3_all_results.json"
    tmp_path = Path(output_root) / f".phase3_all_results.{os.getpid()}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(list(merged.values()), f, indent=2)
    os.replace(tmp_path, agg_path)


if __name__ == "__main__":
    main()
