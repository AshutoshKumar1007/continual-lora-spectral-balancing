#!/usr/bin/env python3
"""
Phase 1: Baseline Reproduction + Spectral Extraction

Supports:
  - zeroshot : zero-shot pretrained accuracies (true FWT baseline)
  - oracle   : independent per-task LoRA upper bound (plasticity vs forgetting)
  - seqft    : sequential LoRA fine-tuning
  - olora    : O-LoRA (frozen past adapters + orthogonality loss)
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.benchmark import CLBenchmark
from src.data.task_orders import resolve_task_orders
from src.models.lora_model import build_model
from src.training.callbacks import LoggingCallback, MetricTrackingCallback
from src.training.spectral_balance import SpectralExtractionCallback
from src.training.trainer import CLTrainer
from src.utils.config import load_config, save_config
from src.utils.logging import dump_environment, setup_logging
from src.utils.seed import set_seed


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


def _load_reference_accs(output_root: Path, order_idx: int, seed: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load zeroshot and oracle diagonal accuracies for the same order/seed if already run."""
    baseline_accs, oracle_accs = None, None
    zs_path = output_root / f"zeroshot_order{order_idx}_seed{seed}" / "final_results.json"
    if zs_path.exists():
        with open(zs_path) as f:
            baseline_accs = np.array(json.load(f)["acc_matrix"])[-1, :]
    or_path = output_root / f"oracle_order{order_idx}_seed{seed}" / "final_results.json"
    if or_path.exists():
        with open(or_path) as f:
            oracle_accs = np.diag(np.array(json.load(f)["acc_matrix"]))
    return baseline_accs, oracle_accs


def run_single(
    base_config: dict,
    method: str,
    order_idx: int,
    seed: int,
    output_root: str = "experiments/phase1_diagnostic",
    skip_existing: bool = False,
) -> dict:
    """Execute a single Phase 1 run on an isolated config copy."""
    config = copy.deepcopy(base_config)
    run_name = f"{method}_order{order_idx}_seed{seed}"
    out_root_path = Path(output_root)
    output_dir = out_root_path / run_name
    results_path = output_dir / "final_results.json"

    if skip_existing and results_path.exists():
        with open(results_path) as f:
            print(f"  Skipping existing completed run: {run_name}")
            return json.load(f)

    set_seed(seed)
    config.setdefault("project", {})["seed"] = seed
    logger = setup_logging(run_name, log_dir=output_dir / "logs")
    logger.info("Phase 1 run: %s", run_name)

    config["method"] = _build_method_dict(config, method)
    config["spectral_balance"] = {"enabled": False, "mode": "none"}

    model, tokenizer = build_model(config)
    benchmark = CLBenchmark(config, tokenizer, order_idx=order_idx)

    baseline_accs, oracle_accs = (None, None)
    if method not in ("zeroshot", "oracle"):
        baseline_accs, oracle_accs = _load_reference_accs(out_root_path, order_idx, seed)

    callbacks = [
        LoggingCallback(),
        MetricTrackingCallback(output_dir=output_dir / "results"),
    ]
    if method != "zeroshot":
        callbacks.append(SpectralExtractionCallback(save_dir=str(output_dir / "spectral_data")))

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
        "order_idx": order_idx,
        "task_list": benchmark.task_list,
        "seed": seed,
        "metrics": metrics,
        "acc_matrix": trainer.acc_matrix.tolist(),
    }
    results_path = output_dir / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved -> %s", results_path)

    save_config(config, output_dir / "resolved_config.yaml")
    dump_environment(output_dir / "env.json")
    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Baselines + Spectral Extraction")
    parser.add_argument("--config", default="configs/phase1_baseline.yaml")
    parser.add_argument("--compute", default=None, help="Optional compute overlay YAML (e.g. configs/compute/l40s_48gb.yaml)")
    parser.add_argument("--device", default=None, help="Override compute.device (e.g. cuda:0, cpu)")
    parser.add_argument(
        "--method",
        choices=["zeroshot", "oracle", "seqft", "olora"],
        default=None,
        help="Run only this method (default: config run_matrix.methods)",
    )
    parser.add_argument("--order", type=int, default=None, help="Ordering index (default: all)")
    parser.add_argument("--seed", type=int, default=None, help="Seed (default: all)")
    parser.add_argument("--benchmark", default=None, help="Override benchmark name (e.g. standard_cl_5task)")
    parser.add_argument("--include-bounds", action="store_true", help="Also run zeroshot and oracle before CL methods")
    parser.add_argument("--skip-existing", action="store_true", help="Resume: skip runs that already have final_results.json")
    parser.add_argument("--output", default=None, help="Output root directory")
    args = parser.parse_args()

    config = load_config(args.config, compute_path=args.compute)
    if args.device:
        config.setdefault("compute", {})["device"] = args.device
    if args.benchmark:
        config["benchmark"]["name"] = args.benchmark
    output_root = args.output or config.get("output", {}).get("results_dir", "experiments/phase1_diagnostic")

    if args.method:
        methods = [args.method]
    else:
        methods = list(config["run_matrix"]["methods"])
        if args.include_bounds:
            methods = ["zeroshot", "oracle"] + [m for m in methods if m not in ("zeroshot", "oracle")]

    available_orders = resolve_task_orders(config["benchmark"], config["benchmark"]["name"])
    orders = [args.order] if args.order is not None else list(
        config.get("run_matrix", {}).get("orders", range(len(available_orders)))
    )
    seeds = [args.seed] if args.seed is not None else list(config["run_matrix"]["seeds"])

    all_results = []
    total = len(methods) * len(orders) * len(seeds)
    print(f"\n{'='*50}")
    print(f"Phase 1 ({config['benchmark']['name']}): {total} runs")
    print(f"  Methods: {methods} | Orders: {orders} | Seeds: {seeds}")
    print(f"{'='*50}\n")

    for idx, (method, order, seed) in enumerate(itertools.product(methods, orders, seeds)):
        print(f"\n[Run {idx+1}/{total}] method={method} order={order} seed={seed}")
        results = run_single(config, method, order, seed, output_root, skip_existing=args.skip_existing)
        all_results.append(results)

    print(f"\n{'='*50}")
    print("Phase 1 Complete — Summary:")
    for r in all_results:
        print(f"  {r['run_name']}: AA={r['metrics']['AA']:.4f}, BWT={r['metrics']['BWT']:.4f}")
    print(f"{'='*50}")

    # Merge all existing run results in output_root so partial runs never overwrite prior runs
    merged = {}
    for res_file in sorted(Path(output_root).glob("*/final_results.json")):
        with open(res_file) as f:
            item = json.load(f)
        merged[item["run_name"]] = item
    agg_path = Path(output_root) / "all_results.json"
    with open(agg_path, "w") as f:
        json.dump(list(merged.values()), f, indent=2)
    print(f"Aggregated results ({len(merged)} runs) -> {agg_path}")


if __name__ == "__main__":
    main()
