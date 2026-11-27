#!/usr/bin/env python3
"""
Phase 2: Diagnostic Spectral Analysis (CPU-only, no GPU needed)

Analyzes Phase 1 runs to test:
  H1: Per-task spectral imbalance (SCI, entropy, top-1 energy, SIR) vs forgetting
  H2: Cross-task subspace overlap (input V and output U) vs pairwise interference F_{j->t}
  H3: Layer-wise spectral & representation vulnerability ranking

Generates figures (PDF + PNG), LaTeX + CSV tables, and JSON analysis summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.correlation import (
    layer_level_correlation,
    multi_metric_analysis,
    spectral_forgetting_correlation,
)
from src.analysis.forgetting import (
    compute_pairwise_interference,
    compute_per_task_forgetting,
    identify_vulnerable_layers,
)
from src.analysis.spectral import (
    analyze_layer_spectrum,
    compute_pair_subspace_metrics,
)
from src.analysis.visualize import (
    plot_forgetting_trajectory,
    plot_method_comparison_bar,
    plot_singular_value_distribution,
    plot_sir_vs_forgetting,
    plot_spectral_heatmap,
    plot_subspace_overlap_heatmap,
)
from src.utils.config import load_config
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def load_spectral_data(run_dir: Path) -> dict[str, dict[str, dict]]:
    """Load saved rank-r SVD snapshots from `<run_dir>/spectral_data`."""
    spectral_dir = run_dir / "spectral_data"
    if not spectral_dir.exists():
        return {}

    data: dict[str, dict[str, dict]] = {}
    for task_dir in sorted(spectral_dir.iterdir()):
        if not task_dir.is_dir():
            continue
        task_key = task_dir.name
        data[task_key] = {}
        for pt_file in sorted(task_dir.glob("*.pt")):
            if pt_file.stem.endswith("_AB"):
                continue
            payload = torch.load(pt_file, map_location="cpu", weights_only=False)
            canonical_name = payload.get("layer_name", pt_file.stem)
            data[task_key][canonical_name] = payload

    return data


def _task_short_name(task_dir_name: str) -> str:
    parts = task_dir_name.split("_", 2)
    return parts[-1] if len(parts) >= 3 else task_dir_name


def run_analysis(phase1_dir: Path, output_dir: Path, figures_dir: Path, tables_dir: Path) -> dict:
    """Execute the full Phase 2 diagnostic analysis pipeline."""
    for d in (output_dir, figures_dir, tables_dir):
        Path(d).mkdir(parents=True, exist_ok=True)
    runs: dict[str, dict] = {}
    for run_dir in sorted(phase1_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        results_file = run_dir / "final_results.json"
        if not results_file.exists():
            continue
        with open(results_file) as f:
            res = json.load(f)
        cka_file = run_dir / "cka_drift.json"
        cka_data = json.load(open(cka_file)) if cka_file.exists() else []
        runs[run_dir.name] = {
            "results": res,
            "spectral": load_spectral_data(run_dir),
            "cka": cka_data,
            "dir": run_dir,
        }

    logger.info("Loaded %d Phase 1 runs from %s", len(runs), phase1_dir)
    if not runs:
        logger.error("No completed runs found in %s", phase1_dir)
        return {}

    # ── 1. Per-task increment spectral metrics (uses delta_S when present) ──
    for run in runs.values():
        per_task_spectra: dict[str, dict[str, dict[str, float]]] = {}
        for task_key, layers in run["spectral"].items():
            per_task_spectra[task_key] = {}
            for layer_name, svd_data in layers.items():
                S = svd_data.get("delta_S", svd_data["S"])
                per_task_spectra[task_key][layer_name] = analyze_layer_spectrum(S)
        run["per_task_spectra"] = per_task_spectra

    # ── 2. Method aggregate metrics (AA, BWT, FWT, elapsed) ──
    method_buckets: dict[str, dict[str, list[float]]] = {}
    for run in runs.values():
        res = run["results"]
        m = res["method"]
        metrics = res["metrics"]
        bucket = method_buckets.setdefault(m, {"AA": [], "BWT": [], "FWT": []})
        bucket["AA"].append(float(metrics["AA"]))
        bucket["BWT"].append(float(metrics["BWT"]))
        bucket["FWT"].append(float(metrics.get("FWT", 0.0)))

    avg_method_metrics = {
        m: {
            "AA": float(np.mean(v["AA"])),
            "AA_std": float(np.std(v["AA"])),
            "BWT": float(np.mean(v["BWT"])),
            "BWT_std": float(np.std(v["BWT"])),
            "FWT": float(np.mean(v["FWT"])),
            "FWT_std": float(np.std(v["FWT"])),
            "n_runs": len(v["AA"]),
        }
        for m, v in method_buckets.items()
    }

    # ── 3. Pooled Pairwise Interference & Spectral/Overlap Correlation (H1 + H2) ──
    pooled_x: dict[str, list[float]] = {
        "sci": [], "spectral_entropy": [], "effective_rank": [],
        "top1_energy": [], "sir": [],
        "overlap_V": [], "overlap_U": [], "top1_overlap_V": [], "top1_overlap_U": [],
    }
    pooled_y_pairwise: list[float] = []
    pooled_labels: list[str] = []
    per_layer_sci_obs: dict[str, list[float]] = {}
    per_layer_forget_obs: dict[str, list[float]] = {}
    all_layer_overlap_vals: dict[str, list[float]] = {}

    for run_name, run in runs.items():
        method = run["results"]["method"]
        if method in ("zeroshot", "oracle"):
            continue
        acc_matrix = np.asarray(run["results"]["acc_matrix"], dtype=float)
        run["forgetting"] = compute_per_task_forgetting(acc_matrix)

        spectral = run["spectral"]
        spectra = run["per_task_spectra"]
        task_keys = sorted(spectra.keys())
        if len(task_keys) != acc_matrix.shape[0]:
            continue

        # Pairwise interference records (victim j, inflictor t)
        pairs = compute_pairwise_interference(acc_matrix)
        for rec in pairs:
            j, t = int(rec["victim_idx"]), int(rec["inflictor_idx"])
            tk_j, tk_t = task_keys[j], task_keys[t]
            layers_t = spectra[tk_t]
            if not layers_t:
                continue

            # Mean inflictor spectral metrics across layers
            pooled_x["sci"].append(float(np.mean([v["sci"] for v in layers_t.values()])))
            pooled_x["spectral_entropy"].append(float(np.mean([v["spectral_entropy"] for v in layers_t.values()])))
            pooled_x["effective_rank"].append(float(np.mean([v["effective_rank"] for v in layers_t.values()])))
            pooled_x["top1_energy"].append(float(np.mean([v["top1_energy"] for v in layers_t.values()])))
            pooled_x["sir"].append(float(np.mean([v["sir"] for v in layers_t.values()])))

            # Mean subspace overlap between victim j and inflictor t across shared layers
            ov_U, ov_V, t1_U, t1_V = [], [], [], []
            for lname in spectral[tk_t]:
                if lname in spectral[tk_j]:
                    pm = compute_pair_subspace_metrics(spectral[tk_j][lname], spectral[tk_t][lname])
                    ov_U.append(pm["overlap_U"])
                    ov_V.append(pm["overlap_V"])
                    t1_U.append(pm["top1_overlap_U"])
                    t1_V.append(pm["top1_overlap_V"])
                    all_layer_overlap_vals.setdefault(lname, []).append(
                        0.5 * (pm["overlap_U"] + pm["overlap_V"])
                    )
                    per_layer_sci_obs.setdefault(lname, []).append(layers_t[lname]["sci"])
                    per_layer_forget_obs.setdefault(lname, []).append(rec["forgetting"])

            pooled_x["overlap_U"].append(float(np.mean(ov_U)) if ov_U else 0.0)
            pooled_x["overlap_V"].append(float(np.mean(ov_V)) if ov_V else 0.0)
            pooled_x["top1_overlap_U"].append(float(np.mean(t1_U)) if t1_U else 0.0)
            pooled_x["top1_overlap_V"].append(float(np.mean(t1_V)) if t1_V else 0.0)
            pooled_y_pairwise.append(rec["forgetting"])
            pooled_labels.append(f"{_task_short_name(tk_j)}->{_task_short_name(tk_t)}")

    pairwise_corr = {}
    ols_summary = {}
    if len(pooled_y_pairwise) >= 3:
        pairwise_corr = spectral_forgetting_correlation(
            pooled_x, pooled_y_pairwise, method="spearman"
        )
        feat_names = ["sci", "spectral_entropy", "overlap_V", "overlap_U", "top1_overlap_V"]
        X_mat = np.column_stack([pooled_x[fn] for fn in feat_names])
        ols_summary = multi_metric_analysis(X_mat, np.asarray(pooled_y_pairwise), feat_names)

    layer_corr = layer_level_correlation(per_layer_sci_obs, per_layer_forget_obs)

    # ── 4. Layer Vulnerability Ranking (canonical layer names) ──
    merged_spectra: dict[str, dict[str, dict[str, float]]] = {}
    for run_name, run in runs.items():
        for tk, ldict in run["per_task_spectra"].items():
            merged_spectra[f"{run_name}__{tk}"] = ldict
    mean_overlap_per_layer = {
        lname: float(np.mean(vals)) for lname, vals in all_layer_overlap_vals.items()
    }
    vuln_ranked = identify_vulnerable_layers(merged_spectra, mean_overlap_per_layer or None)
    top_vulnerable = [
        {"layer": lname, **stats} for lname, stats in vuln_ranked[:10]
    ]

    # ── 5. Diagnostic Figures ──
    for method_tag in ("seqft", "olora"):
        rep = next(
            (r for name, r in runs.items() if r["results"]["method"] == method_tag and r["spectral"]),
            None,
        )
        if not rep:
            continue
        spectra = rep["per_task_spectra"]
        task_keys = sorted(spectra.keys())
        task_names = [_task_short_name(t) for t in task_keys]
        layers = sorted(spectra[task_keys[0]].keys())

        sci_mat = np.array([[spectra[t][l]["sci"] for t in task_keys] for l in layers])
        plot_spectral_heatmap(
            sci_mat, layers, task_names,
            title=f"Spectral Concentration (SCI) — {method_tag.upper()}",
            metric_label="SCI",
            save_path=figures_dir / f"sci_heatmap_{method_tag}.pdf",
        )

        acc = np.asarray(rep["results"]["acc_matrix"], dtype=float)
        if len(task_names) == acc.shape[0]:
            plot_forgetting_trajectory(
                acc, task_names,
                title=f"Accuracy Trajectory — {method_tag.upper()}",
                save_path=figures_dir / f"forgetting_trajectory_{method_tag}.pdf",
            )

        # Cross-task input (V) & output (U) overlap matrix at middle layer
        mid_layer = layers[len(layers) // 2]
        T = len(task_keys)
        ov_V_mat = np.eye(T)
        ov_U_mat = np.eye(T)
        for i in range(T):
            for j in range(T):
                if i == j:
                    continue
                pm = compute_pair_subspace_metrics(
                    rep["spectral"][task_keys[i]][mid_layer],
                    rep["spectral"][task_keys[j]][mid_layer],
                )
                ov_V_mat[i, j] = pm["overlap_V"]
                ov_U_mat[i, j] = pm["overlap_U"]

        plot_subspace_overlap_heatmap(
            ov_V_mat, task_names,
            title=f"Input Subspace Overlap (V) — {method_tag.upper()}",
            save_path=figures_dir / f"overlap_V_{method_tag}.pdf",
        )
        plot_subspace_overlap_heatmap(
            ov_U_mat, task_names,
            title=f"Output Subspace Overlap (U) — {method_tag.upper()}",
            save_path=figures_dir / f"overlap_U_{method_tag}.pdf",
        )

        sv_dict = {
            l: np.asarray(rep["spectral"][task_keys[0]][l].get("delta_S", rep["spectral"][task_keys[0]][l]["S"]))
            for l in layers[:6]
        }
        plot_singular_value_distribution(
            sv_dict,
            title=f"Singular Values After {task_names[0]} ({method_tag.upper()})",
            save_path=figures_dir / f"sv_dist_{method_tag}.pdf",
        )

    if len(pooled_y_pairwise) >= 3:
        plot_sir_vs_forgetting(
            pooled_x["sci"], pooled_y_pairwise,
            labels=pooled_labels if len(pooled_labels) <= 30 else None,
            x_label="Inflictor Task SCI",
            y_label="Pairwise Forgetting F_{j->t}",
            title="Spectral Concentration vs Pairwise Interference",
            save_path=figures_dir / "sci_vs_pairwise_forgetting.pdf",
        )
        plot_sir_vs_forgetting(
            pooled_x["overlap_V"], pooled_y_pairwise,
            labels=pooled_labels if len(pooled_labels) <= 30 else None,
            x_label="Input Subspace Overlap (V_j^T V_t)",
            y_label="Pairwise Forgetting F_{j->t}",
            title="Input Subspace Overlap vs Pairwise Interference",
            save_path=figures_dir / "overlapV_vs_pairwise_forgetting.pdf",
        )

    if avg_method_metrics:
        plot_method_comparison_bar(
            avg_method_metrics, metric_name="AA",
            title="Average Accuracy Comparison",
            save_path=figures_dir / "method_comparison_aa.pdf",
        )
        plot_method_comparison_bar(
            avg_method_metrics, metric_name="BWT",
            title="Backward Transfer Comparison",
            save_path=figures_dir / "method_comparison_bwt.pdf",
        )

    # ── 6. Save Analysis Summary & Tables ──
    analysis_summary = {
        "method_metrics": avg_method_metrics,
        "pairwise_forgetting_correlations": pairwise_corr,
        "multi_metric_ols": ols_summary,
        "layer_level_correlations": layer_corr,
        "top_vulnerable_layers": top_vulnerable,
        "num_pairwise_observations": len(pooled_y_pairwise),
    }

    summary_path = output_dir / "phase2_analysis_summary.json"
    with open(summary_path, "w") as f:
        json.dump(analysis_summary, f, indent=2, default=str)
    logger.info("Analysis summary -> %s", summary_path)

    _write_latex_table(avg_method_metrics, tables_dir / "method_comparison.tex")
    _write_correlation_csv(pairwise_corr, tables_dir / "pairwise_correlations.csv")
    _write_vulnerability_csv(top_vulnerable, tables_dir / "vulnerable_layers.csv")
    return analysis_summary


def _write_latex_table(method_metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Continual learning baseline comparison.}",
        r"\label{tab:baselines}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & AA $\uparrow$ & BWT $\uparrow$ & FWT $\uparrow$ \\",
        r"\midrule",
    ]
    for method, m in method_metrics.items():
        lines.append(
            f"{method} & {m['AA']:.3f} $\\pm$ {m['AA_std']:.3f} "
            f"& {m['BWT']:.3f} $\\pm$ {m['BWT_std']:.3f} "
            f"& {m['FWT']:.3f} $\\pm$ {m['FWT_std']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(path, "w") as f:
        f.write("\n".join(lines))


def _write_correlation_csv(corr: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "spearman_rho", "p_value", "significant", "n"])
        for metric_name, vals in corr.items():
            writer.writerow([
                metric_name, vals["correlation"], vals["p_value"], vals["significant"], vals["n"]
            ])


def _write_vulnerability_csv(top_layers: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "vulnerability_score", "mean_sci", "mean_top1_energy", "mean_entropy", "mean_overlap"])
        for row in top_layers:
            writer.writerow([
                row["layer"], row["vulnerability_score"], row["mean_sci"],
                row["mean_top1_energy"], row["mean_entropy"], row["mean_overlap"],
            ])


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Spectral Analysis")
    parser.add_argument("--config", default="configs/phase2_analysis.yaml")
    parser.add_argument("--phase1-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--figures-dir", default=None)
    parser.add_argument("--tables-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    inp = cfg.get("input", {})
    phase1_dir = Path(args.phase1_dir or inp.get("phase1_dir", "experiments/phase1_diagnostic"))
    output_dir = Path(args.output_dir or inp.get("output_dir", "experiments/phase2_analysis"))
    figures_dir = Path(args.figures_dir or inp.get("figures_dir", "results/figures/phase2"))
    tables_dir = Path(args.tables_dir or inp.get("tables_dir", "results/tables/phase2"))

    for d in (output_dir, figures_dir, tables_dir):
        d.mkdir(parents=True, exist_ok=True)

    setup_logging("phase2_analysis", log_dir=output_dir)
    logger.info("Phase 2: Diagnostic Spectral Analysis")
    run_analysis(phase1_dir, output_dir, figures_dir, tables_dir)


if __name__ == "__main__":
    main()
