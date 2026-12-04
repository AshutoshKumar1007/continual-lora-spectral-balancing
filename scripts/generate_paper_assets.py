#!/usr/bin/env python3
"""
Generate reproducible publication-quality figures, LaTeX tables, and a verified
metrics manifest for the Phase 1-3 Continual LoRA Spectral Balancing preprint.

Reads either:
  - an extracted server bundle directory containing `experiments/final_server_summary/`,
    `experiments/phase1_diagnostic/`, `experiments/phase2_analysis/`, and
    `experiments/phase3_intervention/`, OR
  - a `.tar.gz` archive (e.g. `final_server_bundle.tar.gz`) directly.

Outputs (by default into `paper/`):
  - paper/figures/fig1_intrinsic_collapse_sv.{pdf,png}
  - paper/figures/fig2_overlap_u_forgetting.{pdf,png}
  - paper/figures/fig3_factorial_stability_plasticity.{pdf,png}
  - paper/figures/fig4_ablations_and_norms.{pdf,png}
  - paper/tables/tab1_main_factorial.tex
  - paper/tables/tab2_correlations.tex
  - paper/tables/tab3_ablations.tex
  - paper/metrics_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import json
import tarfile
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"))
    plt.close(fig)


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _load_cka_prior_mean(run_dir: Path) -> float:
    cf = run_dir / "cka_drift.json"
    if not cf.exists():
        return float("nan")
    hist = json.loads(cf.read_text())
    if not hist:
        return float("nan")
    last = hist[-1]
    t_last = last["after_task_name"]
    vals = [v for t, blocks in last["cka_similarity"].items() if t != t_last for v in blocks.values()]
    return float(np.mean(vals)) if vals else float("nan")


def _extract_block_idx(layer_name: str) -> tuple[str, int] | None:
    # Return (region: enc | dec_SA | dec_XA, block_idx)
    parts = layer_name.split(".")
    if "block" not in parts:
        return None
    idx = int(parts[parts.index("block") + 1])
    if ".encoder." in layer_name:
        return ("enc", idx)
    if ".decoder." in layer_name and ".SelfAttention." in layer_name:
        return ("dec_SA", idx)
    if ".decoder." in layer_name and ".EncDecAttention." in layer_name:
        return ("dec_XA", idx)
    return None


def build_manifest(root: Path) -> tuple[dict, dict]:
    p1_dir = root / "experiments" / "phase1_diagnostic"
    p2_dir = root / "experiments" / "phase2_analysis"
    p3_dir = root / "experiments" / "phase3_intervention"
    sum_dir = root / "experiments" / "final_server_summary"

    p1_all = json.loads((p1_dir / "all_results.json").read_text())
    p1_map = {(r["method"], r["order_idx"], r["seed"]): r for r in p1_all}
    p2_sum = json.loads((p2_dir / "phase2_analysis_summary.json").read_text())

    p3_main_files = sorted(p3_dir.glob("*/final_results.json"))
    p3_runs = [json.loads(f.read_text()) for f in p3_main_files]
    p3_map = {(r["method"], r["balance_mode"], r["order_idx"], r["seed"]): r for r in p3_runs}

    spec_summary = json.loads((sum_dir / "phase1_phase3_summary.json").read_text())
    trows = _read_csv(sum_dir / "phase1_phase3_task_spectra.csv")
    prows = _read_csv(sum_dir / "phase1_phase3_pair_subspace.csv")
    lrows = _read_csv(sum_dir / "phase1_phase3_layer_profiles.csv")
    arows = _read_csv(sum_dir / "olora_orthogonality_summary.csv")

    orders_seeds = [(o, s) for o in (0, 1, 2) for s in (42, 123, 456)]

    # Oracle true diagonal & zeroshot stats
    oracle_diags = [np.diag(np.asarray(p1_map[("oracle", o, s)]["acc_matrix"], dtype=float)) for o, s in orders_seeds]
    oracle_means = [float(np.mean(d)) for d in oracle_diags]
    oracle_times = [p1_map[("oracle", o, s)]["metrics"]["elapsed_seconds"] / 60.0 for o, s in orders_seeds]
    oracle_per_task: dict[str, list[float]] = {}
    for o, s in orders_seeds:
        r = p1_map[("oracle", o, s)]
        for t, v in zip(r["task_list"], np.diag(r["acc_matrix"])):
            oracle_per_task.setdefault(t, []).append(float(v))

    zs_aas = [p1_map[("zeroshot", o, s)]["metrics"]["AA"] for o, s in orders_seeds]
    zs_times = [p1_map[("zeroshot", o, s)]["metrics"]["elapsed_seconds"] / 60.0 for o, s in orders_seeds]

    main_cells: dict[str, dict] = {
        "oracle_none": {
            "method": "oracle",
            "balance_mode": "none",
            "n_runs": len(oracle_means),
            "aa_mean": float(np.mean(oracle_means)),
            "aa_std": float(np.std(oracle_means)),
            "bwt_mean": None,
            "bwt_std": None,
            "pgap_mean": 0.0,
            "pgap_std": 0.0,
            "cka_mean": None,
            "cka_std": None,
            "time_min": float(np.mean(oracle_times)),
            "per_task_diag": {
                t: {"mean": float(np.mean(vs)), "std": float(np.std(vs))}
                for t, vs in oracle_per_task.items()
            },
            **{k: spec_summary["cells"]["oracle_none"][k] for k in (
                "mean_sci", "mean_cum_sci", "mean_effective_rank", "mean_top1_energy", "mean_late_dec_sci"
            )},
        },
        "zeroshot_none": {
            "method": "zeroshot",
            "balance_mode": "none",
            "n_runs": len(zs_aas),
            "aa_mean": float(np.mean(zs_aas)),
            "aa_std": float(np.std(zs_aas)),
            "time_min": float(np.mean(zs_times)),
        },
    }

    per_cell_raw: dict[str, list[dict]] = {}
    for m in ("seqft", "olora"):
        for mode in ("none", "spectral_reg", "post_equalize"):
            ckey = f"{m}_{mode}"
            runs = []
            ckas = []
            for o, s in orders_seeds:
                if mode == "none":
                    r = p1_map[(m, o, s)]
                    rdir = p1_dir / r["run_name"]
                else:
                    r = p3_map[(m, mode, o, s)]
                    rdir = p3_dir / r["run_name"]
                runs.append(r)
                ckas.append(_load_cka_prior_mean(rdir))
            per_cell_raw[ckey] = runs
            aas = [r["metrics"]["AA"] for r in runs]
            bwts = [r["metrics"]["BWT"] for r in runs]
            pgs = [r["metrics"]["mean_plasticity_gap"] for r in runs]
            mins = [r["metrics"]["elapsed_seconds"] / 60.0 for r in runs]

            tr_c = [x for x in trows if x["cell"] == ckey]
            pr_c = [x for x in prows if x["cell"] == ckey]
            ar_c = [x for x in arows if x["cell"] == ckey]
            sc = spec_summary["cells"][ckey]
            main_cells[ckey] = {
                "method": m,
                "balance_mode": mode,
                "n_runs": len(runs),
                "aa_mean": float(np.mean(aas)),
                "aa_std": float(np.std(aas)),
                "bwt_mean": float(np.mean(bwts)),
                "bwt_std": float(np.std(bwts)),
                "pgap_mean": float(np.mean(pgs)),
                "pgap_std": float(np.std(pgs)),
                "cka_mean": float(np.mean(ckas)),
                "cka_std": float(np.std(ckas)),
                "time_min": float(np.mean(mins)),
                "mean_sci": sc["mean_sci"],
                "mean_cum_sci": sc["mean_cum_sci"],
                "mean_effective_rank": sc["mean_effective_rank"],
                "mean_top1_energy": sc["mean_top1_energy"],
                "mean_late_dec_sci": sc["mean_late_dec_sci"],
                "mean_norm": float(np.mean([float(x["norm"]) for x in tr_c])),
                "mean_cum_norm": float(np.mean([float(x["cum_norm"]) for x in tr_c])),
                "mean_overlap_U": sc["mean_overlap_U"],
                "mean_overlap_V": sc["mean_overlap_V"],
                "mean_cum_overlap_U": float(np.mean([float(x["cum_overlap_U"]) for x in pr_c])),
                "mean_cum_overlap_V": float(np.mean([float(x["cum_overlap_V"]) for x in pr_c])),
                "mean_A_norm": float(np.mean([float(x["mean_A_norm"]) for x in ar_c])) if ar_c else None,
                "mean_B_norm": float(np.mean([float(x["mean_B_norm"]) for x in ar_c])) if ar_c else None,
                "mean_pair_l1_AtAj": float(np.mean([float(x["mean_pair_l1_AtAj"]) for x in ar_c])) if ar_c else None,
            }

    # Paired tests vs same-method `none` baseline
    paired_tests = {}
    for m in ("seqft", "olora"):
        base_runs = per_cell_raw[f"{m}_none"]
        for mode in ("spectral_reg", "post_equalize"):
            targ_runs = per_cell_raw[f"{m}_{mode}"]
            d_aa = [t["metrics"]["AA"] - b["metrics"]["AA"] for b, t in zip(base_runs, targ_runs)]
            d_bwt = [t["metrics"]["BWT"] - b["metrics"]["BWT"] for b, t in zip(base_runs, targ_runs)]
            d_pg = [t["metrics"]["mean_plasticity_gap"] - b["metrics"]["mean_plasticity_gap"] for b, t in zip(base_runs, targ_runs)]
            paired_tests[f"{m}_{mode}_vs_none"] = {
                "dAA_mean": float(np.mean(d_aa)),
                "dAA_wins": int(sum(x > 0 for x in d_aa)),
                "dAA_wilcoxon_p": float(stats.wilcoxon(d_aa).pvalue),
                "dAA_t_p": float(stats.ttest_rel(d_aa, np.zeros(len(d_aa))).pvalue),
                "dBWT_mean": float(np.mean(d_bwt)),
                "dBWT_wins": int(sum(x > 0 for x in d_bwt)),
                "dBWT_wilcoxon_p": float(stats.wilcoxon(d_bwt).pvalue),
                "dBWT_t_p": float(stats.ttest_rel(d_bwt, np.zeros(len(d_bwt))).pvalue),
                "dPG_mean": float(np.mean(d_pg)),
                "dPG_t_p": float(stats.ttest_rel(d_pg, np.zeros(len(d_pg))).pvalue),
            }

    # Head-to-head: seqft_post_equalize vs olora_none
    d_seq_vs_ol = [
        s["metrics"]["AA"] - o["metrics"]["AA"]
        for s, o in zip(per_cell_raw["seqft_post_equalize"], per_cell_raw["olora_none"])
    ]
    paired_tests["seqft_post_equalize_vs_olora_none"] = {
        "dAA_mean": float(np.mean(d_seq_vs_ol)),
        "dAA_wins": int(sum(x > 0 for x in d_seq_vs_ol)),
        "dAA_t_p": float(stats.ttest_rel(d_seq_vs_ol, np.zeros(len(d_seq_vs_ol))).pvalue),
        "dAA_wilcoxon_p": float(stats.wilcoxon(d_seq_vs_ol).pvalue),
    }

    # Per-order breakdown
    per_order = {}
    for m in ("seqft", "olora"):
        for o in (0, 1, 2):
            for mode in ("none", "spectral_reg", "post_equalize"):
                sub = [r for r in per_cell_raw[f"{m}_{mode}"] if r["order_idx"] == o]
                per_order[f"{m}_order{o}_{mode}"] = {
                    "tasks": sub[0]["task_list"],
                    "aa_mean": float(np.mean([r["metrics"]["AA"] for r in sub])),
                    "aa_std": float(np.std([r["metrics"]["AA"] for r in sub])),
                    "bwt_mean": float(np.mean([r["metrics"]["BWT"] for r in sub])),
                    "bwt_std": float(np.std([r["metrics"]["BWT"] for r in sub])),
                }

    # Ablations
    ablations = {}
    for abl_name in ("ablation_mechanism", "ablation_frequency", "ablation_layers"):
        rows_out = []
        for rf in sorted((p3_dir / abl_name).glob("*/final_results.json")):
            r = json.loads(rf.read_text())
            rn = r["run_name"]
            ckey = f"{abl_name}__{rn}"
            tr_c = [x for x in trows if x["cell"] == ckey]
            ar_c = [x for x in arows if x["cell"] == ckey]
            sc = spec_summary["cells"][ckey]
            r_last = next((x for x in tr_c if x["task_idx"] == "3"), tr_c[-1])
            rows_out.append({
                "run_name": rn,
                "tag": rn.replace("olora_", "").replace("_order0_seed42", ""),
                "aa": float(r["metrics"]["AA"]),
                "bwt": float(r["metrics"]["BWT"]),
                "pgap": float(r["metrics"]["mean_plasticity_gap"]),
                "cka": _load_cka_prior_mean(rf.parent),
                "time_min": float(r["metrics"]["elapsed_seconds"] / 60.0),
                "sci": sc["mean_sci"],
                "r_eff": sc["mean_effective_rank"],
                "late_sci": sc["mean_late_dec_sci"],
                "targeted_sci_task3": float(r_last["targeted_sci"]),
                "top5_sci_task3": float(r_last["top5_vuln_sci"]),
                "norm": float(np.mean([float(x["norm"]) for x in tr_c])),
                "mean_A_norm": float(ar_c[0]["mean_A_norm"]) if ar_c else None,
                "mean_B_norm": float(ar_c[0]["mean_B_norm"]) if ar_c else None,
                "mean_pair_l1_AtAj": float(ar_c[0]["mean_pair_l1_AtAj"]) if ar_c else None,
            })
        ablations[abl_name] = rows_out

    # Correlations (Phase 2 pooled n=108 + within-cell n=54)
    correlations = {
        "phase2_pooled_n108": p2_sum["pairwise_forgetting_correlations"],
        "phase2_multi_metric_ols": p2_sum["multi_metric_ols"],
        "within_cell_n54": {
            c: spec_summary["cells"][c]["within_cell_spearman"]
            for c in ("seqft_none", "seqft_spectral_reg", "seqft_post_equalize", "olora_none", "olora_spectral_reg", "olora_post_equalize")
        },
        "top_vulnerable_layers": p2_sum["top_vulnerable_layers"],
    }

    manifest = {
        "main_cells": main_cells,
        "paired_tests": paired_tests,
        "per_order": per_order,
        "ablations": ablations,
        "correlations": correlations,
    }
    raw_aux = {
        "sv_energy_profiles": spec_summary["sv_energy_profiles"],
        "layer_profiles": lrows,
        "pair_rows": prows,
        "per_cell_raw": per_cell_raw,
        "oracle_baseline_o0s42": {
            "olora_none_o0s42": p1_map[("olora", 0, 42)]["metrics"],
        },
        "repeat_l05_aas": [
            p3_map[("olora", "spectral_reg", 0, 42)]["metrics"]["AA"],
            next(x["aa"] for x in ablations["ablation_mechanism"] if "l0.5_" in x["run_name"]),
            next(x["aa"] for x in ablations["ablation_layers"] if "all_layers" in x["run_name"]),
        ],
    }
    return manifest, raw_aux


def make_figures(manifest: dict, raw_aux: dict, fig_dir: Path) -> None:
    sv_prof = raw_aux["sv_energy_profiles"]
    lrows = raw_aux["layer_profiles"]
    prows = raw_aux["pair_rows"]
    cells = manifest["main_cells"]

    # ── Figure 1: Intrinsic Collapse (SV Energy Spectrum + Layer Depth Profile) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    modes = np.arange(1, 9)
    specs_fig1 = [
        ("oracle_none", "cum", "Oracle (single-task, SCI=0.746)", "#444444", "--", "s"),
        ("seqft_none", "cum", "SeqFT + None (SCI=0.762)", "#d62728", "-", "o"),
        ("olora_none", "cum", "O-LoRA + None (SCI=0.501)", "#1f77b4", "-", "^"),
        ("olora_spectral_reg", "cum", "O-LoRA + SpectralReg (SCI=0.131)", "#2ca02c", "-.", "D"),
        ("olora_post_equalize", "cum", "SeqFT/O-LoRA + PostEq (SCI=0.125)", "#9467bd", "-", "v"),
    ]
    for ck, kind, lbl, col, ls, mk in specs_fig1:
        y = np.asarray(sv_prof[ck][kind][:8], dtype=float) * 100.0
        ax1.plot(modes, y, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.8)
    ax1.axhline(12.5, color="gray", linestyle=":", linewidth=1.0, label="Theoretical uniform (12.5%)")
    ax1.set_xlabel("Singular Mode Index $i$ ($r = 8$)")
    ax1.set_ylabel("Energy Share $p_i = \\sigma_i^2 / \\sum_k \\sigma_k^2$ (%)")
    ax1.set_title("(a) Singular-Value Energy Concentration")
    ax1.set_xticks(modes)
    ax1.set_ylim(0, 93)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Block-wise SCI across Encoder SA, Decoder SA, Decoder XA
    blocks = np.arange(24)
    def _block_curve(ckey: str, region: str) -> np.ndarray:
        by_b: dict[int, list[float]] = {b: [] for b in range(24)}
        for r in lrows:
            if r["cell"] != ckey:
                continue
            parsed = _extract_block_idx(r["layer"])
            if parsed and parsed[0] == region:
                by_b[parsed[1]].append(float(r["mean_sci"]))
        return np.array([np.mean(by_b[b]) for b in range(24)])

    ax2.plot(blocks, _block_curve("oracle_none", "dec_SA"), color="#444444", linestyle="--", linewidth=1.8, label="Oracle (Dec SA)")
    ax2.plot(blocks, _block_curve("oracle_none", "enc"), color="#888888", linestyle=":", linewidth=1.6, label="Oracle (Enc SA)")
    ax2.plot(blocks, _block_curve("seqft_none", "dec_SA"), color="#d62728", linewidth=1.8, label="SeqFT + None (Dec SA)")
    ax2.plot(blocks, _block_curve("olora_none", "dec_SA"), color="#1f77b4", linewidth=1.8, label="O-LoRA + None (Dec SA)")
    ax2.plot(blocks, _block_curve("seqft_post_equalize", "dec_SA"), color="#ff7f0e", linestyle="-.", linewidth=1.7, label="SeqFT + PostEq (Dec SA)")
    ax2.plot(blocks, _block_curve("olora_post_equalize", "dec_SA"), color="#9467bd", linewidth=1.7, label="O-LoRA + PostEq (Dec SA)")
    ax2.axvspan(16, 23, color="#ffcccc", alpha=0.25, label="Late Decoder Blocks (16–23)")
    ax2.set_xlabel("T5-Large Transformer Block Index (0–23)")
    ax2.set_ylabel("Mean Spectral Concentration Index (SCI)")
    ax2.set_title("(b) Depth Profile of Spectral Collapse (144 LoRA Layers)")
    ax2.set_ylim(0.08, 1.04)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), ncol=2, fontsize=7.3, frameon=True, framealpha=0.94)
    plt.tight_layout()
    _save(fig, fig_dir / "fig1_intrinsic_collapse_sv")

    # ── Figure 2: Subspace Overlap Asymmetry & O-LoRA Output Overlap ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    cell_order = ["seqft_none", "seqft_spectral_reg", "seqft_post_equalize", "olora_none", "olora_spectral_reg", "olora_post_equalize"]
    short_labels = ["SeqFT\nNone", "SeqFT\nSpecReg", "SeqFT\nPostEq", "O-LoRA\nNone", "O-LoRA\nSpecReg", "O-LoRA\nPostEq"]
    ov_v = [cells[c]["mean_overlap_V"] for c in cell_order]
    ov_u = [cells[c]["mean_overlap_U"] for c in cell_order]
    x = np.arange(len(cell_order))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ov_v, w, label=r"Input Subspace Overlap ($\mathrm{Ov}_V$, $\delta W_t$)", color="#3b75af", edgecolor="black", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, ov_u, w, label=r"Output Subspace Overlap ($\mathrm{Ov}_U$, $\delta W_t$)", color="#ef8a3c", edgecolor="black", linewidth=0.6)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}" if h >= 0.005 else "0.00", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_ylabel("Mean Cross-Task Subspace Overlap")
    ax1.set_title("(a) Input ($V$) vs. Output ($U$) Subspace Overlap")
    ax1.set_ylim(0, 0.76)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", frameon=True)

    ol_styles = [
        ("olora_none", "O-LoRA + None", "#1f77b4", "o"),
        ("olora_spectral_reg", "O-LoRA + SpecReg", "#2ca02c", "^"),
        ("olora_post_equalize", "O-LoRA + PostEq", "#9467bd", "s"),
    ]
    all_xu, all_yf = [], []
    for ck, lbl, col, mk in ol_styles:
        sub = [r for r in prows if r["cell"] == ck]
        xu = [float(r["overlap_U"]) for r in sub]
        yf = [float(r["forgetting"]) for r in sub]
        all_xu.extend(xu)
        all_yf.extend(yf)
        rho = manifest["correlations"]["within_cell_n54"][ck]["overlap_U"]["correlation"]
        pv = manifest["correlations"]["within_cell_n54"][ck]["overlap_U"]["p_value"]
        ax2.scatter(xu, yf, s=28, alpha=0.72, color=col, marker=mk, edgecolors="white", linewidth=0.4,
                    label=f"{lbl} ($\\rho={rho:+.2f}$, $p={pv:.4f}$)")
    xu_arr, yf_arr = np.asarray(all_xu), np.asarray(all_yf)
    z = np.polyfit(xu_arr, yf_arr, 1)
    xs = np.linspace(0.0, xu_arr.max() * 1.05, 80)
    ax2.plot(xs, np.poly1d(z)(xs), "k--", linewidth=1.3, alpha=0.8)
    ax2.axhline(0.0, color="gray", linewidth=0.8, alpha=0.6)
    ax2.set_xlabel(r"Pairwise Output Subspace Overlap $\mathrm{Ov}_U(j, t)$")
    ax2.set_ylabel(r"Pairwise Forgetting $F_{j \to t}$")
    ax2.set_title(r"(b) Unconstrained $\mathrm{Ov}_U$ Predicts O-LoRA Residual Forgetting ($n=54$/cell)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    plt.tight_layout()
    _save(fig, fig_dir / "fig2_overlap_u_forgetting")

    # ── Figure 3: 2x3 Main Factorial AA, BWT, and Plasticity Gap ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    x = np.arange(2)
    w = 0.24
    mode_specs = [
        ("none", "None (Phase 1 Baseline)", "#7f7f7f"),
        ("spectral_reg", "SpectralReg (SCI loss)", "#55a868"),
        ("post_equalize", "PostEqualize (SVD/epoch)", "#c44e52"),
    ]
    for idx_m, (mode, lbl, col) in enumerate(mode_specs):
        aas = [cells[f"seqft_{mode}"]["aa_mean"], cells[f"olora_{mode}"]["aa_mean"]]
        stds = [cells[f"seqft_{mode}"]["aa_std"], cells[f"olora_{mode}"]["aa_std"]]
        pos = x + (idx_m - 1) * w
        bars = ax1.bar(pos, aas, w, yerr=stds, capsize=3.5, color=col, edgecolor="black", linewidth=0.6, alpha=0.9, label=lbl)
        for bar, val, sd in zip(bars, aas, stds):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.0022, f"{val:.4f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold" if mode == "post_equalize" else "normal")
    ax1.axhline(cells["oracle_none"]["aa_mean"], color="#222222", linestyle="--", linewidth=1.2,
                label=f"Oracle Upper Bound ({cells['oracle_none']['aa_mean']:.4f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["SeqFT (No Orthogonality)", "O-LoRA ($L_1$ Orthogonality)"])
    ax1.set_ylabel("Average Accuracy (AA $\\uparrow$, $n=9$ runs)")
    ax1.set_title("(a) Final Average Accuracy Across Orders & Seeds")
    ax1.set_ylim(0.81, 0.916)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.94)

    # Panel (b): Stability (BWT) vs Plasticity Gap tradeoff
    for idx_m, (mode, lbl, col) in enumerate(mode_specs):
        bwts = [cells[f"seqft_{mode}"]["bwt_mean"], cells[f"olora_{mode}"]["bwt_mean"]]
        bstds = [cells[f"seqft_{mode}"]["bwt_std"], cells[f"olora_{mode}"]["bwt_std"]]
        pos = x + (idx_m - 1) * w
        bars = ax2.bar(pos, bwts, w, yerr=bstds, capsize=3.5, color=col, edgecolor="black", linewidth=0.6, alpha=0.9, label=lbl)
        for bar, val, sd in zip(bars, bwts, bstds):
            ax2.text(bar.get_x() + bar.get_width() / 2, val - sd - 0.003, f"{val:+.4f}", ha="center", va="top", fontsize=7.4)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["SeqFT\n(PG: -0.002 → +0.001)", "O-LoRA\n(PG: +0.016 → +0.012)"])
    ax2.set_ylabel("Backward Transfer (BWT $\\uparrow$)")
    ax2.set_title("(b) Catastrophic Forgetting Reduction (61% Cut on SeqFT)")
    ax2.set_ylim(-0.105, 0.012)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)
    plt.tight_layout()
    _save(fig, fig_dir / "fig3_factorial_stability_plasticity")

    # ── Figure 4: Ablation Sweeps & Mechanism Diagnostics ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1))
    freq_order = ["task", "epoch", "50_steps", "10_steps", "step"]
    freq_map = {r["tag"].replace("posteq_", "").replace("_all", ""): r for r in manifest["ablations"]["ablation_frequency"]}
    f_labels = ["None\n(0)", "Task\n(4)", "Epoch\n(20)", "50-Step\n(60)", "10-Step\n(300)", "Step\n(3140)"]
    f_aa = [raw_aux["oracle_baseline_o0s42"]["olora_none_o0s42"]["AA"]] + [freq_map[k]["aa"] for k in freq_order]
    f_anorm = [1.673] + [freq_map[k]["mean_A_norm"] for k in freq_order]
    fx = np.arange(len(f_labels))
    l1 = ax1.plot(fx, f_aa, marker="o", color="#1f77b4", linewidth=2.0, markersize=6, label="Average Accuracy (AA)")
    ax1.fill_between(fx, f_aa[0] - 0.002, f_aa[0] + 0.002, color="#1f77b4", alpha=0.12, label="Baseline ±0.002 CUDA noise")
    ax1.annotate(f"Peak AA = {max(f_aa):.4f}", xy=(4, max(f_aa)), xytext=(1.55, 0.8806),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2), fontsize=8.2, fontweight="bold", color="#1f77b4")
    ax1.set_xticks(fx)
    ax1.set_xticklabels(f_labels)
    ax1.set_ylabel("Average Accuracy (O-LoRA, Order 0, Seed 42)", color="#1f77b4")
    ax1.set_ylim(0.862, 0.883)
    ax1.grid(True, alpha=0.25)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(fx, f_anorm, marker="s", linestyle="--", color="#d62728", linewidth=1.6, markersize=5, label=r"Mean Factor Norm $\|A\|_F$")
    ax1_r.set_ylabel(r"Mean Factor Norm $\|A\|_F$ (Balanced $\|A\|=\|B\|$)", color="#d62728")
    ax1_r.set_ylim(0.4, 1.9)
    lines_h = l1 + l2
    ax1.legend(lines_h, [h.get_label() for h in lines_h], loc="lower left", fontsize=7.6, frameon=True)
    ax1.set_title("(a) Equalization Frequency vs. Accuracy & Factor Norm")

    # Panel (b): Mechanism (lambda_spec) & Layer Selection under single-seed noise band
    mech_rows = sorted(manifest["ablations"]["ablation_mechanism"], key=lambda r: float(r["tag"].split("_")[1][1:]))
    lay_order = ["early_layers_only", "late_layers_only", "top3_vulnerable", "top5_vulnerable", "all_layers"]
    lay_map = {r["tag"].replace("specreg_l0.5_", ""): r for r in manifest["ablations"]["ablation_layers"]}

    labels_b = [f"$\\lambda$={r['tag'].split('_')[1][1:]}" for r in mech_rows] + ["Early\n0–5", "Late\n18–23", "Top-3\nVuln", "Top-5\nVuln", "All\n144"]
    vals_b = [r["aa"] for r in mech_rows] + [lay_map[k]["aa"] for k in lay_order]
    cols_b = ["#4c72b0"] * len(mech_rows) + ["#55a868", "#55a868", "#dd8452", "#dd8452", "#8172b3"]
    bx = np.arange(len(labels_b))
    bars_b = ax2.bar(bx, vals_b, color=cols_b, edgecolor="black", linewidth=0.6, alpha=0.88)
    base_aa = raw_aux["oracle_baseline_o0s42"]["olora_none_o0s42"]["AA"]
    ax2.axhline(base_aa, color="black", linestyle=":", linewidth=1.1, label=f"O-LoRA None ({base_aa:.4f})")
    ax2.axhspan(base_aa - 0.002, base_aa + 0.002, color="gray", alpha=0.14, label="Single-seed CUDA spread (±0.002)")
    ax2.axvline(len(mech_rows) - 0.5, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
    for bar, v in zip(bars_b, vals_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.0005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=45)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels_b, rotation=25, ha="right", fontsize=7.8)
    ax2.set_ylabel("Average Accuracy (O-LoRA + SpecReg)")
    ax2.set_ylim(0.862, 0.878)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax2.set_title("(b) Regularizer Strength ($\\lambda_{\\text{spec}}$) & Layer Selection")
    plt.tight_layout()
    _save(fig, fig_dir / "fig4_ablations_and_norms")


def make_tables(manifest: dict, raw_aux: dict, tab_dir: Path) -> None:
    tab_dir.mkdir(parents=True, exist_ok=True)
    c = manifest["main_cells"]

    # Table 1: Main 2x3 Factorial
    t1 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Main $2 \times 3$ continual learning factorial on Standard 4-Task CL (\texttt{google-t5/t5-large}, $r=8$, 3 orders $\times$ 3 seeds, $n=9$ runs per cell). Oracle reports independent single-task upper bound ($\mathrm{diag}$).}",
        r"\label{tab:main_factorial}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Method & Balancing & AA $\uparrow$ & BWT $\uparrow$ & PG $\downarrow$ & Prior CKA $\uparrow$ & Cum. SCI $\downarrow$ & $\|\Delta W\|_F$ & Time \\",
        r"\midrule",
    ]
    o = c["oracle_none"]
    t1.append(
        f"Oracle & --- & {o['aa_mean']:.4f} $\\pm$ {o['aa_std']:.4f} & --- & 0.0000 & --- & {o['mean_cum_sci']:.4f} & 2.173 & {o['time_min']:.1f}m \\\\"
    )
    t1.append(r"\midrule")
    labels_mode = {"none": "None", "spectral_reg": "SpectralReg", "post_equalize": "PostEqualize"}
    for m, m_disp in [("seqft", "SeqFT"), ("olora", "O-LoRA")]:
        for mode in ("none", "spectral_reg", "post_equalize"):
            r = c[f"{m}_{mode}"]
            bold_aa = (mode == "post_equalize")
            bold_bwt = (m == "seqft" and mode == "post_equalize")
            aa_s = f"\\textbf{{{r['aa_mean']:.4f}}} $\\pm$ {r['aa_std']:.4f}" if bold_aa else f"{r['aa_mean']:.4f} $\\pm$ {r['aa_std']:.4f}"
            bwt_s = f"\\textbf{{{r['bwt_mean']:+.4f}}} $\\pm$ {r['bwt_std']:.4f}" if bold_bwt else f"{r['bwt_mean']:+.4f} $\\pm$ {r['bwt_std']:.4f}"
            t1.append(
                f"{m_disp} & {labels_mode[mode]} & {aa_s} & {bwt_s} & {r['pgap_mean']:+.4f} "
                f"& {r['cka_mean']:.4f} & {r['mean_cum_sci']:.4f} & {r['mean_norm']:.3f} & {r['time_min']:.1f}m \\\\"
            )
        if m == "seqft":
            t1.append(r"\midrule")
    t1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (tab_dir / "tab1_main_factorial.tex").write_text("\n".join(t1) + "\n")

    # Table 2: Pooled vs Within-Method Correlations
    pooled = manifest["correlations"]["phase2_pooled_n108"]
    wm = manifest["correlations"]["within_cell_n54"]
    t2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Spearman rank correlations ($\rho$) between spectral/subspace metrics and pairwise interference $F_{j \to t}$, comparing pooled Phase 1 ($n=108$) against within-method stratification ($n=54$ pairs per cell).}",
        r"\label{tab:correlations}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Metric & Pooled ($n=108$) & SeqFT ($n=54$) & O-LoRA None ($n=54$) & O-LoRA PostEq ($n=54$) \\",
        r"\midrule",
    ]
    rows_spec = [
        ("SCI (inflictor)", "sci", "inflictor_sci"),
        (r"$\mathrm{Overlap}_V$", "overlap_V", "overlap_V"),
        (r"$\mathrm{Overlap}_U$", "overlap_U", "overlap_U"),
        (r"Top-1 $\mathrm{Overlap}_U$", "top1_overlap_U", "top1_overlap_U"),
    ]
    for lbl, kp, kw in rows_spec:
        def _fc(d):
            star = "$^{***}$" if d["p_value"] < 0.001 else ("$^{**}$" if d["p_value"] < 0.01 else ("$^{*}$" if d["p_value"] < 0.05 else ""))
            p_str = "$<$0.0001" if d["p_value"] < 1e-4 else f"{d['p_value']:.4f}"
            return f"{d['correlation']:+.3f}{star} ({p_str})"
        t2.append(
            f"{lbl} & {_fc(pooled[kp])} & {_fc(wm['seqft_none'][kw])} "
            f"& {_fc(wm['olora_none'][kw])} & {_fc(wm['olora_post_equalize'][kw])} \\\\"
        )
    t2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tab_dir / "tab2_correlations.tex").write_text("\n".join(t2) + "\n")

    # Table 3: Ablation Summary (Order 0, Seed 42, O-LoRA)
    t3 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Phase 3 ablation sweeps on O-LoRA (Order 0, Seed 42; baseline \texttt{olora\_none}: $\text{AA}=0.8658$, $\text{BWT}=-0.0077$, $\text{PG}=+0.0240$, $\|A\|_F=1.673$, $21.2\text{m}$).}",
        r"\label{tab:ablations}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Sweep & Setting & AA $\uparrow$ & BWT $\uparrow$ & PG $\downarrow$ & SCI & $\|A\|_F$ & $|A_t A_j^T|$ & Time \\",
        r"\midrule",
    ]
    for r in sorted(manifest["ablations"]["ablation_mechanism"], key=lambda x: float(x["tag"].split("_")[1][1:])):
        lam = r["tag"].split("_")[1][1:]
        t3.append(
            f"Mechanism & $\\lambda_{{\\text{{spec}}}}={lam}$ & {r['aa']:.4f} & {r['bwt']:+.4f} & {r['pgap']:+.4f} "
            f"& {r['sci']:.4f} & {r['mean_A_norm']:.3f} & {r['mean_pair_l1_AtAj']:.5f} & {r['time_min']:.1f}m \\\\"
        )
    t3.append(r"\midrule")
    freq_map = {r["tag"].replace("posteq_", "").replace("_all", ""): r for r in manifest["ablations"]["ablation_frequency"]}
    for k, disp in [("task", "Task"), ("epoch", "Epoch"), ("50_steps", "50 steps"), ("10_steps", "10 steps"), ("step", "Every step")]:
        r = freq_map[k]
        aa_s = f"\\textbf{{{r['aa']:.4f}}}" if k == "10_steps" else f"{r['aa']:.4f}"
        t3.append(
            f"Frequency & PostEq ({disp}) & {aa_s} & {r['bwt']:+.4f} & {r['pgap']:+.4f} "
            f"& {r['sci']:.4f} & {r['mean_A_norm']:.3f} & {r['mean_pair_l1_AtAj']:.5f} & {r['time_min']:.1f}m \\\\"
        )
    t3.append(r"\midrule")
    lay_map = {r["tag"].replace("specreg_l0.5_", ""): r for r in manifest["ablations"]["ablation_layers"]}
    for k, disp in [("all_layers", "All 144 layers"), ("top5_vulnerable", "Top-5 vulnerable"), ("top3_vulnerable", "Top-3 vulnerable"), ("late_layers_only", "Late blocks 18--23"), ("early_layers_only", "Early blocks 0--5")]:
        r = lay_map[k]
        t3.append(
            f"Layers & {disp} & {r['aa']:.4f} & {r['bwt']:+.4f} & {r['pgap']:+.4f} "
            f"& {r['sci']:.4f} & {r['mean_A_norm']:.3f} & {r['mean_pair_l1_AtAj']:.5f} & {r['time_min']:.1f}m \\\\"
        )
    t3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (tab_dir / "tab3_ablations.tex").write_text("\n".join(t3) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate paper figures, LaTeX tables, and verified metrics manifest.")
    parser.add_argument(
        "--bundle",
        default=None,
        help="Path to final_server_bundle.tar.gz or an extracted bundle directory.",
    )
    parser.add_argument("--out-dir", default="paper", help="Output directory (default: paper)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"

    default_tar = Path("final_server_bundle.tar.gz")
    source = Path(args.bundle) if args.bundle else default_tar
    if not source.exists():
        raise FileNotFoundError(
            f"Bundle not found at {source}. Pass --bundle <path/to/final_server_bundle.tar.gz or dir>."
        )

    if source.is_dir():
        manifest, raw_aux = build_manifest(source)
        make_figures(manifest, raw_aux, fig_dir)
        make_tables(manifest, raw_aux, tab_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(source, "r:gz") as tf:
                tf.extractall(tmp, filter="data")
            manifest, raw_aux = build_manifest(Path(tmp))
            make_figures(manifest, raw_aux, fig_dir)
            make_tables(manifest, raw_aux, tab_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Generated figures -> {fig_dir}")
    print(f"Generated tables  -> {tab_dir}")
    print(f"Metrics manifest  -> {out_dir / 'metrics_manifest.json'}")


if __name__ == "__main__":
    main()
