"""
Publication-quality plotting for spectral analysis results.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})


def _save_figure(fig: plt.Figure, save_path: str | Path | None, also_png: bool = True, close: bool = True) -> None:
    if not save_path:
        return
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    if also_png and p.suffix.lower() == ".pdf":
        fig.savefig(p.with_suffix(".png"))
    if close:
        plt.close(fig)
    logger.info("Saved -> %s", p)


def plot_spectral_heatmap(
    metric_matrix: np.ndarray,
    layer_names: list[str],
    task_names: list[str],
    title: str = "Spectral Concentration Across Layers and Tasks",
    metric_label: str = "SCI",
    fmt: str = ".2f",
    save_path: str | Path | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> plt.Figure:
    """Heatmap of a spectral metric across layers x tasks."""
    fig, ax = plt.subplots(figsize=(3.5 + len(task_names) * 1.2, max(4, 2 + len(layer_names) * 0.3)))
    short_names = [_shorten_layer_name(n) for n in layer_names]

    sns.heatmap(
        metric_matrix,
        xticklabels=task_names,
        yticklabels=short_names,
        annot=len(layer_names) <= 24,
        fmt=fmt,
        cmap="YlOrRd",
        ax=ax,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": metric_label},
    )
    ax.set_title(title)
    ax.set_xlabel("Task")
    ax.set_ylabel("Layer")
    _save_figure(fig, save_path)
    return fig


def plot_forgetting_trajectory(
    acc_matrix: np.ndarray,
    task_names: list[str],
    title: str = "Per-Task Accuracy Trajectory",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Line plot showing how each task's accuracy evolves as new tasks are added."""
    T = acc_matrix.shape[0]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, max(T, 2)))

    for task_idx in range(T):
        trajectory = acc_matrix[task_idx:, task_idx]
        x = list(range(task_idx, T))
        ax.plot(
            x, trajectory,
            marker="o", markersize=5,
            color=colors[task_idx],
            label=task_names[task_idx],
            linewidth=2,
        )

    ax.set_xlabel("After training on task #")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_xticks(range(T))
    ax.set_xticklabels(task_names, rotation=30, ha="right")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    _save_figure(fig, save_path)
    return fig


def plot_sir_vs_forgetting(
    x_values: list[float],
    forgetting_values: list[float],
    labels: list[str] | None = None,
    x_label: str = "Spectral Concentration Index (SCI)",
    y_label: str = "Pairwise Forgetting",
    title: str = "Spectral Metric vs Forgetting",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Scatter plot with trend line and Spearman correlation badge."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x_values, forgetting_values, s=55, alpha=0.8, edgecolors="black", zorder=3)

    if labels:
        for i, label in enumerate(labels):
            ax.annotate(
                label,
                (x_values[i], forgetting_values[i]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )

    x = np.asarray(x_values, dtype=float)
    y = np.asarray(forgetting_values, dtype=float)
    if len(x) >= 3 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, p(x_line), "r--", alpha=0.75, linewidth=1.5, label="Linear trend")

        from scipy import stats
        rho, p_val = stats.spearmanr(x, y)
        ax.text(
            0.05, 0.95,
            f"Spearman ρ = {rho:.3f} (p = {p_val:.3g}, n = {len(x)})",
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6),
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    _save_figure(fig, save_path)
    return fig


def plot_subspace_overlap_heatmap(
    overlap_matrix: np.ndarray,
    task_names: list[str],
    title: str = "Cross-Task Subspace Overlap",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Heatmap of pairwise subspace overlap between tasks."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        overlap_matrix,
        xticklabels=task_names,
        yticklabels=task_names,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        ax=ax,
        vmin=0,
        vmax=1,
        square=True,
        cbar_kws={"label": "Overlap"},
    )
    ax.set_title(title)
    _save_figure(fig, save_path)
    return fig


def plot_singular_value_distribution(
    singular_values_dict: dict[str, np.ndarray],
    title: str = "Singular Value Distribution",
    save_path: str | Path | None = None,
    max_layers: int = 6,
) -> plt.Figure:
    """Bar chart showing singular value distribution for selected layers."""
    layers = list(singular_values_dict.keys())[:max_layers]
    n = max(1, len(layers))
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, layer in zip(axes, layers):
        s = singular_values_dict[layer]
        r = len(s)
        ax.bar(range(r), s, color="steelblue", alpha=0.85)
        ax.set_title(_shorten_layer_name(layer), fontsize=9)
        ax.set_xlabel("Mode")
        if ax == axes[0]:
            ax.set_ylabel("σᵢ")
        ax.set_xticks(range(r))

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_method_comparison_bar(
    method_metrics: dict[str, dict[str, float]],
    metric_name: str = "AA",
    title: str = "Method Comparison",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Bar chart comparing methods on a given metric (handles negative BWT cleanly)."""
    methods = list(method_metrics.keys())
    values = [method_metrics[m][metric_name] for m in methods]
    std_key = f"{metric_name}_std"
    stds = [method_metrics[m].get(std_key, 0.0) for m in methods]

    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(methods)), 4))
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(methods), 2)))
    bars = ax.bar(
        methods, values,
        yerr=stds if any(stds) else None,
        capsize=4,
        color=colors, edgecolor="black", alpha=0.85,
    )

    span = max(max(abs(v) for v in values), 0.05)
    offset = 0.03 * span
    for bar, val in zip(bars, values):
        y_pos = val + offset if val >= 0 else val - offset
        va = "bottom" if val >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{val:.3f}",
            ha="center",
            va=va,
            fontsize=9,
        )

    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_ylabel(metric_name)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    _save_figure(fig, save_path)
    return fig


def _shorten_layer_name(name: str) -> str:
    """Shorten a long module name for plot labels."""
    name = name.replace("base_model.model.", "")
    name = name.replace("encoder.block.", "enc.")
    name = name.replace("decoder.block.", "dec.")
    name = name.replace(".layer.0.SelfAttention.", ".SA.")
    name = name.replace(".layer.1.EncDecAttention.", ".XA.")
    name = name.replace(".layer.0.self_attn.", ".SA.")
    return name
