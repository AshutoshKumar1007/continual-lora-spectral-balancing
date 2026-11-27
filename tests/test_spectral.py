"""
Tests for spectral, forgetting, correlation, and CKA analysis functions.

Runs on CPU with NumPy/SciPy even when PyTorch is absent.
Run: pytest tests/test_spectral.py -v
"""

import numpy as np
import pytest

from src.analysis.cka import compute_layer_cka_matrix, kernel_cka, linear_cka
from src.analysis.visualize import (
    plot_forgetting_trajectory,
    plot_method_comparison_bar,
    plot_singular_value_distribution,
    plot_sir_vs_forgetting,
    plot_spectral_heatmap,
    plot_subspace_overlap_heatmap,
)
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
    compute_effective_rank,
    compute_effective_rank_r2,
    compute_grassmann_distance,
    compute_pair_subspace_metrics,
    compute_principal_angles,
    compute_sci,
    compute_sir,
    compute_spectral_entropy,
    compute_subspace_overlap,
    compute_top1_alignment,
    compute_top_k_energy,
)


class TestSIR:
    def test_balanced_spectrum(self):
        s = np.array([1.0, 1.0, 1.0, 1.0])
        assert compute_sir(s) == pytest.approx(1.0, abs=0.01)

    def test_imbalanced_spectrum(self):
        s = np.array([10.0, 1.0, 0.1, 0.01])
        assert compute_sir(s) == pytest.approx(1000.0, rel=0.01)

    def test_rank_one_collapse_not_one(self):
        """Rank-1 collapse with zero tail must yield maximal SIR, NOT 1.0."""
        s = np.array([10.0, 0.0, 0.0, 0.0])
        assert compute_sir(s) >= 1e7

    def test_unsorted_input_handled(self):
        s = np.array([1.0, 5.0, 3.0])
        assert compute_sir(s) == pytest.approx(5.0, abs=0.01)


class TestSpectralEntropyAndSCI:
    def test_uniform_max_entropy_and_min_sci(self):
        r = 8
        s = np.ones(r)
        assert compute_spectral_entropy(s) == pytest.approx(np.log(r), abs=1e-4)
        assert compute_effective_rank(s) == pytest.approx(r, abs=1e-3)
        assert compute_sci(s) == pytest.approx(1.0 / r, abs=1e-5)
        assert compute_effective_rank_r2(s) == pytest.approx(r, abs=1e-3)

    def test_single_component_collapse(self):
        s = np.array([10.0, 0.0, 0.0, 0.0])
        assert compute_spectral_entropy(s) == pytest.approx(0.0, abs=1e-5)
        assert compute_sci(s) == pytest.approx(1.0, abs=1e-5)
        assert compute_effective_rank(s) == pytest.approx(1.0, abs=1e-3)
        assert compute_effective_rank_r2(s) == pytest.approx(1.0, abs=1e-3)


class TestTopKEnergy:
    def test_single_dominant(self):
        s = np.array([10.0, 0.01, 0.01])
        assert compute_top_k_energy(s, k=1) > 0.99

    def test_uniform(self):
        s = np.ones(4)
        assert compute_top_k_energy(s, k=1) == pytest.approx(0.25, abs=1e-4)


class TestSubspaceGeometry:
    def test_identical_subspaces(self):
        U = np.eye(5, 3)
        assert compute_subspace_overlap(U, U, r=3) == pytest.approx(1.0, abs=1e-5)
        assert compute_top1_alignment(U, U) == pytest.approx(1.0, abs=1e-5)
        assert compute_grassmann_distance(U, U, r=3) < 1e-4

    def test_orthogonal_subspaces(self):
        U1 = np.zeros((6, 2))
        U1[:2, :2] = np.eye(2)
        U2 = np.zeros((6, 2))
        U2[2:4, :2] = np.eye(2)
        assert compute_subspace_overlap(U1, U2, r=2) == pytest.approx(0.0, abs=1e-5)
        angles = compute_principal_angles(U1, U2, r=2)
        assert all(abs(a - np.pi / 2) < 1e-4 for a in angles)

    def test_pair_subspace_metrics_U_and_V(self):
        svd_s = {"U": np.eye(6, 2), "Vh": np.eye(2, 6)}
        svd_t = {"U": np.eye(6, 2), "Vh": np.roll(np.eye(2, 6), 2, axis=1)}
        m = compute_pair_subspace_metrics(svd_s, svd_t)
        assert m["overlap_U"] == pytest.approx(1.0)
        assert m["overlap_V"] == pytest.approx(0.0)


class TestForgettingAndCorrelation:
    def test_analyze_layer_spectrum_keys(self):
        result = analyze_layer_spectrum(np.array([3.0, 2.0, 1.0]))
        expected = {
            "sir", "spectral_entropy", "effective_rank",
            "sci", "effective_rank_r2", "top1_energy", "top2_energy",
            "norm", "max_sv", "min_sv", "mean_sv",
        }
        assert set(result.keys()) == expected

    def test_pairwise_interference_and_layer_vulnerability(self):
        acc = np.array([
            [0.9, 0.0, 0.0],
            [0.75, 0.85, 0.0],
            [0.6, 0.7, 0.9],
        ])
        pairs = compute_pairwise_interference(acc)
        assert len(pairs) == 3
        assert pairs[0]["forgetting"] == pytest.approx(0.15)

        spectra = {
            "t0": {
                "layer.0": analyze_layer_spectrum([10.0, 0.1, 0.1, 0.1]),
                "layer.1": analyze_layer_spectrum([1.0, 1.0, 1.0, 1.0]),
            }
        }
        ranked = identify_vulnerable_layers(spectra)
        assert ranked[0][0] == "layer.0"

    def test_correlation_constant_safe_and_ols(self):
        res = spectral_forgetting_correlation(
            {"const": [1.0, 1.0, 1.0, 1.0], "mono": [0.2, 0.4, 0.6, 0.8]},
            [0.1, 0.2, 0.3, 0.4],
        )
        assert res["const"]["correlation"] == 0.0
        assert res["const"]["p_value"] == 1.0
        assert res["mono"]["correlation"] == pytest.approx(1.0)

        ols = multi_metric_analysis(
            np.array([[0.2, 1.0], [0.4, 2.0], [0.6, 3.0], [0.8, 4.0]]),
            np.array([0.1, 0.2, 0.3, 0.4]),
            ["f1", "f2"],
        )
        assert ols["r_squared"] == pytest.approx(1.0, abs=1e-4)

        lc = layer_level_correlation({"l1": [1, 2, 3]}, {"l1": [0.1, 0.2, 0.3]})
        assert lc["l1"]["correlation"] == pytest.approx(1.0)


class TestCKA:
    def test_identical_and_scaled_invariant(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 16))
        assert linear_cka(X, 3.5 * X) == pytest.approx(1.0, abs=1e-5)
        assert kernel_cka(X, 3.5 * X) == pytest.approx(1.0, abs=1e-3)

        mats = compute_layer_cka_matrix({"b1": X}, {"b1": X})
        assert mats["b1"] == pytest.approx(1.0, abs=1e-5)


class TestVisualization:
    def test_all_plots_render_without_error(self, tmp_path):
        import matplotlib.pyplot as plt

        fig1 = plot_spectral_heatmap(
            np.array([[0.3, 0.5], [0.2, 0.7]]),
            ["base_model.model.encoder.block.0.layer.0.SelfAttention.q", "base_model.model.encoder.block.1.layer.0.SelfAttention.v"],
            ["ag_news", "amazon"],
            save_path=tmp_path / "heatmap.pdf",
        )
        assert (tmp_path / "heatmap.pdf").exists()
        assert (tmp_path / "heatmap.png").exists()
        plt.close(fig1)

        fig2 = plot_forgetting_trajectory(
            np.array([[0.9, 0.0], [0.7, 0.85]]),
            ["ag_news", "amazon"],
            save_path=tmp_path / "traj.pdf",
        )
        assert (tmp_path / "traj.pdf").exists()
        plt.close(fig2)

        fig3 = plot_sir_vs_forgetting(
            [0.2, 0.4, 0.6, 0.8],
            [0.05, 0.1, 0.2, 0.3],
            labels=["a", "b", "c", "d"],
            save_path=tmp_path / "scatter.pdf",
        )
        assert (tmp_path / "scatter.pdf").exists()
        plt.close(fig3)

        fig4 = plot_subspace_overlap_heatmap(
            np.array([[1.0, 0.2], [0.2, 1.0]]),
            ["ag_news", "amazon"],
            save_path=tmp_path / "overlap.pdf",
        )
        assert (tmp_path / "overlap.pdf").exists()
        plt.close(fig4)

        fig5 = plot_singular_value_distribution(
            {"l1": np.array([3.0, 1.0, 0.5, 0.2]), "l2": np.array([2.0, 1.8, 1.6, 1.4])},
            save_path=tmp_path / "sv.pdf",
        )
        assert (tmp_path / "sv.pdf").exists()
        plt.close(fig5)

        fig6 = plot_method_comparison_bar(
            {"seqft": {"BWT": -0.45, "BWT_std": 0.05}, "olora": {"BWT": -0.05, "BWT_std": 0.02}},
            metric_name="BWT",
            save_path=tmp_path / "bar.pdf",
        )
        assert (tmp_path / "bar.pdf").exists()
        plt.close(fig6)
