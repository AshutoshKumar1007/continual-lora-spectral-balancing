"""
Tests for config loading, benchmark registry, task orderings, and CL metrics.

Run: pytest tests/test_benchmark.py -v
"""

import numpy as np
import pytest

from src.data.benchmark import TASK_REGISTRY, format_task_example, stratified_indices
from src.data.task_orders import STANDARD_ORDERS, get_task_order, resolve_task_orders
from src.utils.config import load_config
from src.utils.metrics import (
    average_accuracy_at_step,
    compute_cl_metrics,
    compute_pairwise_forgetting,
)


class TestConfigs:
    @pytest.mark.parametrize(
        "cfg_name",
        [
            "configs/base.yaml",
            "configs/phase1_baseline.yaml",
            "configs/phase2_analysis.yaml",
            "configs/phase3_intervention.yaml",
            "configs/phase4_extended.yaml",
        ],
    )
    def test_all_configs_load_and_resolve(self, cfg_name):
        cfg = load_config(cfg_name)
        assert "model" in cfg
        assert "lora" in cfg
        assert "r" in cfg["lora"]
        assert "training" in cfg
        assert "batch_size" in cfg["training"]
        assert "num_epochs" in cfg["training"]
        assert "benchmark" in cfg

    def test_compute_overlays_decouple_hardware_specs(self):
        l40s = load_config("configs/phase1_baseline.yaml", compute_path="configs/compute/l40s_48gb.yaml")
        assert l40s["model"]["dtype"] == "bfloat16"
        assert l40s["model"]["gradient_checkpointing"] is False
        assert l40s["training"]["batch_size"] == 32
        assert l40s["benchmark"]["samples_per_task"] == 5000

        t4 = load_config("configs/phase1_baseline.yaml", compute_path="configs/compute/t4_16gb.yaml")
        assert t4["model"]["dtype"] == "float32"
        assert t4["model"]["gradient_checkpointing"] is True
        assert t4["training"]["batch_size"] == 8

        cpu = load_config("configs/phase1_baseline.yaml", compute_path="configs/compute/cpu.yaml")
        assert cpu["compute"]["device"] == "cpu"
        assert cpu["compute"]["num_workers"] == 0

    def test_all_benchmark_tasks_exist_in_registry(self):
        cfg = load_config("configs/base.yaml")
        for bname, task_list in cfg["benchmark"]["tasks"].items():
            for t in task_list:
                assert t in TASK_REGISTRY, f"{bname} references missing task {t}"

    def test_phase4_order_resolution_matches_15_tasks(self):
        cfg = load_config("configs/phase4_extended.yaml")
        bname = cfg["benchmark"]["name"]
        assert bname == "large_15task"
        tasks = cfg["benchmark"]["tasks"][bname]
        orders = resolve_task_orders(cfg["benchmark"], bname)
        assert len(orders) == 3
        ordered = get_task_order(tasks, orders, 1)
        assert len(ordered) == 15
        assert set(ordered) == set(tasks)


class TestTaskOrders:
    def test_identity_order(self):
        tasks = ["a", "b", "c", "d"]
        perm = [[0, 1, 2, 3]]
        assert get_task_order(tasks, perm, 0) == tasks

    def test_reverse_order(self):
        tasks = ["a", "b", "c", "d"]
        perm = [[3, 2, 1, 0]]
        assert get_task_order(tasks, perm, 0) == ["d", "c", "b", "a"]

    def test_invalid_index(self):
        with pytest.raises(ValueError):
            get_task_order(["a", "b"], [[0, 1]], 5)

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            get_task_order(["a", "b", "c"], [[0, 1]], 0)

    def test_standard_orders_valid(self):
        for _, orders in STANDARD_ORDERS.items():
            for order in orders:
                assert sorted(order) == list(range(len(order)))


class TestTaskRegistry:
    def test_core_and_extended_tasks_present(self):
        required_tasks = ["ag_news", "amazon", "yelp", "dbpedia", "yahoo", "boolq", "mnli", "imdb"]
        for task in required_tasks:
            assert task in TASK_REGISTRY

    def test_all_tasks_have_distinct_train_and_eval_splits(self):
        for task_name, info in TASK_REGISTRY.items():
            assert info["split"] == "train"
            assert info["eval_split"] != "train", f"{task_name} leaks train into eval"

    def test_format_task_example_single_and_pair(self):
        inp, tgt = format_task_example("ag_news", {"text": "Stocks rose.", "label": 2})
        assert "Stocks rose." in inp
        assert tgt == "Business"

        inp2, tgt2 = format_task_example(
            "boolq", {"question": "Is sky blue?", "passage": "The sky is blue.", "label": 1}
        )
        assert "Is sky blue?" in inp2
        assert tgt2 == "True"

    def test_stratified_indices_balances_classes(self):
        labels = [0] * 100 + [1] * 10 + [2] * 10
        idx = stratified_indices(labels, max_samples=15, seed=42)
        sampled = [labels[i] for i in idx]
        assert len(idx) == 15
        assert sampled.count(0) == 5
        assert sampled.count(1) == 5
        assert sampled.count(2) == 5


class TestCLMetrics:
    def test_perfect_accuracy(self):
        acc = np.ones((4, 4))
        metrics = compute_cl_metrics(acc)
        assert metrics["AA"] == pytest.approx(1.0)
        assert metrics["BWT"] == pytest.approx(0.0)

    def test_complete_forgetting(self):
        acc = np.eye(4)
        acc[-1, :] = [0, 0, 0, 1]
        metrics = compute_cl_metrics(acc)
        assert metrics["AA"] == pytest.approx(0.25)
        assert metrics["BWT"] < 0

    def test_fwt_and_oracle_plasticity_gap(self):
        acc = np.array([
            [0.8, 0.3, 0.2],
            [0.7, 0.85, 0.4],
            [0.6, 0.75, 0.9],
        ])
        baseline = np.array([0.2, 0.2, 0.2])
        oracle = np.array([0.9, 0.9, 0.92])
        metrics = compute_cl_metrics(acc, baseline_accs=baseline, oracle_accs=oracle)
        # FWT: ((0.3 - 0.2) + (0.4 - 0.2)) / 2 = 0.15
        assert metrics["FWT"] == pytest.approx(0.15)
        assert metrics["plasticity_gap"] == pytest.approx([0.1, 0.05, 0.02])

    def test_pairwise_forgetting(self):
        acc = np.array([
            [0.9, 0.0, 0.0],
            [0.7, 0.8, 0.0],
            [0.5, 0.6, 0.9],
        ])
        pf = compute_pairwise_forgetting(acc)
        assert pf[1, 0] == pytest.approx(0.2)
        assert pf[2, 0] == pytest.approx(0.2)
        assert pf[2, 1] == pytest.approx(0.2)
        assert np.isnan(pf[0, 1])

    def test_running_aa(self):
        acc = np.array([
            [0.9, 0.0, 0.0],
            [0.7, 0.8, 0.0],
            [0.5, 0.6, 0.9],
        ])
        assert average_accuracy_at_step(acc, 0) == pytest.approx(0.9)
        assert average_accuracy_at_step(acc, 1) == pytest.approx(0.75)
