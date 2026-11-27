"""
Data loading and task ordering for continual learning benchmarks.

Heavy dependencies (datasets, transformers) are imported lazily so that
analysis-only code paths don't require a GPU environment.
"""

from src.data.task_orders import get_task_order, STANDARD_ORDERS

# Lazy imports — CLBenchmark / load_task_dataset need HuggingFace datasets
def __getattr__(name):
    if name in ("CLBenchmark", "load_task_dataset", "TASK_REGISTRY"):
        from src.data import benchmark
        return getattr(benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "get_task_order", "STANDARD_ORDERS",
    "CLBenchmark", "load_task_dataset", "TASK_REGISTRY",
]
