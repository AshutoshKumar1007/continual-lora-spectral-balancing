from .config import load_config, merge_configs, save_config
from .logging import setup_logging, MetricLogger
from .metrics import compute_cl_metrics, average_accuracy_at_step


def set_seed(seed: int = 42):
    """Lazy import wrapper to avoid importing torch at package level."""
    from .seed import set_seed as _set_seed
    _set_seed(seed)
