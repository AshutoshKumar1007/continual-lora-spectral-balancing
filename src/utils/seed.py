"""
Reproducibility utilities.

Sets all random seeds for Python, NumPy, PyTorch (CPU + CUDA),
and enables deterministic CuDNN behaviour safely.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Pin every source of randomness for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # warn_only=True prevents crashes on CUDA ops inside T5/CrossEntropy without deterministic kernels
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        try:
            torch.use_deterministic_algorithms(True)
        except AttributeError:
            pass
    except AttributeError:
        pass
