"""
Structured logging for experiment tracking.

Provides:
  - Console + file logging with run-level log files
  - JSON-lines metric logging for downstream parsing
  - WandB integration (optional, off by default)
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_LOG_DIR = Path("logs")


def setup_logging(
    run_name: str,
    log_dir: str | Path | None = None,
    level: str = "INFO",
    console: bool = True,
) -> logging.Logger:
    """
    Set up logging that writes to both console and a per-run file.

    Configures `run_name`, `"src"`, and `"__main__"` loggers (clearing/closing
    any prior run handlers first) so per-epoch and per-task logs from `src/`
    modules stream live in stdout/tmux as well as `<run_name>.log` without
    leaking file handles or duplicating lines across sequential runs.
    """
    log_dir = Path(log_dir) if log_dir else _LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)

    log_level = getattr(logging, level.upper())
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers: list[logging.Handler] = []
    fh = logging.FileHandler(log_dir / f"{run_name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    handlers.append(fh)

    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        handlers.append(ch)

    for target_name in dict.fromkeys((run_name, "src", "__main__")):
        target = logging.getLogger(target_name)
        target.setLevel(log_level)
        target.propagate = False
        for old_h in list(target.handlers):
            try:
                old_h.close()
            except Exception:
                pass
        target.handlers.clear()
        for h in handlers:
            target.addHandler(h)

    return logging.getLogger(run_name)


def dump_environment(path: str | Path) -> None:
    """
    Best-effort reproducibility snapshot: key library versions, Python, platform,
    CUDA/GPU, and a full `pip freeze`, written next to each run's resolved_config.yaml.

    Never raises — reproducibility logging must not crash an experiment.
    """
    import json
    import platform
    import subprocess
    import sys

    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        info: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
        }
        for mod in ("torch", "transformers", "peft", "datasets", "numpy", "scipy"):
            try:
                info[mod] = __import__(mod).__version__
            except Exception:
                info[mod] = None
        try:
            import torch

            info["cuda_available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available():
                info["cuda_version"] = torch.version.cuda
                info["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
        try:
            info["pip_freeze"] = subprocess.check_output(
                [sys.executable, "-m", "pip", "freeze"], text=True, stderr=subprocess.DEVNULL
            ).splitlines()
        except Exception:
            info["pip_freeze"] = None
        with open(path, "w") as f:
            json.dump(info, f, indent=2)
    except Exception:
        pass


class MetricLogger:
    """
    Append-only JSON-lines logger for metrics.

    Every call to `log()` writes one line to `<log_dir>/<run_name>_metrics.jsonl`.
    Fields always present: timestamp, step, phase.
    """

    def __init__(self, run_name: str, log_dir: str | Path | None = None):
        log_dir = Path(log_dir) if log_dir else _LOG_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        self._path = log_dir / f"{run_name}_metrics.jsonl"
        self._fp = open(self._path, "a")

    def log(self, step: int, phase: str, **metrics: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "phase": phase,
            **metrics,
        }
        self._fp.write(json.dumps(record) + "\n")
        self._fp.flush()

    def close(self) -> None:
        self._fp.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
