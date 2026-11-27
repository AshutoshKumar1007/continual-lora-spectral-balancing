"""
YAML config loader with inheritance and optional hardware/compute overlay merging.

Supports `defaults: [base]` to inherit from base.yaml, plus optional
`compute_path` overlays (e.g. `configs/compute/l40s_48gb.yaml`) so all
compute specifications remain strictly decoupled from `src/`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override wins on conflicts."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_config_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        if p.exists():
            return p.resolve()
        if p.parts and p.parts[0] == "configs":
            p = CONFIG_DIR / Path(*p.parts[1:])
        else:
            p = CONFIG_DIR / p
    if not p.suffix:
        p = p.with_suffix(".yaml")
    return p


def load_config(
    path: str | Path,
    compute_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Load a YAML config, resolving `defaults: [base, ...]` inheritance and
    optionally merging a hardware/compute overlay YAML on top.
    """
    resolved = _resolve_config_path(path)
    with open(resolved) as f:
        raw = yaml.safe_load(f) or {}

    defaults = raw.pop("defaults", [])
    merged: dict[str, Any] = {}
    for default_name in defaults:
        parent = load_config(CONFIG_DIR / f"{default_name}.yaml")
        merged = _deep_merge(merged, parent)

    merged = _deep_merge(merged, raw)

    if compute_path is not None:
        compute_resolved = _resolve_config_path(compute_path)
        with open(compute_resolved) as f:
            compute_raw = yaml.safe_load(f) or {}
        compute_raw.pop("defaults", None)
        merged = _deep_merge(merged, compute_raw)

    return merged


def merge_configs(base: dict, cli_overrides: dict) -> dict:
    """Merge CLI overrides (from argparse) into loaded config."""
    return _deep_merge(base, cli_overrides)


def save_config(config: dict, path: str | Path) -> None:
    """Save resolved config to YAML (for reproducibility logging)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
