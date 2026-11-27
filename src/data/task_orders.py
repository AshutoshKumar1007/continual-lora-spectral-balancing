"""
Task orderings for continual-learning NLP benchmarks.

Supports both explicit lists of permutations and config-defined dictionaries
keyed by benchmark tier (standard_cl_4task, standard_cl_5task, large_15task).
"""

from __future__ import annotations

from typing import Any


# Standard orderings used across experiments
STANDARD_ORDERS: dict[str, list[list[int]]] = {
    "canonical": [
        [0, 1, 2, 3],       # AG News -> Amazon -> DBpedia -> Yahoo
        [1, 3, 0, 2],       # Amazon -> Yahoo -> AG News -> DBpedia
        [2, 0, 3, 1],       # DBpedia -> AG News -> Yahoo -> Amazon
    ],
    "canonical_5": [
        [0, 1, 2, 3, 4],
        [3, 1, 4, 0, 2],
        [2, 4, 0, 3, 1],
    ],
    "extended_15": [
        list(range(15)),
        [3, 7, 0, 11, 4, 1, 13, 8, 2, 5, 14, 9, 6, 10, 12],
        [12, 5, 2, 9, 14, 0, 8, 10, 3, 6, 1, 13, 7, 11, 4],
    ],
}


def resolve_task_orders(
    benchmark_cfg: dict[str, Any],
    benchmark_name: str | None = None,
) -> list[list[int]]:
    """
    Resolve a list of permutation lists from benchmark configuration.

    Accepts:
      - benchmark_cfg["orderings"]: list[list[int]] (legacy format)
      - benchmark_cfg["task_orders"]:
          * list[list[int]]
          * dict[str, list[int]] (e.g., {"order_1": [0,1,2,3], ...})
          * dict[str, dict[str, list[int]]] keyed by benchmark_name
    """
    if "orderings" in benchmark_cfg:
        raw = benchmark_cfg["orderings"]
    elif "task_orders" in benchmark_cfg:
        raw = benchmark_cfg["task_orders"]
    else:
        bname = benchmark_name or benchmark_cfg.get("name", "standard_cl_4task")
        if bname == "large_15task":
            return STANDARD_ORDERS["extended_15"]
        if bname == "standard_cl_5task":
            return STANDARD_ORDERS["canonical_5"]
        return STANDARD_ORDERS["canonical"]

    if isinstance(raw, list):
        return raw

    if isinstance(raw, dict):
        bname = benchmark_name or benchmark_cfg.get("name")
        if bname and bname in raw and isinstance(raw[bname], dict):
            return list(raw[bname].values())
        if bname and bname in raw and isinstance(raw[bname], list):
            return raw[bname]
        # Flat dict of order_name -> permutation list
        first_val = next(iter(raw.values()))
        if isinstance(first_val, list):
            return list(raw.values())
        if isinstance(first_val, dict):
            return list(first_val.values())

    raise ValueError(f"Could not resolve task orderings from config: {raw!r}")


def get_task_order(
    task_list: list[str],
    orderings: list[list[int]] | dict[str, Any],
    order_idx: int,
) -> list[str]:
    """
    Apply a permutation to the task list.

    Parameters
    ----------
    task_list : list[str]
        Base task names in canonical order.
    orderings : list[list[int]] or dict
        List of permutation index lists (or dict mapping names to lists).
    order_idx : int
        Which ordering to use (0, 1, 2, ...).
    """
    if isinstance(orderings, dict):
        orderings = list(orderings.values())

    if order_idx < 0 or order_idx >= len(orderings):
        raise ValueError(
            f"order_idx={order_idx} out of range for {len(orderings)} orderings"
        )
    perm = orderings[order_idx]
    if len(perm) != len(task_list):
        raise ValueError(
            f"Ordering length {len(perm)} != task list length {len(task_list)}"
        )
    if sorted(perm) != list(range(len(task_list))):
        raise ValueError(f"Invalid permutation {perm} for {len(task_list)} tasks")
    return [task_list[i] for i in perm]
