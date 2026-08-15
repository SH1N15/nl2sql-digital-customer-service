from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from nl2sql.models import ValidationExample


def build_stratified_split(
    examples: list[ValidationExample],
    *,
    holdout_size: int = 40,
    development_fold_count: int = 4,
    seed: int = 20260804,
) -> dict[str, Any]:
    if not 0 < holdout_size < len(examples):
        raise ValueError("holdout_size must be between zero and the dataset size")

    groups: dict[int, list[str]] = defaultdict(list)
    for example in examples:
        groups[example.type].append(example.id)

    exact_allocations = {
        type_id: len(ids) * holdout_size / len(examples) for type_id, ids in groups.items()
    }
    allocations = {type_id: math.floor(value) for type_id, value in exact_allocations.items()}
    remaining = holdout_size - sum(allocations.values())
    ranked_remainders = sorted(
        groups,
        key=lambda type_id: (exact_allocations[type_id] - allocations[type_id], type_id),
        reverse=True,
    )
    for type_id in ranked_remainders[:remaining]:
        allocations[type_id] += 1

    rng = random.Random(seed)
    holdout_ids: list[str] = []
    type_counts: dict[str, dict[str, int]] = {}
    for type_id in sorted(groups):
        ids = sorted(groups[type_id], key=int)
        rng.shuffle(ids)
        count = allocations[type_id]
        holdout_ids.extend(ids[:count])
        type_counts[str(type_id)] = {
            "total": len(ids),
            "development": len(ids) - count,
            "holdout": count,
        }

    holdout_set = set(holdout_ids)
    development_ids = [example.id for example in examples if example.id not in holdout_set]
    ordered_holdout_ids = [example.id for example in examples if example.id in holdout_set]
    if set(development_ids) & set(ordered_holdout_ids):
        raise AssertionError("Development and holdout splits overlap")
    if len(development_ids) + len(ordered_holdout_ids) != len(examples):
        raise AssertionError("Split does not cover all examples")

    development_folds = build_stratified_folds(
        examples,
        included_ids=set(development_ids),
        fold_count=development_fold_count,
        seed=seed + 1,
    )

    return {
        "seed": seed,
        "strategy": "type_stratified_largest_remainder",
        "development_ids": development_ids,
        "development_folds": development_folds,
        "holdout_ids": ordered_holdout_ids,
        "type_counts": type_counts,
    }


def build_stratified_folds(
    examples: list[ValidationExample],
    *,
    included_ids: set[str],
    fold_count: int,
    seed: int,
) -> list[list[str]]:
    """Build deterministic, balanced folds without including the final holdout."""

    if fold_count < 2:
        raise ValueError("fold_count must be at least two")
    selected = [example for example in examples if example.id in included_ids]
    if len(selected) != len(included_ids):
        raise ValueError("included_ids contains unknown validation example IDs")
    if fold_count > len(selected):
        raise ValueError("fold_count cannot exceed the number of included examples")

    groups: dict[int, list[str]] = defaultdict(list)
    for example in selected:
        groups[example.type].append(example.id)

    rng = random.Random(seed)
    assigned: list[set[str]] = [set() for _ in range(fold_count)]
    cursor = 0
    for type_id in sorted(groups):
        ids = sorted(groups[type_id], key=int)
        rng.shuffle(ids)
        for identifier in ids:
            assigned[cursor % fold_count].add(identifier)
            cursor += 1

    folds = [
        [example.id for example in examples if example.id in fold_ids] for fold_ids in assigned
    ]
    flattened = [identifier for fold in folds for identifier in fold]
    if len(flattened) != len(set(flattened)):
        raise AssertionError("Development folds overlap")
    if set(flattened) != included_ids:
        raise AssertionError("Development folds do not cover included_ids")
    sizes = [len(fold) for fold in folds]
    if max(sizes) - min(sizes) > 1:
        raise AssertionError("Development folds are not balanced")
    return folds


def write_split_manifest(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
