from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def read_message_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"JSONL record {line_number} must be an object")
        records.append(record)
    if not records:
        raise ValueError(f"No JSONL records found in {path}")
    return records


def _input_ids_length(tokenized: object) -> int:
    if isinstance(tokenized, dict):
        tokenized = tokenized.get("input_ids")
    elif hasattr(tokenized, "input_ids"):
        tokenized = tokenized.input_ids
    if tokenized is None:
        raise ValueError("Tokenizer output does not contain input_ids")
    shape = getattr(tokenized, "shape", None)
    if shape is not None:
        if len(shape) == 0:
            return 1
        return int(shape[-1])
    if isinstance(tokenized, Sequence) and not isinstance(tokenized, (str, bytes)):
        if tokenized and isinstance(tokenized[0], Sequence):
            return len(tokenized[0])
        return len(tokenized)
    raise TypeError(f"Unsupported tokenizer output type: {type(tokenized)!r}")


def measure_message_lengths(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> list[int]:
    lengths: list[int] = []
    for index, record in enumerate(records):
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Record {index} has no messages list")
        tokenized = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            **(chat_template_kwargs or {}),
        )
        lengths.append(_input_ids_length(tokenized))
    return lengths


def summarize_lengths(lengths: list[int]) -> dict[str, int | float]:
    if not lengths:
        raise ValueError("Cannot summarize an empty length list")
    ordered = sorted(lengths)
    percentiles = (
        statistics.quantiles(ordered, n=100, method="inclusive") if len(ordered) > 1 else None
    )
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": statistics.median(ordered),
        "p95": percentiles[94] if percentiles is not None else ordered[0],
        "max": ordered[-1],
        "mean": statistics.mean(ordered),
    }
