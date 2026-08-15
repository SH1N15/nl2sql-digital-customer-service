from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from nl2sql.models import CompetitionQuestion, ValidationExample

ModelT = TypeVar("ModelT", bound=BaseModel)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            records.append(payload)
    return records


def _discover_one(data_dir: Path, marker: str) -> Path:
    matches = sorted(path for path in data_dir.glob("*.jsonl") if marker in path.name)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one JSONL containing {marker!r} in {data_dir}, found {matches}"
        )
    return matches[0]


def load_validation_examples(data_dir: Path) -> list[ValidationExample]:
    path = _discover_one(data_dir, "验证集")
    examples = [
        ValidationExample(id=str(index), **payload)
        for index, payload in enumerate(_load_jsonl(path))
    ]
    if len(examples) != 200:
        raise ValueError(f"Expected 200 validation examples, found {len(examples)}")
    return examples


def load_test_questions(data_dir: Path) -> list[CompetitionQuestion]:
    path = _discover_one(data_dir, "测试集")
    questions = [
        CompetitionQuestion(id=str(index), **payload)
        for index, payload in enumerate(_load_jsonl(path))
    ]
    if len(questions) != 613:
        raise ValueError(f"Expected 613 test questions, found {len(questions)}")
    if len({item.query for item in questions}) != len(questions):
        raise ValueError("Test queries must be unique")
    return questions
