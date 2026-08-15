from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

from nl2sql.models import GenerationResult


def stable_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._directory / f"{key}.json"
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid cache payload: {path}")
        return payload

    def put(self, key: str, payload: dict[str, Any]) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"{key}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


class JsonlCheckpoint:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict[str, GenerationResult]:
        if not self.path.exists():
            return {}
        results: dict[str, GenerationResult] = {}
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    result = GenerationResult.model_validate_json(line)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid checkpoint record at {self.path}:{line_number}"
                    ) from exc
                results[result.id] = result
        return results

    def compact(self, destination: Path) -> dict[str, GenerationResult]:
        candidates: dict[str, list[GenerationResult]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        result = GenerationResult.model_validate_json(line)
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid checkpoint record at {self.path}:{line_number}"
                        ) from exc
                    candidates.setdefault(result.id, []).append(result)

        selected = {
            identifier: max(records, key=_checkpoint_record_priority)
            for identifier, records in candidates.items()
        }
        ordered = sorted(
            selected.values(),
            key=lambda result: (
                not result.id.isdigit(),
                int(result.id) if result.id.isdigit() else result.id,
            ),
        )
        self.write_results(destination, ordered)
        return selected

    @staticmethod
    def write_results(destination: Path, results: list[GenerationResult]) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for result in results:
                handle.write(result.model_dump_json())
                handle.write("\n")
        temporary.replace(destination)

    @contextmanager
    def run_lock(self) -> Iterator[None]:
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as handle:
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                _lock_file(handle)
            except OSError as exc:
                raise RuntimeError(
                    f"Checkpoint is already in use by another process: {self.path}"
                ) from exc
            try:
                yield
            finally:
                _unlock_file(handle)

    def append(self, result: GenerationResult) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(result.model_dump_json())
            handle.write("\n")
            handle.flush()


def _checkpoint_record_priority(result: GenerationResult) -> tuple[bool, bool, bool]:
    return (
        result.validation.valid,
        result.generation_error is None,
        bool(result.predicted_sql.strip()),
    )


def _lock_file(handle: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
