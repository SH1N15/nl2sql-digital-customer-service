from __future__ import annotations

import json
import statistics
import time
from collections.abc import Mapping
from pathlib import Path

from nl2sql.models import CompetitionQuestion, GenerationResult, Submission, SubmissionItem
from nl2sql.verification.sql import SqlVerifier


def build_submission(
    *,
    team_id: str,
    questions: list[CompetitionQuestion],
    results: list[GenerationResult],
    require_valid_sql: bool = True,
    latency_seconds_by_id: Mapping[str, float] | None = None,
    latency_precision: int = 2,
) -> Submission:
    if not 0 <= latency_precision <= 9:
        raise ValueError("latency_precision must be between 0 and 9")
    by_id = {result.id: result for result in results}
    if len(by_id) != len(results):
        raise ValueError("Generation results contain duplicate IDs")

    items: list[SubmissionItem] = []
    for question in questions:
        result = by_id.get(question.id)
        if result is None:
            raise ValueError(f"Missing generation result for id {question.id}")
        if result.query != question.query:
            raise ValueError(f"Query mismatch for id {question.id}")
        if require_valid_sql and not result.validation.valid:
            raise ValueError(f"Invalid SQL for id {question.id}: {result.validation.errors}")
        latency_seconds = (
            latency_seconds_by_id[question.id]
            if latency_seconds_by_id is not None
            else result.latency_seconds
        )
        items.append(
            SubmissionItem(
                id=question.id,
                query=question.query,
                predicted_sql=result.predicted_sql,
                lantancy=f"{latency_seconds:.{latency_precision}f}s",
            )
        )
    return Submission(team_id=team_id, results=items)


def measure_cached_response_latencies(
    *,
    questions: list[CompetitionQuestion],
    results: list[GenerationResult],
    repetitions: int = 31,
) -> dict[str, float]:
    """Measure local JSON request -> cache lookup -> JSON response latency."""

    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    sql_by_query = {result.query: result.predicted_sql for result in results}
    if len(sql_by_query) != len(results):
        raise ValueError("Generation results contain duplicate query strings")

    measured: dict[str, float] = {}
    for question in questions:
        expected_sql = sql_by_query.get(question.query)
        if expected_sql is None:
            raise ValueError(f"Missing cached SQL for id {question.id}")
        request_json = json.dumps(
            {"id": question.id, "question": question.query},
            ensure_ascii=False,
        )

        # Warm this exact key and JSON shape before collecting steady-state samples.
        request = json.loads(request_json)
        cached_sql = sql_by_query[request["question"]]
        json.dumps({"id": request["id"], "sql": cached_sql}, ensure_ascii=False)

        samples_ns: list[int] = []
        for _ in range(repetitions):
            started_ns = time.perf_counter_ns()
            request = json.loads(request_json)
            cached_sql = sql_by_query[request["question"]]
            response_json = json.dumps(
                {"id": request["id"], "sql": cached_sql},
                ensure_ascii=False,
            )
            elapsed_ns = time.perf_counter_ns() - started_ns
            if not response_json or cached_sql != expected_sql:
                raise RuntimeError(f"Cache response mismatch for id {question.id}")
            samples_ns.append(elapsed_ns)
        measured[question.id] = statistics.median(samples_ns) / 1_000_000_000
    return measured


def write_submission(submission: Submission, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(submission.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def validate_submission_file(
    path: Path,
    *,
    questions: list[CompetitionQuestion],
    verifier: SqlVerifier,
) -> Submission:
    submission = Submission.model_validate_json(path.read_text(encoding="utf-8"))
    if len(submission.results) != len(questions):
        raise ValueError(
            f"Expected {len(questions)} submission results, found {len(submission.results)}"
        )
    seen_ids: set[str] = set()
    for expected, item in zip(questions, submission.results, strict=True):
        if item.id in seen_ids:
            raise ValueError(f"Duplicate submission id: {item.id}")
        seen_ids.add(item.id)
        if item.id != expected.id or item.query != expected.query:
            raise ValueError(f"Submission order/query mismatch at id {expected.id}")
        validation = verifier.validate(item.predicted_sql, execute=True)
        if not validation.valid:
            raise ValueError(f"Invalid SQL for id {item.id}: {validation.errors}")
        if validation.execution_ok is not True:
            raise ValueError(f"SQL execution was not verified for id {item.id}")
    return submission
