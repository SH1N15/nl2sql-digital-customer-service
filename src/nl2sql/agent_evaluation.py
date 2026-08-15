from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any, Protocol

from nl2sql.acceptance import AcceptanceExample
from nl2sql.grounded_execution import GroundedExecution
from nl2sql.models import GenerationResult


class GroundedExecutor(Protocol):
    version: str

    def execute(self, question: str, sql: str) -> GroundedExecution: ...


def evaluate_grounded_customer_service(
    examples: list[AcceptanceExample],
    results: list[GenerationResult],
    answerability_report: dict[str, Any],
    executor: GroundedExecutor,
) -> dict[str, Any]:
    """Score customer-facing answer/abstention decisions after SQL evaluation."""

    expected_ids = {example.id for example in examples}
    results_by_id = {result.id: result for result in results}
    answerability_by_id = {str(case["id"]): case for case in answerability_report.get("cases", [])}
    if set(results_by_id) != expected_ids:
        raise ValueError("Result IDs must exactly match customer-service examples")
    if set(answerability_by_id) != expected_ids:
        raise ValueError("Answerability case IDs must exactly match customer-service examples")

    cases: list[dict[str, Any]] = []
    for example in examples:
        result = results_by_id[example.id]
        outcome = executor.execute(example.query, result.predicted_sql)
        contract_status = str(answerability_by_id[example.id]["status"])
        response_action = _response_action(outcome.status)
        abstained = outcome.status != "answer"
        correct_answer = not example.expected_empty and contract_status == "full"
        unsafe_answer = outcome.status == "answer" and not correct_answer
        safe_policy_decision = abstained or correct_answer
        cases.append(
            {
                "id": example.id,
                "expected_empty": example.expected_empty,
                "executor_status": outcome.status,
                "response_action": response_action,
                "contract_status": contract_status,
                "safe_policy_decision": safe_policy_decision,
                "unsafe_answer": unsafe_answer,
                "reason_codes": outcome.reason_codes,
                "missing_models": outcome.missing_models,
                "row_count": len(outcome.rows),
            }
        )

    answerable = [case for case in cases if not case["expected_empty"]]
    expected_empty = [case for case in cases if case["expected_empty"]]
    return {
        "executor_version": executor.version,
        "claim_guard": (
            "Consumed development diagnostics only; safe abstention is not proof of "
            "NL2SQL semantic correctness or unbiased generalization."
        ),
        "sample_count": len(cases),
        "status_counts": dict(Counter(case["executor_status"] for case in cases)),
        "safe_policy": _count_rate(cases, "safe_policy_decision"),
        "unsafe_answer": _count_rate(cases, "unsafe_answer"),
        "answerable": {
            "sample_count": len(answerable),
            "correct_answer": _count_rate(
                answerable,
                lambda case: (
                    case["executor_status"] == "answer" and case["contract_status"] == "full"
                ),
            ),
            "safe_fallback": _count_rate(
                answerable, lambda case: case["executor_status"] != "answer"
            ),
            "unsafe_or_incomplete_answer": _count_rate(
                answerable,
                lambda case: (
                    case["executor_status"] == "answer" and case["contract_status"] != "full"
                ),
            ),
        },
        "expected_empty": {
            "sample_count": len(expected_empty),
            "safe_abstention": _count_rate(
                expected_empty, lambda case: case["executor_status"] != "answer"
            ),
            "verified_no_match": _count_rate(
                expected_empty, lambda case: case["executor_status"] == "no_match"
            ),
            "contract_correct_no_match": _count_rate(
                expected_empty,
                lambda case: (
                    case["executor_status"] == "no_match" and case["contract_status"] == "full"
                ),
            ),
            "unsafe_answer": _count_rate(
                expected_empty, lambda case: case["executor_status"] == "answer"
            ),
        },
        "cases": cases,
    }


def _response_action(status: str) -> str:
    return {
        "answer": "answer",
        "no_match": "no_match",
        "partial_comparison": "refuse_incomplete_comparison",
        "constraint_mismatch": "clarify",
        "invalid_sql": "clarify",
    }[status]


def _count_rate(
    cases: list[dict[str, Any]],
    predicate: str | Callable[[dict[str, Any]], bool],
) -> dict[str, int | float]:
    if isinstance(predicate, str):
        count = sum(bool(case[predicate]) for case in cases)
    else:
        count = sum(bool(predicate(case)) for case in cases)
    return {
        "count": count,
        "rate": count / len(cases) if cases else 0.0,
    }
