from __future__ import annotations

import re
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Protocol

import sqlglot
from openai import OpenAIError
from sqlglot import exp

from nl2sql.generation.backend import ModelBackend
from nl2sql.generation.prompts import PromptBuilder
from nl2sql.models import GenerationResult, SqlValidation
from nl2sql.storage import JsonlCheckpoint, ResponseCache, stable_hash
from nl2sql.verification.sql import SqlVerifier

TABLE_GUARD_VERSION = "prompt-ddl-tables-v1"
_CREATE_TABLE_PATTERN = re.compile(
    r"\bCREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r'(?:(?:"([^"]+)")|(?:`([^`]+)`)|(?:\[([^\]]+)\])|([A-Za-z_][\w]*))',
    flags=re.IGNORECASE,
)


class QuestionLike(Protocol):
    id: str
    query: str


class SqlPostprocessor(Protocol):
    version: str

    def process(self, question: str, sql: str) -> str: ...


class SqlRepairer(Protocol):
    version: str

    def repair(
        self,
        sql: str,
        validation: SqlValidation,
        allowed_tables: set[str],
    ) -> str | None: ...


class ModelOutputDecoder(Protocol):
    version: str

    def decode(self, text: str) -> str: ...


class GenerationPipeline:
    def __init__(
        self,
        *,
        backend: ModelBackend,
        prompt_builder: PromptBuilder,
        verifier: SqlVerifier,
        cache: ResponseCache,
        postprocessor: SqlPostprocessor | None = None,
        schema_repairer: SqlRepairer | None = None,
        response_decoder: ModelOutputDecoder | None = None,
        repair_invalid_once: bool = False,
        retry_decode_once: bool = False,
    ) -> None:
        self._backend = backend
        self._prompt_builder = prompt_builder
        self._verifier = verifier
        self._cache = cache
        self._postprocessor = postprocessor
        self._schema_repairer = schema_repairer
        self._response_decoder = response_decoder
        self._repair_invalid_once = repair_invalid_once
        self._retry_decode_once = retry_decode_once

    def generate_one(self, question: QuestionLike) -> GenerationResult:
        instructions, prompt = self._prompt_builder.build(question.query)
        allowed_tables = _prompt_ddl_tables(prompt)
        prompt_sha256 = stable_hash({"instructions": instructions, "prompt": prompt})
        cache_key = self._cache_key(instructions=instructions, prompt=prompt)
        started = time.perf_counter()
        response_text: str | None = None
        try:
            cached = self._cache.get(cache_key)
            if cached is None:
                response = self._backend.generate(instructions=instructions, prompt=prompt)
                response_text = response.text
                latency_seconds = response.latency_seconds
                try:
                    sql = self._decode_response(response_text)
                except ValueError as first_error:
                    if not self._retry_decode_once:
                        raise
                    retry_prompt = (
                        f"{prompt}\n\n"
                        "Your previous response was not a valid QueryPlan JSON object. "
                        "Return exactly one complete compact QueryPlan JSON object and no prose.\n"
                        f"Validation error: {first_error}"
                    )
                    retried = self._backend.generate(
                        instructions=instructions,
                        prompt=retry_prompt,
                    )
                    response_text = retried.text
                    latency_seconds += retried.latency_seconds
                    sql = self._decode_response(response_text)
                self._cache.put(
                    cache_key,
                    {
                        "text": response_text,
                        "latency_seconds": latency_seconds,
                        "response_id": response.response_id,
                        "provider": self._backend.identity,
                        "model": self._backend.model_name,
                        "reasoning_effort": self._backend.reasoning_effort,
                        "prompt_version": self._prompt_builder.version,
                    },
                )
            else:
                response_text = str(cached["text"])
                latency_seconds = float(cached["latency_seconds"])
                sql = self._decode_response(response_text)
        except (OpenAIError, ValueError) as exc:
            message = f"Model generation failed ({type(exc).__name__}): {exc}"
            return GenerationResult(
                id=question.id,
                query=question.query,
                predicted_sql="",
                latency_seconds=time.perf_counter() - started,
                provider=self._backend.identity,
                model=self._backend.model_name,
                reasoning_effort=self._backend.reasoning_effort,
                prompt_version=self._prompt_builder.version,
                cache_key=cache_key,
                validation=self._verifier.validate("", execute=False),
                generation_error=message[:1000],
                raw_text=response_text,
                prompt_sha256=prompt_sha256,
                allowed_tables=sorted(allowed_tables),
            )

        postprocess_reasons: list[str] = []
        validation = self._validate_for_prompt(sql, allowed_tables)
        if self._postprocessor is not None:
            candidate, candidate_reasons = self._postprocess(question.query, sql)
            if candidate != sql:
                candidate_validation = self._validate_for_prompt(candidate, allowed_tables)
                if candidate_validation.valid:
                    sql = candidate
                    validation = candidate_validation
                    postprocess_reasons = candidate_reasons

        repair_attempted = False
        repair_succeeded = False
        repair_raw_text: str | None = None
        repair_method: str | None = None
        if not validation.valid and self._schema_repairer is not None:
            repair_attempted = True
            repair_method = self._schema_repairer.version
            repaired_sql = self._schema_repairer.repair(
                sql,
                validation,
                allowed_tables,
            )
            if repaired_sql is not None:
                repaired_validation = self._validate_for_prompt(
                    repaired_sql,
                    allowed_tables,
                )
                if repaired_validation.valid:
                    if self._postprocessor is not None:
                        candidate, candidate_reasons = self._postprocess(
                            question.query, repaired_sql
                        )
                        if candidate != repaired_sql:
                            candidate_validation = self._validate_for_prompt(
                                candidate,
                                allowed_tables,
                            )
                            if candidate_validation.valid:
                                repaired_sql = candidate
                                repaired_validation = candidate_validation
                                postprocess_reasons = candidate_reasons
                    sql = repaired_sql
                    validation = repaired_validation
                    repair_succeeded = True
                    repair_raw_text = repaired_sql
        if not validation.valid and self._repair_invalid_once:
            repair_attempted = True
            repair_method = "model-retry-v1"
            allowed_table_text = ", ".join(sorted(allowed_tables)) or "(not available)"
            repair_prompt = (
                f"{prompt}\n\n"
                "The previous SQL was invalid. Return one corrected SQLite SELECT only.\n"
                f"Allowed routed tables: {allowed_table_text}. Do not use any other table.\n"
                f"Previous SQL:\n{sql}\n"
                f"Verifier errors:\n{' | '.join(validation.errors)}"
            )
            try:
                repaired = self._backend.generate(
                    instructions=instructions,
                    prompt=repair_prompt,
                )
                repair_raw_text = repaired.text
                repaired_sql = self._decode_response(repaired.text)
                repaired_validation = self._validate_for_prompt(
                    repaired_sql,
                    allowed_tables,
                )
                latency_seconds += repaired.latency_seconds
                if repaired_validation.valid:
                    if self._postprocessor is not None:
                        candidate, candidate_reasons = self._postprocess(
                            question.query, repaired_sql
                        )
                        if candidate != repaired_sql:
                            candidate_validation = self._validate_for_prompt(
                                candidate,
                                allowed_tables,
                            )
                            if candidate_validation.valid:
                                repaired_sql = candidate
                                repaired_validation = candidate_validation
                                postprocess_reasons = candidate_reasons
                    sql = repaired_sql
                    validation = repaired_validation
                    repair_succeeded = True
            except (OpenAIError, ValueError):
                pass
        generation_error = None
        if not validation.valid:
            generation_error = f"SQL validation failed: {' | '.join(validation.errors)}"[:1000]
        return GenerationResult(
            id=question.id,
            query=question.query,
            predicted_sql=sql,
            latency_seconds=latency_seconds,
            provider=self._backend.identity,
            model=self._backend.model_name,
            reasoning_effort=self._backend.reasoning_effort,
            prompt_version=self._prompt_builder.version,
            cache_key=cache_key,
            validation=validation,
            generation_error=generation_error,
            raw_text=response_text,
            prompt_sha256=prompt_sha256,
            allowed_tables=sorted(allowed_tables),
            repair_attempted=repair_attempted,
            repair_succeeded=repair_succeeded,
            repair_raw_text=repair_raw_text,
            repair_method=repair_method,
            postprocess_reasons=postprocess_reasons,
        )

    def _postprocess(self, question: str, sql: str) -> tuple[str, list[str]]:
        assert self._postprocessor is not None
        process_with_reasons = getattr(self._postprocessor, "process_with_reasons", None)
        if callable(process_with_reasons):
            return process_with_reasons(question, sql)
        candidate = self._postprocessor.process(question, sql)
        reasons = [self._postprocessor.version] if candidate != sql else []
        return candidate, reasons

    def _validate_for_prompt(
        self,
        sql: str,
        allowed_tables: set[str],
    ) -> SqlValidation:
        validation = self._verifier.validate(sql)
        if not allowed_tables or not validation.parse_ok:
            return validation
        referenced_tables = _sql_table_names(sql)
        unexpected_tables = sorted(referenced_tables - allowed_tables)
        if not unexpected_tables:
            return validation
        errors = [
            *validation.errors,
            "Prompt table route violation: "
            f"referenced {unexpected_tables}; allowed={sorted(allowed_tables)}",
        ]
        return validation.model_copy(update={"valid": False, "errors": errors})

    def _cache_key(self, *, instructions: str, prompt: str) -> str:
        return stable_hash(
            {
                "provider": self._backend.identity,
                "model": self._backend.model_name,
                "reasoning_effort": self._backend.reasoning_effort,
                "prompt_version": self._prompt_builder.version,
                "postprocessor_version": (
                    self._postprocessor.version if self._postprocessor is not None else "none"
                ),
                "schema_repairer_version": (
                    self._schema_repairer.version if self._schema_repairer is not None else "none"
                ),
                "response_decoder_version": (
                    self._response_decoder.version
                    if self._response_decoder is not None
                    else "raw-sql-v1"
                ),
                "table_guard_version": TABLE_GUARD_VERSION,
                "instructions": instructions,
                "prompt": prompt,
            }
        )

    def _decode_response(self, response_text: str) -> str:
        if self._response_decoder is not None:
            return self._response_decoder.decode(response_text)
        return extract_sql(response_text)

    def run(
        self,
        questions: Iterable[QuestionLike],
        *,
        checkpoint: JsonlCheckpoint,
        retry_errors: bool = True,
    ) -> list[GenerationResult]:
        with checkpoint.run_lock():
            completed = checkpoint.load()
            results: list[GenerationResult] = []
            for question in questions:
                existing = completed.get(question.id)
                if existing is not None:
                    if existing.query != question.query:
                        raise ValueError(f"Checkpoint query mismatch for id {question.id}")
                    instructions, prompt = self._prompt_builder.build(question.query)
                    expected_key = self._cache_key(instructions=instructions, prompt=prompt)
                    if existing.cache_key == expected_key and (
                        existing.generation_error is None or not retry_errors
                    ):
                        results.append(existing)
                        continue
                result = self.generate_one(question)
                checkpoint.append(result)
                completed[result.id] = result
                results.append(result)
            return results

    def run_concurrent(
        self,
        questions: Iterable[QuestionLike],
        *,
        checkpoint: JsonlCheckpoint,
        max_workers: int,
        retry_errors: bool = True,
    ) -> list[GenerationResult]:
        """Generate independent rows concurrently so local vLLM can batch them."""

        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        ordered_questions = list(questions)
        with checkpoint.run_lock():
            completed = checkpoint.load()
            selected: dict[str, GenerationResult] = {}
            pending: list[QuestionLike] = []
            for question in ordered_questions:
                existing = completed.get(question.id)
                if existing is not None:
                    if existing.query != question.query:
                        raise ValueError(f"Checkpoint query mismatch for id {question.id}")
                    instructions, prompt = self._prompt_builder.build(question.query)
                    expected_key = self._cache_key(instructions=instructions, prompt=prompt)
                    if existing.cache_key == expected_key and (
                        existing.generation_error is None or not retry_errors
                    ):
                        selected[question.id] = existing
                        continue
                pending.append(question)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(self.generate_one, question): question for question in pending
                }
                for future in as_completed(futures):
                    result = future.result()
                    checkpoint.append(result)
                    selected[result.id] = result

            return [selected[question.id] for question in ordered_questions]


def _prompt_ddl_tables(prompt: str) -> set[str]:
    return {
        next(group for group in match.groups() if group is not None)
        for match in _CREATE_TABLE_PATTERN.finditer(prompt)
    }


def _sql_table_names(sql: str) -> set[str]:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return set()
    cte_names = {cte.alias_or_name for cte in expression.find_all(exp.CTE)}
    return {table.name for table in expression.find_all(exp.Table) if table.name not in cte_names}


def extract_sql(text: str) -> str:
    original = text.strip()
    if not original:
        raise ValueError("Model returned empty SQL")
    candidates: list[str] = []
    # Qwen3.5 can emit a complete answer before </think> and then repeat it
    # after the marker.  The repeated answer is occasionally truncated by
    # max_new_tokens, so retain both sides and choose the most complete
    # parseable candidate instead of discarding the first one.
    for stripped in _thinking_text_variants(original):
        fenced_blocks = re.findall(
            r"```(?:sql)?\s*(.*?)```", stripped, flags=re.IGNORECASE | re.DOTALL
        )
        for block in fenced_blocks:
            candidate = _parse_sql_candidate(block)
            if candidate is not None:
                candidates.append(candidate)

        # Models sometimes stop before closing a code fence. Search every SQL
        # introduction from right to left so explanatory prose such as
        # "select the requested columns" cannot hide the actual SQL below it.
        starts = list(re.finditer(r"\b(?:select|with)\b", stripped, flags=re.IGNORECASE))
        for start in reversed(starts):
            candidate = _parse_sql_candidate(stripped[start.start() :])
            if candidate is not None:
                candidates.append(candidate)

    if candidates:
        # A truncated SQL suffix is often still syntactically parseable (for
        # example, ``WHERE p``).  The longest parseable candidate is the safer
        # choice when the model duplicated its answer around </think>.
        return max(candidates, key=len)

    raise ValueError("Model did not return a parseable SQL query")


def _remove_thinking_blocks(text: str) -> str:
    without_blocks = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    # When generation starts after an opening tag and reaches the token limit,
    # retain the useful part after the last closing tag if one is present.
    if "</think>" in without_blocks.lower():
        without_blocks = re.split(r"</think>", without_blocks, flags=re.IGNORECASE)[-1]
    return without_blocks.strip()


def _thinking_text_variants(text: str) -> list[str]:
    """Return cleaned thinking output plus text on both sides of close tags."""

    variants = [_remove_thinking_blocks(text)]
    close_matches = list(re.finditer(r"</think>", text, flags=re.IGNORECASE))
    for match in close_matches:
        before = text[: match.start()].strip()
        after = text[match.end() :].strip()
        if before:
            variants.append(before)
        if after:
            variants.append(after)
    # Preserve order while avoiding repeated parsing of identical strings.
    return list(dict.fromkeys(variant for variant in variants if variant))


def _parse_sql_candidate(text: str) -> str | None:
    stripped = re.sub(r"^sql\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    statement = _first_semicolon_statement(stripped)
    if statement is not None:
        stripped = statement.strip()
    else:
        lines = stripped.splitlines()
        best: str | None = None
        for end in range(1, len(lines) + 1):
            candidate = "\n".join(lines[:end]).strip()
            try:
                expression = sqlglot.parse_one(candidate, read="sqlite")
            except sqlglot.errors.SqlglotError:
                continue
            if isinstance(expression, exp.Query):
                best = candidate
        stripped = best or stripped
    try:
        expression = sqlglot.parse_one(stripped.rstrip(";").strip(), read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(expression, exp.Query):
        return None
    return stripped.rstrip(";").strip()


def _first_semicolon_statement(text: str) -> str | None:
    quote: str | None = None
    index = 0
    while index < len(text):
        character = text[index]
        if quote is not None:
            if character == quote:
                if index + 1 < len(text) and text[index + 1] == quote:
                    index += 2
                    continue
                quote = None
        elif character in {"'", '"'}:
            quote = character
        elif character == ";":
            return text[:index]
        index += 1
    return None
