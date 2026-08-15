from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from nl2sql.models import GenerationResult, ValidationExample
from nl2sql.pipeline import extract_sql
from nl2sql.r2_training import (
    QLoRAConfig,
    _load_model_and_tokenizer,
    _model_input_device,
)
from nl2sql.storage import JsonlCheckpoint, stable_hash
from nl2sql.verification.sql import SqlVerifier

R2_INFERENCE_PROMPT_VERSION = "r2-sft-validation-v2-template-no-thinking"


class _ForceSelectStart:
    """Allow only SELECT as the first generated token.

    This is an opt-in diagnostic/competition constraint.  It does not alter
    later decoding and is useful when a model emits a long explanation before
    the SQL despite an output-only system prompt.
    """

    def __init__(self, prompt_length: int, select_token_id: int) -> None:
        self.prompt_length = prompt_length
        self.select_token_id = select_token_id

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if int(input_ids.shape[-1]) != self.prompt_length:
            return scores
        constrained = scores.new_full(scores.shape, float("-inf"))
        constrained[:, self.select_token_id] = scores[:, self.select_token_id]
        return constrained


def _select_token_id(tokenizer: Any) -> int | None:
    encoded = tokenizer("SELECT", add_special_tokens=False)
    token_ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else encoded.input_ids
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    if not token_ids or len(token_ids) != 1:
        return None
    return int(token_ids[0])


def _read_sft_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"SFT record must be an object at {path}:{line_number}")
            identifier = str(record.get("id", "")).strip()
            messages = record.get("messages")
            if not identifier or not isinstance(messages, list) or len(messages) != 3:
                raise ValueError(f"Invalid SFT record at {path}:{line_number}")
            if [message.get("role") for message in messages if isinstance(message, dict)] != [
                "system",
                "user",
                "assistant",
            ]:
                raise ValueError(f"Invalid SFT role order at {path}:{line_number}")
            records.append(record)
    if not records:
        raise ValueError(f"Validation JSONL is empty: {path}")
    return records


def load_sft_record_ids(path: Path) -> list[str]:
    """Return validation record IDs while applying the same input checks."""

    return [str(record["id"]) for record in _read_sft_records(path)]


def _generated_text(tokenizer: Any, generated_ids: Any, input_length: int) -> str:
    """Decode only newly generated tokens, excluding the prompt."""

    sequences = getattr(generated_ids, "sequences", generated_ids)
    is_batched = getattr(sequences, "ndim", 1) > 1
    if isinstance(sequences, (list, tuple)):
        is_batched = bool(sequences and isinstance(sequences[0], (list, tuple)))
    sequence = sequences[0] if is_batched else sequences
    new_tokens = sequence[input_length:]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()


def _model_name(config: QLoRAConfig, adapter_path: Path | None) -> str:
    return f"{config.model_id}+{adapter_path.name}" if adapter_path is not None else config.model_id


def _load_adapter(model: Any, adapter_path: Path | None) -> Any:
    if adapter_path is None:
        return model
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise RuntimeError("peft is required for R2 adapter inference") from exc
    return PeftModel.from_pretrained(model, adapter_path, is_trainable=False)


def _adapter_metadata(model: Any, adapter_path: Path | None) -> tuple[dict[str, Any], list[str]]:
    if adapter_path is None:
        return {}, []
    peft_configs = getattr(model, "peft_config", {})
    active_adapters = getattr(model, "active_adapters", [])
    if callable(active_adapters):
        active_adapters = active_adapters()
    return peft_configs, [str(name) for name in (active_adapters or [])]


def _prepare_inference_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reuse the SFT prompt exactly; the chat template disables thinking."""

    if len(messages) < 2:
        raise ValueError("inference requires system and user messages")
    return [dict(message) for message in messages[:2]]


def predict_r2_adapter(
    *,
    config: QLoRAConfig,
    adapter_path: Path | None,
    validation_path: Path,
    examples: list[ValidationExample],
    verifier: SqlVerifier,
    output_path: Path,
    max_new_tokens: int = 128,
    force_select_start: bool = False,
    model_path: Path | None = None,
    postprocess_sql: Callable[[str, str, SqlVerifier], str] | None = None,
    execute_validation: bool = False,
    retry_truncated: bool = False,
    retry_max_new_tokens: int | None = None,
    response_decoder: Callable[[str], str] | None = None,
    response_decoder_version: str = "sql-text-v1",
) -> dict[str, Any]:
    """Generate a checkpoint from the base model or one saved QLoRA adapter.

    The SFT validation messages are reused verbatim (system + user), which makes
    the 14B and 9B comparison deterministic with respect to schema, retrieval,
    and prompt construction.  Timing starts immediately before chat-template
    construction and stops after SQL extraction, matching the competition's
    query-to-generated-SQL definition.  SQL validation is deliberately outside
    that timer.
    """

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if adapter_path is not None and not adapter_path.is_dir():
        raise ValueError(f"Adapter directory does not exist: {adapter_path}")
    records = _read_sft_records(validation_path)
    examples_by_id = {example.id: example for example in examples}
    if len(examples_by_id) != len(examples):
        raise ValueError("Validation examples contain duplicate IDs")
    record_ids = [str(record["id"]) for record in records]
    missing_examples = sorted(set(record_ids) - set(examples_by_id))
    if missing_examples:
        raise ValueError(
            "Validation JSONL IDs are missing from official examples: "
            + ", ".join(missing_examples[:10])
        )

    torch, _transformers, tokenizer, model, _bits_config, _peft_api, _resolved = (
        _load_model_and_tokenizer(config, model_path=model_path)
    )
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5

        fast_path = bool(getattr(modeling_qwen3_5, "is_fast_path_available", False))
    except (ImportError, AttributeError):
        fast_path = None
    model = _load_adapter(model, adapter_path)
    model.eval()
    model_config = getattr(model, "config", None)
    if model_config is not None and hasattr(model_config, "use_cache"):
        model_config.use_cache = True
    device = _model_input_device(model, torch)
    model_name = _model_name(config, adapter_path)
    results: list[GenerationResult] = []

    for record in records:
        identifier = str(record["id"])
        example = examples_by_id[identifier]
        messages = _prepare_inference_messages(record["messages"][:2])
        started = time.perf_counter()
        input_length: int | None = None
        generated_tokens: int | None = None
        raw_text = ""
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                # Hard-coded at inference: both Qwen3 and Qwen3.5 support the
                # no-thinking chat-template switch, and a config typo must not
                # re-enable long reasoning during the competition run.
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True,
            )
            if hasattr(encoded, "to"):
                encoded = encoded.to(device)
            elif isinstance(encoded, dict):
                encoded = {
                    key: value.to(device) if hasattr(value, "to") else value
                    for key, value in encoded.items()
                }
            if isinstance(encoded, Mapping):
                input_ids = encoded["input_ids"]
                attention_mask = encoded.get("attention_mask")
            else:
                input_ids = encoded
                attention_mask = None
            input_length = int(input_ids.shape[-1])
            generation_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "use_cache": True,
            }
            forward_candidates = [getattr(model, "forward", None)]
            get_base_model = getattr(model, "get_base_model", None)
            if callable(get_base_model):
                base_model = get_base_model()
                forward_candidates.append(getattr(base_model, "forward", None))
            if any(forward is not None for forward in forward_candidates):
                try:
                    supports_logits_to_keep = any(
                        "logits_to_keep" in inspect.signature(forward).parameters
                        for forward in forward_candidates
                        if forward is not None
                    )
                except (TypeError, ValueError):
                    supports_logits_to_keep = False
                if supports_logits_to_keep:
                    generation_kwargs["logits_to_keep"] = 1
            if attention_mask is not None:
                generation_kwargs["attention_mask"] = attention_mask
            pad_token_id = getattr(tokenizer, "pad_token_id", None)
            eos_token_id = getattr(tokenizer, "eos_token_id", None)
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            stop_ids = [
                int(token_id) for token_id in (eos_token_id, im_end_id) if token_id is not None
            ]
            if stop_ids:
                generation_kwargs["eos_token_id"] = sorted(set(stop_ids))
            if pad_token_id is not None:
                generation_kwargs["pad_token_id"] = pad_token_id
            elif eos_token_id is not None:
                generation_kwargs["pad_token_id"] = eos_token_id
            if force_select_start:
                select_id = _select_token_id(tokenizer)
                if select_id is None:
                    raise ValueError("tokenizer does not encode SELECT as one token")
                generation_kwargs["logits_processor"] = [_ForceSelectStart(input_length, select_id)]
            with torch.inference_mode():
                generated = model.generate(**generation_kwargs)
            raw_text = _generated_text(tokenizer, generated, input_length)
            sequences = getattr(generated, "sequences", generated)
            generated_sequence = sequences[0] if getattr(sequences, "ndim", 1) > 1 else sequences
            sequence_length = (
                int(generated_sequence.shape[-1])
                if hasattr(generated_sequence, "shape")
                else len(generated_sequence)
            )
            generated_tokens = max(0, sequence_length - input_length)
            predicted_sql = (
                response_decoder(raw_text)
                if response_decoder is not None
                else extract_sql(raw_text)
            )
            if retry_truncated and generated_tokens >= max_new_tokens:
                retry_limit = retry_max_new_tokens or max(max_new_tokens * 2, 160)
                if retry_limit > max_new_tokens:
                    retry_kwargs = dict(generation_kwargs)
                    retry_kwargs["max_new_tokens"] = retry_limit
                    with torch.inference_mode():
                        generated = model.generate(**retry_kwargs)
                    raw_text = _generated_text(tokenizer, generated, input_length)
                    sequences = getattr(generated, "sequences", generated)
                    generated_sequence = (
                        sequences[0] if getattr(sequences, "ndim", 1) > 1 else sequences
                    )
                    sequence_length = (
                        int(generated_sequence.shape[-1])
                        if hasattr(generated_sequence, "shape")
                        else len(generated_sequence)
                    )
                    generated_tokens = max(0, sequence_length - input_length)
                    predicted_sql = (
                        response_decoder(raw_text)
                        if response_decoder is not None
                        else extract_sql(raw_text)
                    )
            if postprocess_sql is not None:
                predicted_sql = postprocess_sql(identifier, predicted_sql, verifier)
            latency_seconds = time.perf_counter() - started
            generation_error = None
        except Exception as exc:
            latency_seconds = time.perf_counter() - started
            # Keep a generated response when only SQL extraction failed.  This
            # is essential for diagnosing truncated/prose responses instead of
            # collapsing them into an indistinguishable empty string.
            predicted_sql = ""
            generation_error = f"{type(exc).__name__}: {exc}"[:1000]

        validation = verifier.validate(predicted_sql, execute=execute_validation)
        results.append(
            GenerationResult(
                id=identifier,
                query=example.query,
                predicted_sql=predicted_sql,
                latency_seconds=latency_seconds,
                provider="local-qlora" if adapter_path is not None else "local-base",
                model=model_name,
                reasoning_effort="none",
                prompt_version=R2_INFERENCE_PROMPT_VERSION,
                cache_key=stable_hash(
                    {
                        "model": model_name,
                        "adapter": str(adapter_path) if adapter_path is not None else None,
                        "id": identifier,
                        "prompt": messages,
                        "max_new_tokens": max_new_tokens,
                        "force_select_start": force_select_start,
                        "response_decoder": response_decoder_version,
                    }
                ),
                validation=validation,
                generation_error=generation_error,
                raw_text=raw_text,
                input_tokens=input_length,
                generated_tokens=generated_tokens,
            )
        )

    JsonlCheckpoint.write_results(output_path, results)
    valid_count = sum(result.validation.valid for result in results)
    input_token_counts = [
        result.input_tokens for result in results if result.input_tokens is not None
    ]
    generated_token_counts = [
        result.generated_tokens for result in results if result.generated_tokens is not None
    ]
    base_model = getattr(model, "get_base_model", lambda: model)()
    peft_configs, active_adapters = _adapter_metadata(model, adapter_path)
    return {
        "count": len(results),
        "valid_sql": valid_count,
        "invalid_sql": len(results) - valid_count,
        "model": model_name,
        "inference_variant": "adapter" if adapter_path is not None else "base",
        "output": str(output_path),
        "mean_latency_seconds": sum(result.latency_seconds for result in results) / len(results),
        "fast_path": fast_path,
        "max_new_tokens": max_new_tokens,
        "retry_truncated": retry_truncated,
        "retry_max_new_tokens": retry_max_new_tokens,
        "force_select_start": force_select_start,
        "model_class": base_model.__class__.__name__,
        "peft_adapters": sorted(str(name) for name in peft_configs),
        "active_adapters": active_adapters,
        "input_tokens": {
            "mean": sum(input_token_counts) / len(input_token_counts)
            if input_token_counts
            else None,
            "max": max(input_token_counts) if input_token_counts else None,
        },
        "generated_tokens": {
            "mean": sum(generated_token_counts) / len(generated_token_counts)
            if generated_token_counts
            else None,
            "max": max(generated_token_counts) if generated_token_counts else None,
            "hit_limit": sum(count >= max_new_tokens for count in generated_token_counts),
        },
    }
