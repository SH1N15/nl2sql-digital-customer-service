from __future__ import annotations

import hashlib
import inspect
import json
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "Qwen/Qwen3-14B"
DEFAULT_REVISION = "6b837d17776dcf0f91d781839615d0271a065dc7"
DEFAULT_MAX_SEQ_LENGTH = 8192
DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
TOKENIZER_ALLOW_PATTERNS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
    "special_tokens_map.json",
    "*.model",
    "*.tiktoken",
    "config.json",
)


class R2TrainingError(ValueError):
    """Raised when the R2 data or execution contract is not safe to run."""


@dataclass(frozen=True, slots=True)
class QLoRAConfig:
    """Reproducible single-A10 QLoRA contract.

    The values are deliberately conservative.  The config is only a contract;
    the model must still pass :func:`run_qlora_preflight` on the target GPU.
    """

    model_id: str = DEFAULT_MODEL_ID
    model_source: str = "modelscope"
    model_revision: str = DEFAULT_REVISION
    tokenizer_revision: str = DEFAULT_REVISION
    model_loader: str = "causal_lm"
    quantization: str = "4bit-nf4"
    quantize_output_head: bool = True
    device_map: str = "auto"
    compute_dtype: str = "float16"
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = True
    enable_thinking: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = field(default_factory=lambda: DEFAULT_TARGET_MODULES)
    learning_rate: float = 2e-4
    num_train_epochs: float = 1.0
    seed: int = 20260806
    output_dir: str = "artifacts/checkpoints/r2"
    target_scope: str | None = None
    expected_weights_manifest_sha256: str | None = None
    source_loss_weights: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.model_id.strip():
            raise R2TrainingError("model_id must not be empty")
        if self.model_source not in {"modelscope", "huggingface"}:
            raise R2TrainingError("model_source must be modelscope or huggingface")
        if not self.model_revision.strip():
            raise R2TrainingError("model_revision is required for reproducibility")
        if not self.tokenizer_revision.strip():
            raise R2TrainingError("tokenizer_revision is required for reproducibility")
        if self.model_loader not in {"causal_lm", "image_text_to_text"}:
            raise R2TrainingError("model_loader must be causal_lm or image_text_to_text")
        if self.device_map not in {"auto", "single_gpu"}:
            raise R2TrainingError("device_map must be auto or single_gpu")
        if self.quantization not in {"4bit-nf4", "none"}:
            raise R2TrainingError("quantization must be 4bit-nf4 or none")
        if self.compute_dtype not in {"float16", "bfloat16"}:
            raise R2TrainingError("compute_dtype must be float16 or bfloat16")
        if not 256 <= self.max_seq_length <= DEFAULT_MAX_SEQ_LENGTH:
            raise R2TrainingError("max_seq_length must be between 256 and 8192")
        if self.batch_size != 1:
            raise R2TrainingError("A10 preflight requires batch_size=1")
        if self.gradient_accumulation_steps < 1:
            raise R2TrainingError("gradient_accumulation_steps must be positive")
        if not self.gradient_checkpointing:
            raise R2TrainingError("gradient_checkpointing must be enabled for the A10 path")
        if self.enable_thinking:
            raise R2TrainingError("enable_thinking must be false for the SFT contract")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise R2TrainingError("lora_r and lora_alpha must be positive")
        if not 0 <= self.lora_dropout < 1:
            raise R2TrainingError("lora_dropout must be in [0, 1)")
        if not self.target_modules:
            raise R2TrainingError("target_modules must not be empty")
        if self.target_scope is not None and not self.target_scope.strip():
            raise R2TrainingError("target_scope must be non-empty when provided")
        if self.learning_rate <= 0 or self.num_train_epochs <= 0:
            raise R2TrainingError("learning_rate and num_train_epochs must be positive")
        if any(
            not str(source).strip() or float(weight) <= 0
            for source, weight in self.source_loss_weights.items()
        ):
            raise R2TrainingError(
                "source_loss_weights must use non-empty names and positive values"
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> QLoRAConfig:
        values = dict(raw)
        if "target_modules" in values:
            values["target_modules"] = tuple(str(item) for item in values["target_modules"])
        config = cls(**values)
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: Path) -> QLoRAConfig:
        return cls.from_mapping(json.loads(path.read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_sha256(config: QLoRAConfig) -> str:
    payload = json.dumps(config.to_dict(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _runtime_versions(torch_module: Any, transformers_module: Any) -> dict[str, str]:
    versions: dict[str, str] = {
        "torch": str(getattr(torch_module, "__version__", "unknown")),
        "transformers": str(getattr(transformers_module, "__version__", "unknown")),
    }
    for package in (
        "bitsandbytes",
        "peft",
        "accelerate",
        "huggingface-hub",
        "modelscope",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "missing"
    return versions


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise R2TrainingError(f"invalid JSONL at {path}:{line_number}") from exc
        if not isinstance(record, dict):
            raise R2TrainingError(f"JSONL record must be an object at {path}:{line_number}")
        records.append(record)
    return records


def _validate_message_record(record: Mapping[str, Any], *, source: str) -> str:
    identifier = str(record.get("id", "")).strip()
    messages = record.get("messages")
    if not identifier or not isinstance(messages, list) or len(messages) != 3:
        raise R2TrainingError(f"invalid SFT record in {source}: {identifier or '<missing id>'}")
    roles = [message.get("role") for message in messages if isinstance(message, dict)]
    if roles != ["system", "user", "assistant"]:
        raise R2TrainingError(f"invalid SFT role order in {source}: {identifier}")
    if any(
        not isinstance(message, dict) or not str(message.get("content", "")).strip()
        for message in messages
    ):
        raise R2TrainingError(f"empty SFT message in {source}: {identifier}")
    return identifier


def _summary(path: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "path": str(path),
        "count": len(records),
        "sha256": sha256_file(path),
        "ids": [str(record["id"]) for record in records],
    }


def summarize_training_sources(
    records: Sequence[Mapping[str, Any]],
    source_loss_weights: Mapping[str, float],
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    weighted_exposure: dict[str, float] = {}
    for record in records:
        source = str(record.get("source", "unlabeled"))
        counts[source] = counts.get(source, 0) + 1
        weighted_exposure[source] = weighted_exposure.get(source, 0.0) + float(
            source_loss_weights.get(source, 1.0)
        )
    return {
        "counts": dict(sorted(counts.items())),
        "loss_weights": {key: float(value) for key, value in sorted(source_loss_weights.items())},
        "weighted_exposure": dict(sorted(weighted_exposure.items())),
    }


def merge_sft_data(
    official_dir: Path,
    synthetic_dir: Path,
    output_dir: Path,
    *,
    hard_dir: Path | None = None,
    require_review_passed: bool = True,
) -> dict[str, Any]:
    """Merge official development data with reviewed synthetic data.

    The holdout file is copied unchanged from ``official_dir`` and never mixed
    into training. The synthetic manifest is a hard gate: pending or failed
    review rows cannot be promoted into a training artifact. ``hard_dir`` is
    an optional, development-only error replay set with prefixed IDs; it is
    accepted only when it has no overlap with official or holdout IDs.
    """

    official_manifest_path = official_dir / "manifest.json"
    synthetic_manifest_path = synthetic_dir / "manifest.json"
    if not official_manifest_path.exists() or not synthetic_manifest_path.exists():
        raise R2TrainingError("official and synthetic manifest.json files are required")
    official_manifest = json.loads(official_manifest_path.read_text(encoding="utf-8"))
    synthetic_manifest = json.loads(synthetic_manifest_path.read_text(encoding="utf-8"))
    review = synthetic_manifest.get("human_review", {})
    if require_review_passed and (
        review.get("status") != "review_passed"
        or int(review.get("pending", 0)) != 0
        or int(review.get("failed", 0)) != 0
    ):
        raise R2TrainingError("synthetic data is not released: human_review must be review_passed")

    official_train_path = official_dir / "train.jsonl"
    official_validation_path = official_dir / "validation.jsonl"
    synthetic_train_path = synthetic_dir / "train.jsonl"
    for path in (official_train_path, official_validation_path, synthetic_train_path):
        if not path.exists():
            raise R2TrainingError(f"missing SFT input: {path}")
    official_train = _read_jsonl(official_train_path)
    official_validation = _read_jsonl(official_validation_path)
    synthetic_train = _read_jsonl(synthetic_train_path)
    hard_manifest_path = hard_dir / "manifest.json" if hard_dir is not None else None
    hard_train_path = hard_dir / "train.jsonl" if hard_dir is not None else None
    hard_train: list[dict[str, Any]] = []
    hard_manifest: dict[str, Any] = {}
    if hard_dir is not None and not hard_dir.exists():
        raise R2TrainingError(f"hard error directory does not exist: {hard_dir}")
    if hard_dir is not None and hard_dir.exists():
        if hard_manifest_path is None or hard_train_path is None or not hard_manifest_path.exists():
            raise R2TrainingError("hard error directory requires manifest.json and train.jsonl")
        hard_manifest = json.loads(hard_manifest_path.read_text(encoding="utf-8"))
        hard_train = _read_jsonl(hard_train_path)
    for record in official_train:
        _validate_message_record(record, source=str(official_train_path))
    for record in official_validation:
        _validate_message_record(record, source=str(official_validation_path))
    for record in synthetic_train:
        _validate_message_record(record, source=str(synthetic_train_path))
    for record in hard_train:
        _validate_message_record(record, source=str(hard_train_path))

    train_ids = [str(record["id"]) for record in official_train]
    holdout_ids = {str(record["id"]) for record in official_validation}
    synthetic_ids = [str(record["id"]) for record in synthetic_train]
    hard_ids = [str(record["id"]) for record in hard_train]
    if len(train_ids) != len(set(train_ids)):
        raise R2TrainingError("duplicate IDs in official training data")
    if len(synthetic_ids) != len(set(synthetic_ids)):
        raise R2TrainingError("duplicate IDs in synthetic training data")
    if len(hard_ids) != len(set(hard_ids)):
        raise R2TrainingError("duplicate IDs in hard-error training data")
    if set(train_ids) & holdout_ids:
        raise R2TrainingError("official training and holdout IDs overlap")
    if set(train_ids) & set(synthetic_ids):
        raise R2TrainingError("official and synthetic training IDs overlap")
    if set(synthetic_ids) & holdout_ids:
        raise R2TrainingError("synthetic training and holdout IDs overlap")
    if set(hard_ids) & holdout_ids:
        raise R2TrainingError("hard-error training and holdout IDs overlap")
    if set(hard_ids) & (set(train_ids) | set(synthetic_ids)):
        raise R2TrainingError("hard-error IDs overlap another training source")

    tagged_official = [{**record, "source": "official"} for record in official_train]
    tagged_synthetic = [{**record, "source": "synthetic"} for record in synthetic_train]
    tagged_hard: list[dict[str, Any]] = []
    for record in hard_train:
        source = str(record.get("source", "hard")).strip() or "hard"
        if source != "hard" and not source.startswith("hard_"):
            raise R2TrainingError(f"hard-error record has invalid training source: {source}")
        tagged_hard.append({**record, "source": source})
    merged_train = tagged_official + tagged_synthetic + tagged_hard
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"

    def write_records(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
        payload = "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in records
        )
        path.write_text(payload, encoding="utf-8", newline="\n")

    write_records(train_path, merged_train)
    write_records(validation_path, official_validation)
    manifest = {
        "format": "nl2sql-sft-r2-v1",
        "model_input": "messages-jsonl",
        "train": _summary(train_path, merged_train),
        "validation": _summary(validation_path, official_validation),
        "sources": [
            {
                "name": "official-development",
                "manifest": str(official_manifest_path),
                "manifest_sha256": sha256_file(official_manifest_path),
                "count": len(official_train),
                "input_sha256": sha256_file(official_train_path),
                "prompt_version": official_manifest.get("prompt_version"),
            },
            {
                "name": "synthetic-reviewed",
                "manifest": str(synthetic_manifest_path),
                "manifest_sha256": sha256_file(synthetic_manifest_path),
                "count": len(synthetic_train),
                "input_sha256": sha256_file(synthetic_train_path),
                "review_status": review.get("status"),
                "prompt_version": synthetic_manifest.get("prompt_version"),
            },
        ],
        "holdout_ids": sorted(holdout_ids),
        "overlap": [],
    }
    if hard_dir is not None and hard_train:
        manifest["sources"].append(
            {
                "name": "development-hard-errors",
                "manifest": str(hard_manifest_path),
                "manifest_sha256": sha256_file(hard_manifest_path),
                "count": len(hard_train),
                "input_sha256": sha256_file(hard_train_path),
                "source_report": hard_manifest.get("source_report"),
                "prompt_version": hard_manifest.get("prompt_version"),
                "selection": hard_manifest.get("selection"),
            }
        )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def _as_token_ids(value: Any) -> list[int]:
    if isinstance(value, dict):
        value = value.get("input_ids")
    elif hasattr(value, "input_ids"):
        value = value.input_ids
    if value is None:
        raise R2TrainingError("tokenizer output does not contain input_ids")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(item) for item in value]


def _assistant_start_from_text_offsets(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    full_ids: Sequence[int],
) -> tuple[list[int], int] | None:
    """Recover the assistant boundary when BPE merges break prefix IDs."""

    full_text = tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if not isinstance(full_text, str):
        return None
    marker = "__NL2SQL_ASSISTANT_CONTENT_MARKER_9f2c__"
    marker_messages = [dict(message) for message in messages]
    marker_messages[-1]["content"] = marker
    marker_text = tokenizer.apply_chat_template(
        marker_messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if not isinstance(marker_text, str):
        return None
    content_start = marker_text.find(marker)
    if content_start < 0 or not full_text.startswith(marker_text[:content_start]):
        return None
    try:
        encoded = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        candidate_ids = _as_token_ids(encoded)
        offsets = encoded.get("offset_mapping") if isinstance(encoded, Mapping) else None
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return None
    if not isinstance(offsets, list) or len(offsets) != len(candidate_ids):
        return None
    start = next(
        (index for index, pair in enumerate(offsets) if pair[1] > content_start),
        None,
    )
    if start is None or start >= len(candidate_ids) or list(candidate_ids) != list(full_ids):
        return None
    return candidate_ids, start


def assistant_only_tokens(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    max_seq_length: int,
    enable_thinking: bool = False,
) -> tuple[list[int], list[int], int]:
    """Tokenize one chat and mask system/user tokens from the loss."""

    if enable_thinking:
        raise R2TrainingError("assistant_only_tokens requires enable_thinking=False")
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise R2TrainingError("SFT messages must end with an assistant message")
    kwargs = {"tokenize": True, "enable_thinking": False}
    full_ids = _as_token_ids(
        tokenizer.apply_chat_template(list(messages), add_generation_prompt=False, **kwargs)
    )
    prefix_ids = _as_token_ids(
        tokenizer.apply_chat_template(list(messages[:-1]), add_generation_prompt=True, **kwargs)
    )
    start = None
    if full_ids[: len(prefix_ids)] == prefix_ids:
        start = len(prefix_ids)
    else:
        for offset in range(max(0, len(full_ids) - len(prefix_ids) + 1)):
            if full_ids[offset : offset + len(prefix_ids)] == prefix_ids:
                start = offset + len(prefix_ids)
                break
    if start is None or start >= len(full_ids):
        recovered = _assistant_start_from_text_offsets(tokenizer, messages, full_ids)
        if recovered is None:
            raise R2TrainingError("could not locate assistant span in chat template")
        full_ids, start = recovered
    if len(full_ids) > max_seq_length:
        raise R2TrainingError(
            f"record exceeds max_seq_length={max_seq_length}; refusing silent truncation"
        )
    labels = [-100] * start + full_ids[start:]
    if not any(label != -100 for label in labels):
        raise R2TrainingError("assistant target produced no trainable labels")
    return full_ids, labels, start


def _pad_batch(sequences: Sequence[Sequence[int]], pad_value: int) -> list[list[int]]:
    width = max(len(sequence) for sequence in sequences)
    return [list(sequence) + [pad_value] * (width - len(sequence)) for sequence in sequences]


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records = _read_jsonl(path)
    for record in records:
        _validate_message_record(record, source=str(path))
    return records


def build_batch(
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    config: QLoRAConfig,
    *,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Build an un-packed assistant-only batch for Trainer or preflight."""

    if len(records) != config.batch_size:
        raise R2TrainingError(f"expected batch_size={config.batch_size}, got {len(records)}")
    tokenized = [
        assistant_only_tokens(
            tokenizer,
            record["messages"],
            max_seq_length=config.max_seq_length,
            enable_thinking=config.enable_thinking,
        )
        for record in records
    ]
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)
    input_lengths = [len(item[0]) for item in tokenized]
    assistant_starts = [item[2] for item in tokenized]
    input_ids = _pad_batch([item[0] for item in tokenized], int(pad_token_id))
    labels = _pad_batch([item[1] for item in tokenized], -100)
    # Qwen3 supports logits_to_keep.  Keep only positions needed to predict
    # the assistant span, while supplying matching shifted labels to the loss.
    shift_labels_full = [sequence[1:] + [-100] for sequence in labels]
    logits_to_keep = max(
        input_lengths[index] - assistant_starts[index] + 1 for index in range(len(tokenized))
    )
    shift_labels = [sequence[-logits_to_keep:] for sequence in shift_labels_full]
    attention_mask = [
        [1] * length + [0] * (len(input_ids[index]) - length)
        for index, length in enumerate(input_lengths)
    ]
    batch = {
        "input_ids": input_ids,
        "labels": labels,
        "shift_labels": shift_labels,
        "attention_mask": attention_mask,
        "logits_to_keep": logits_to_keep,
    }
    if torch_module is not None:
        tensor_keys = ("input_ids", "labels", "shift_labels", "attention_mask")
        batch = {
            key: torch_module.tensor(batch[key], dtype=torch_module.long) for key in tensor_keys
        } | {"logits_to_keep": logits_to_keep}
    return batch


def _model_batch(batch: Mapping[str, Any], config: QLoRAConfig) -> dict[str, Any]:
    """Adapt loss labels to model-specific logits slicing.

    Qwen3.5's conditional-generation forward accepts ``shift_labels`` for the
    positions selected by ``logits_to_keep``. Passing the full prompt labels at
    the same time makes CrossEntropy compare 143 logits with 7518 targets.
    """

    if config.model_loader != "image_text_to_text":
        return dict(batch)
    adapted = dict(batch)
    labels = adapted.get("labels")
    keep = int(adapted.get("logits_to_keep", 0))
    if labels is not None and keep > 0:
        if hasattr(labels, "ndim"):
            adapted["labels"] = labels[..., -keep:]
        else:
            adapted["labels"] = [row[-keep:] for row in labels]
    return adapted


def _weight_manifest(model_path: Path) -> dict[str, Any]:
    if not model_path.exists():
        raise R2TrainingError(f"model path does not exist: {model_path}")
    weight_files = [
        path
        for path in model_path.rglob("*")
        if path.is_file() and path.suffix.lower() == ".safetensors"
    ]
    if not weight_files:
        raise R2TrainingError(
            f"no safetensors model weights found under {model_path}; refusing .bin-only input"
        )
    files = weight_files + [
        path for path in model_path.rglob("*") if path.is_file() and path.suffix.lower() == ".json"
    ]
    entries = [
        {
            "path": str(path.relative_to(model_path)).replace("\\", "/"),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(files)
    ]
    canonical = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    return {
        "root": str(model_path),
        "files": entries,
        "manifest_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _assert_supported_moe_config(model_path: Path) -> None:
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise R2TrainingError(f"model config.json is missing under {model_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = payload.get("text_config", payload)
    experts = text_config.get("num_experts") or text_config.get("num_local_experts")
    if experts and int(experts) > 1:
        raise R2TrainingError(
            "unsupported routed MoE experts: standard bitsandbytes 4-bit only "
            "quantizes Linear4bit modules; this model exposes expert parameter tensors"
        )


def _is_linear_module(module: Any) -> bool:
    name = module.__class__.__name__.lower()
    return "linear" in name or name in {"conv1d", "quantlinear"}


def discover_target_modules(
    model: Any,
    requested: Sequence[str],
    *,
    scope: str | None = None,
) -> tuple[list[str], list[str]]:
    matched: set[str] = set()
    matched_suffixes: set[str] = set()
    for name, module in model.named_modules():
        if not _is_linear_module(module):
            continue
        if scope is not None and scope not in name:
            continue
        for target in requested:
            if name == target or name.endswith(f".{target}"):
                matched.add(name if scope is not None else target)
                matched_suffixes.add(target)
    missing = sorted(set(requested) - matched_suffixes)
    if not matched or not ({"q_proj", "v_proj"} & matched_suffixes):
        raise R2TrainingError(
            "unsupported target modules: no q_proj/v_proj linear modules were found"
        )
    return sorted(matched), missing


def _import_training_runtime() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        import transformers
        from peft import LoraConfig, get_peft_model
        from transformers import AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise R2TrainingError(
            "R2 runtime is not installed; install the training extra before using the GPU path"
        ) from exc
    return torch, transformers, AutoTokenizer, BitsAndBytesConfig, (LoraConfig, get_peft_model)


def _download_snapshot(
    config: QLoRAConfig,
    *,
    revision: str | None = None,
    allow_patterns: Sequence[str] | None = None,
) -> Path:
    snapshot_revision = config.model_revision if revision is None else revision
    if config.model_source == "modelscope":
        try:
            from modelscope import snapshot_download
        except ImportError as exc:
            raise R2TrainingError("modelscope is required for model_source=modelscope") from exc
        kwargs: dict[str, Any] = {"revision": snapshot_revision}
        if allow_patterns is not None:
            # Keep the tokenizer-only revision from downloading the full model.
            # ``allow_file_pattern`` is supported by the ModelScope versions in
            # the training extra and remains compatible with older SDK names.
            kwargs["allow_file_pattern"] = list(allow_patterns)
        return Path(snapshot_download(config.model_id, **kwargs))
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise R2TrainingError("huggingface_hub is required for model_source=huggingface") from exc
    patterns = (
        list(allow_patterns)
        if allow_patterns is not None
        else [
            "*.safetensors",
            "*.json",
            "*.model",
            "*.tiktoken",
            "*.txt",
            "tokenizer*",
        ]
    )
    return Path(
        snapshot_download(
            repo_id=config.model_id,
            revision=snapshot_revision,
            allow_patterns=patterns,
        )
    )


def _load_model_and_tokenizer(
    config: QLoRAConfig,
    *,
    model_path: Path | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Path]:
    torch, transformers, auto_tokenizer, bits_config, peft_api = _import_training_runtime()
    if not torch.cuda.is_available():
        raise R2TrainingError("CUDA is unavailable; R2 preflight must run on the target GPU")
    resolved_model_path = model_path
    if resolved_model_path is None:
        resolved_model_path = _download_snapshot(config)
    _assert_supported_moe_config(resolved_model_path)
    if config.tokenizer_revision == config.model_revision:
        tokenizer_source = resolved_model_path
        tokenizer_revision = None
    elif config.model_source == "modelscope":
        tokenizer_source = _download_snapshot(
            config,
            revision=config.tokenizer_revision,
            allow_patterns=TOKENIZER_ALLOW_PATTERNS,
        )
        tokenizer_revision = None
    else:
        tokenizer_source = config.model_id
        tokenizer_revision = config.tokenizer_revision
    tokenizer = auto_tokenizer.from_pretrained(tokenizer_source, revision=tokenizer_revision)
    compute_dtype = getattr(torch, config.compute_dtype)
    quantization_config = None
    if config.quantization == "4bit-nf4":
        quantization_config = bits_config(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            # Transformers normally leaves lm_head in FP16.  Qwen3 does not tie
            # it to the input embedding, so this is the main extra memory cost on
            # a 24GB A10.  An empty skip list disables the default output-head skip.
            llm_int8_skip_modules=[] if config.quantize_output_head else None,
        )
    model_kwargs = {
        "device_map": {"": 0} if config.device_map == "single_gpu" else "auto",
        "dtype": compute_dtype,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
    model_cls_name = {
        "causal_lm": "AutoModelForCausalLM",
        "image_text_to_text": "AutoModelForImageTextToText",
    }[config.model_loader]
    model_cls = getattr(transformers, model_cls_name, None)
    if model_cls is None:
        raise R2TrainingError(f"installed Transformers has no {model_cls_name} path")
    try:
        model = model_cls.from_pretrained(resolved_model_path, **model_kwargs)
    except (KeyError, OSError, ValueError) as exc:
        raise R2TrainingError(f"unable to load text-only Qwen model: {exc}") from exc
    return torch, transformers, tokenizer, model, bits_config, peft_api, resolved_model_path


def _apply_lora(model: Any, config: QLoRAConfig, peft_api: Any) -> tuple[Any, list[str], list[str]]:
    matched, missing = discover_target_modules(
        model,
        config.target_modules,
        scope=config.target_scope,
    )
    lora_config_cls, get_peft_model = peft_api
    lora_config = lora_config_cls(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=matched,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        enable_input_grads = getattr(model, "enable_input_require_grads", None)
        if enable_input_grads is not None:
            enable_input_grads()
    return model, matched, missing


def _model_input_device(model: Any, torch_module: Any) -> Any:
    embedding = model.get_input_embeddings()
    device = getattr(getattr(embedding, "weight", None), "device", None)
    if device is not None and getattr(device, "type", "") != "meta":
        return device
    return torch_module.device("cuda:0")


def run_qlora_preflight(
    config: QLoRAConfig,
    train_path: Path,
    *,
    report_path: Path | None = None,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Run exactly one forward/backward pass and return an auditable report."""

    started = time.perf_counter()
    report: dict[str, Any] = {
        "status": "failed",
        "model_id": config.model_id,
        "model_source": config.model_source,
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "quantization": config.quantization,
        "config_sha256": config_sha256(config),
        "config": config.to_dict(),
        "train_path": str(train_path),
        "train_sha256": sha256_file(train_path) if train_path.exists() else None,
        "one_forward": False,
        "one_backward": False,
    }

    def finish(status: str, **fields: Any) -> dict[str, Any]:
        report.update(fields)
        report["status"] = status
        report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        return report

    try:
        config.validate()
        records = _load_jsonl_records(train_path)
        if not records:
            raise R2TrainingError("preflight requires at least one training record")
        (
            torch,
            _transformers,
            tokenizer,
            model,
            _bits_config,
            peft_api,
            resolved_model_path,
        ) = _load_model_and_tokenizer(config, model_path=model_path)
        report["runtime_versions"] = _runtime_versions(torch, _transformers)
        measured: list[tuple[int, dict[str, Any]]] = []
        for record in records:
            ids, labels, assistant_start = assistant_only_tokens(
                tokenizer,
                record["messages"],
                max_seq_length=config.max_seq_length,
                enable_thinking=config.enable_thinking,
            )
            measured.append(
                (
                    len(ids),
                    {
                        "id": record["id"],
                        "assistant_start": assistant_start,
                        "assistant_tokens": len(ids) - assistant_start,
                        "trainable_labels": sum(label != -100 for label in labels),
                    },
                )
            )
        measured.sort(key=lambda item: item[0], reverse=True)
        max_length, max_record = measured[0]
        model, matched, missing = _apply_lora(model, config, peft_api)
        model.train()
        model_config = getattr(model, "config", None)
        if model_config is not None and hasattr(model_config, "use_cache"):
            model_config.use_cache = False
        probe_record = next(record for record in records if record["id"] == max_record["id"])
        batch = build_batch(
            tokenizer,
            [probe_record],
            config,
            torch_module=torch,
        )
        device = _model_input_device(model, torch)
        batch = {
            key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()
        }
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        outputs = model(**_model_batch(batch, config))
        report["one_forward"] = True
        loss = getattr(outputs, "loss", None)
        if loss is None:
            raise R2TrainingError("model forward returned no loss")
        loss.backward()
        report["one_backward"] = True
        torch.cuda.synchronize()
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 2)
        weight_manifest = _weight_manifest(resolved_model_path)
        if (
            config.expected_weights_manifest_sha256 is not None
            and weight_manifest["manifest_sha256"] != config.expected_weights_manifest_sha256
        ):
            raise R2TrainingError("model weight manifest SHA256 does not match config")
        return finish(
            "passed",
            observed_max_seq_length=max_length,
            preflight_record=max_record,
            logits_to_keep=int(batch["logits_to_keep"]),
            matched_target_modules=matched,
            missing_target_modules=missing,
            peak_vram_mb=peak_vram_mb,
            loss=float(loss.detach().float().cpu()),
            weights=weight_manifest,
            model_class=model.__class__.__name__,
            cuda_device=str(device),
        )
    except R2TrainingError as exc:
        error_text = str(exc).lower()
        status = (
            "unsupported" if "target modules" in error_text or "moe" in error_text else "failed"
        )
        return finish(status, error=str(exc))
    except Exception as exc:
        message = str(exc)
        if "out of memory" in message.lower() or exc.__class__.__name__ in {
            "OutOfMemoryError",
        }:
            return finish("oom", error=message)
        return finish("failed", error=f"{exc.__class__.__name__}: {message}")


def run_qlora_training(
    config: QLoRAConfig,
    train_path: Path,
    validation_path: Path,
    *,
    preflight_report: Path,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Run the controlled SFT experiment after a passing preflight."""

    config.validate()
    preflight = json.loads(preflight_report.read_text(encoding="utf-8"))
    if preflight.get("status") != "passed":
        raise R2TrainingError("a passed R2 preflight report is required before training")
    if preflight.get("config_sha256") != config_sha256(config):
        raise R2TrainingError("preflight config does not match the current training config")
    if preflight.get("train_sha256") != sha256_file(train_path):
        raise R2TrainingError("preflight train JSONL hash does not match current input")
    preflight_weights = preflight.get("weights") or {}
    preflight_root = preflight_weights.get("root")
    resolved_model_path = model_path or (Path(preflight_root) if preflight_root else None)
    (
        torch,
        transformers,
        tokenizer,
        model,
        _bits_config,
        peft_api,
        _resolved_model_path,
    ) = _load_model_and_tokenizer(
        config,
        model_path=resolved_model_path,
    )
    weight_manifest = _weight_manifest(_resolved_model_path)
    expected_weight_hash = preflight_weights.get("manifest_sha256")
    if expected_weight_hash and weight_manifest["manifest_sha256"] != expected_weight_hash:
        raise R2TrainingError("training model weights do not match the preflight manifest")
    model, matched, missing = _apply_lora(model, config, peft_api)
    train_records = _load_jsonl_records(train_path)
    validation_records = _load_jsonl_records(validation_path)
    if not train_records or not validation_records:
        raise R2TrainingError("R2 training requires non-empty train and validation JSONL")

    class Collator:
        def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            records = [feature["record"] for feature in features]
            batch = _model_batch(
                build_batch(tokenizer, records, config, torch_module=torch), config
            )
            if config.source_loss_weights:
                weights = [
                    float(
                        config.source_loss_weights.get(str(record.get("source", "unlabeled")), 1.0)
                    )
                    for record in records
                ]
                batch["source_loss_weight"] = torch.tensor(weights, dtype=torch.float32).mean()
            return batch

    class RecordDataset(torch.utils.data.Dataset):
        def __init__(self, records: Sequence[Mapping[str, Any]]) -> None:
            self.records = list(records)

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return {"record": self.records[index]}

    training_args_cls = transformers.TrainingArguments
    argument_names = set(inspect.signature(training_args_cls.__init__).parameters)
    args: dict[str, Any] = {
        "output_dir": config.output_dir,
        "per_device_train_batch_size": config.batch_size,
        "per_device_eval_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "gradient_checkpointing": config.gradient_checkpointing,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "logging_steps": 1,
        "save_strategy": "epoch",
        "remove_unused_columns": False,
        "report_to": [],
        "fp16": config.compute_dtype == "float16",
        "bf16": config.compute_dtype == "bfloat16",
        "seed": config.seed,
    }
    if "eval_strategy" in argument_names:
        args["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in argument_names:
        args["evaluation_strategy"] = "epoch"
    training_args = training_args_cls(
        **{key: value for key, value in args.items() if key in argument_names}
    )

    class SourceWeightedTrainer(transformers.Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            source_weight = inputs.pop("source_loss_weight", None)
            keyword_args = (
                {"num_items_in_batch": num_items_in_batch} if num_items_in_batch is not None else {}
            )
            try:
                result = super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    **keyword_args,
                )
            except TypeError as exc:
                if "num_items_in_batch" not in str(exc):
                    raise
                result = super().compute_loss(model, inputs, return_outputs=return_outputs)
            if source_weight is None:
                return result
            if return_outputs:
                loss, outputs = result
                return loss * source_weight.to(loss.device), outputs
            return result * source_weight.to(result.device)

    trainer = SourceWeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=RecordDataset(train_records),
        eval_dataset=RecordDataset(validation_records),
        data_collator=Collator(),
    )
    result = trainer.train()
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    report = {
        "status": "completed",
        "model_id": config.model_id,
        "model_source": config.model_source,
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "config": config.to_dict(),
        "config_sha256": config_sha256(config),
        "train_sha256": sha256_file(train_path),
        "weights": weight_manifest,
        "runtime_versions": _runtime_versions(torch, transformers),
        "matched_target_modules": matched,
        "missing_target_modules": missing,
        "train_count": len(train_records),
        "validation_count": len(validation_records),
        "training_sources": summarize_training_sources(train_records, config.source_loss_weights),
        "train_result": getattr(result, "metrics", {}),
    }
    output_path = Path(config.output_dir) / "r2-run.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report
