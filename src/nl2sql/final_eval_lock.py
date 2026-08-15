from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from nl2sql.acceptance_pool import audit_review_pool_integrity
from nl2sql.generation.prompts import COMPACT_LINKED_RETRIEVED_PROMPT_VERSION
from nl2sql.schema_repair import UniqueColumnRepairer

_REQUIRED_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def build_final_eval_lock(
    *,
    workspace_root: Path,
    review_dir: Path,
    qlora_config_path: Path,
    training_manifest_path: Path,
    schema_path: Path,
    database_path: Path,
    v2_adapter_path: Path,
    v4_adapter_path: Path,
    runtime_dir: Path,
    v2_adapter_manifest_path: Path | None = None,
    v4_adapter_manifest_path: Path | None = None,
) -> dict[str, object]:
    """Build the pre-annotation identity lock without invoking a model runtime."""

    integrity = audit_review_pool_integrity(review_dir)
    qlora_config = _read_json(qlora_config_path)
    training_manifest = _read_json(training_manifest_path)
    blockers: list[str] = []
    file_evidence: dict[str, object] = {}

    required_files = {
        "qlora_config": qlora_config_path,
        "training_manifest": training_manifest_path,
        "schema_catalog": schema_path,
        "database": database_path,
        "prompt_source": workspace_root / "src/nl2sql/generation/prompts.py",
        "schema_repair_source": workspace_root / "src/nl2sql/schema_repair.py",
        "pipeline_source": workspace_root / "src/nl2sql/pipeline.py",
        "verifier_source": workspace_root / "src/nl2sql/verification/sql.py",
        "review_manifest": review_dir / "manifest.json",
        "hidden_queue": review_dir / "hidden.jsonl",
        "challenge_queue": review_dir / "challenge.jsonl",
    }
    for name, path in required_files.items():
        if not path.is_file():
            blockers.append(f"missing required file: {path}")
            continue
        file_evidence[name] = _file_evidence(path)

    training_files: dict[str, object] = {}
    for split in ("train", "validation"):
        metadata = training_manifest.get(split)
        if not isinstance(metadata, dict) or not isinstance(metadata.get("path"), str):
            blockers.append(f"training manifest missing {split} path")
            continue
        path = _resolve_workspace_path(workspace_root, metadata["path"])
        if not path.is_file():
            blockers.append(f"missing training {split} file: {path}")
            continue
        evidence = _file_evidence(path)
        evidence["manifest_sha256"] = metadata.get("sha256")
        evidence["matches_manifest"] = evidence["sha256"] == metadata.get("sha256")
        if not evidence["matches_manifest"]:
            blockers.append(f"training {split} hash does not match manifest")
        training_files[split] = evidence

    adapter_evidence = {
        "v2_rollback": _adapter_evidence(v2_adapter_path, manifest_path=v2_adapter_manifest_path),
        "v4_rc1": _adapter_evidence(v4_adapter_path, manifest_path=v4_adapter_manifest_path),
    }
    for name, evidence in adapter_evidence.items():
        if not evidence["complete"]:
            blockers.append(f"{name} adapter evidence is incomplete: {evidence['missing_files']}")

    runtime_evidence: dict[str, object] = {}
    for filename in (
        "vllm-chat-benchmark.json",
        "vllm-startup.log",
        "vllm-metrics-before.prom",
        "vllm-metrics-after.prom",
        "vllm-metrics-final.prom",
    ):
        path = runtime_dir / filename
        if not path.is_file():
            blockers.append(f"missing runtime evidence: {path}")
            continue
        runtime_evidence[filename] = _file_evidence(path)

    benchmark_path = runtime_dir / "vllm-chat-benchmark.json"
    benchmark_identity: dict[str, object] = {}
    if benchmark_path.is_file():
        benchmark = _read_json(benchmark_path)
        benchmark_identity = {
            "model": benchmark.get("model"),
            "model_identity": benchmark.get("model_identity"),
            "max_tokens": benchmark.get("max_tokens"),
            "concurrency_levels": [
                item.get("concurrency")
                for item in benchmark.get("results", [])
                if isinstance(item, dict)
            ],
        }
        if benchmark.get("model") != "Qwen2.5-7B-CustomerService-v4":
            blockers.append("runtime benchmark does not identify the v4 served adapter")

    startup_features: dict[str, object] = {}
    startup_path = runtime_dir / "vllm-startup.log"
    if startup_path.is_file():
        startup = startup_path.read_text(encoding="utf-8", errors="replace")
        startup_features = {
            "vllm_version": "0.19.1" if "version 0.19.1" in startup else None,
            "dtype": "bfloat16" if "'dtype': 'bfloat16'" in startup else None,
            "flash_attention_2": "Using FlashAttention version 2" in startup,
            "prefix_caching": "'enable_prefix_caching': True" in startup,
            "chunked_prefill": "Chunked prefill is enabled" in startup,
            "cuda_graph": "Capturing CUDA graphs" in startup,
            "max_model_len": 4096 if "'max_model_len': 4096" in startup else None,
            "max_num_seqs": 8 if "'max_num_seqs': 8" in startup else None,
            "max_num_batched_tokens": (
                8192 if "'max_num_batched_tokens': 8192" in startup else None
            ),
            "kv_cache_tokens": 81712 if "GPU KV cache size: 81,712 tokens" in startup else None,
        }
        if not all(
            (
                startup_features["dtype"],
                startup_features["flash_attention_2"],
                startup_features["prefix_caching"],
                startup_features["chunked_prefill"],
                startup_features["cuda_graph"],
            )
        ):
            blockers.append("runtime startup log is missing required acceleration evidence")

    if not integrity["passed"]:
        blockers.append("sealed hidden/challenge integrity audit failed")
    if qlora_config.get("output_dir") != "artifacts/checkpoints/qwen25-7b-customer-service-v4":
        blockers.append("QLoRA config does not identify the v4 adapter output")

    return {
        "version": "customer-service-final-eval-lock-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "candidate": "qwen25-v4-schema-repair-rc1",
        "ready_for_annotation": not blockers,
        "blockers": blockers,
        "model": {
            "model_id": qlora_config.get("model_id"),
            "model_source": qlora_config.get("model_source"),
            "model_revision": qlora_config.get("model_revision"),
            "base_weights_manifest_sha256": qlora_config.get("expected_weights_manifest_sha256"),
            "compute_dtype": qlora_config.get("compute_dtype"),
            "quantization": qlora_config.get("quantization"),
            "training_config_sha256": file_evidence.get("qlora_config", {}).get("sha256"),
            "training_data": training_files,
            "adapters": adapter_evidence,
        },
        "pipeline": {
            "prompt_version": COMPACT_LINKED_RETRIEVED_PROMPT_VERSION,
            "prompt_strategy": "retrieved-compact-linked",
            "few_shot_k": 2,
            "schema_repair_version": UniqueColumnRepairer.version,
            "decoding": {
                "temperature": 0,
                "max_output_tokens": 192,
                "enable_thinking": False,
            },
        },
        "pre_registered_systems": [
            "Qwen2.5-7B-Instruct-base+common-pipeline",
            "Qwen2.5-7B-CustomerService-v2+common-pipeline",
            "Qwen2.5-7B-CustomerService-v4+common-pipeline",
        ],
        "acceptance_gates": {
            "valid_sql_rate": 0.98,
            "answerable_candidate_set_correct_rate": 0.80,
            "required_field_coverage_rate": 0.85,
            "unanswerable_correct_empty_rate": 0.85,
            "challenge_is_diagnostic_only": True,
        },
        "sealed_review_integrity": integrity,
        "runtime": {
            "benchmark_identity": benchmark_identity,
            "startup_features": startup_features,
            "files": runtime_evidence,
        },
        "files": file_evidence,
        "model_runtime_used": False,
    }


def _adapter_evidence(
    path: Path,
    *,
    manifest_path: Path | None = None,
) -> dict[str, object]:
    files: list[dict[str, object]] = []
    missing_files: list[str] = []
    for filename in _REQUIRED_ADAPTER_FILES:
        candidate = path / filename
        if candidate.is_file():
            files.append(_file_evidence(candidate))
        else:
            missing_files.append(filename)
    if missing_files and manifest_path is not None and manifest_path.is_file():
        remote = _read_json(manifest_path)
        remote_files = remote.get("files")
        remote_manifest_sha256 = remote.get("manifest_sha256")
        if isinstance(remote_files, list) and all(isinstance(item, dict) for item in remote_files):
            remote_names = {
                Path(str(item.get("path", ""))).name
                for item in remote_files
                if isinstance(item.get("sha256"), str)
                and len(str(item["sha256"])) == 64
                and isinstance(item.get("bytes"), int)
                and int(item["bytes"]) > 0
            }
            payload = json.dumps(remote_files, ensure_ascii=False, sort_keys=True).encode("utf-8")
            computed_manifest_sha256 = hashlib.sha256(payload).hexdigest()
            if (
                remote_names == set(_REQUIRED_ADAPTER_FILES)
                and remote_manifest_sha256 == computed_manifest_sha256
            ):
                return {
                    "path": str(path),
                    "complete": True,
                    "missing_files": [],
                    "files": remote_files,
                    "manifest_sha256": computed_manifest_sha256,
                    "evidence_source": "remote_hash_manifest",
                    "evidence_manifest": str(manifest_path),
                }

    manifest_payload = json.dumps(files, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {
        "path": str(path),
        "complete": not missing_files,
        "missing_files": missing_files,
        "files": files,
        "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest() if files else None,
        "evidence_source": "local_files",
        "evidence_manifest": None,
    }


def _file_evidence(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _resolve_workspace_path(workspace_root: Path, raw_path: str) -> Path:
    normalized = Path(raw_path.replace("\\", "/"))
    return normalized if normalized.is_absolute() else workspace_root / normalized
