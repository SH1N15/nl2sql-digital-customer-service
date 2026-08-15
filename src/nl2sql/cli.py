from __future__ import annotations

import json
import statistics
from hashlib import sha256
from pathlib import Path
from typing import Annotated

import typer

from nl2sql.acceptance import (
    acceptance_sql_examples,
    build_experiment_manifest,
    evaluate_acceptance_sql,
    load_acceptance_examples,
    load_customer_service_answerability_contract,
    validate_acceptance_examples,
)
from nl2sql.acceptance_pool import (
    align_review_checkpoint_results,
    assert_candidates_disjoint_from_questions,
    audit_review_pool_integrity,
    audit_review_pool_leakage,
    build_development_candidate_report,
    build_review_draft_validation_report,
    freeze_acceptance_review_pool,
    load_development_review_candidates,
    load_review_draft,
    promote_review_draft_batch,
    write_acceptance_review_pool,
)
from nl2sql.agent_evaluation import evaluate_grounded_customer_service
from nl2sql.catalog_update import recover_interrupted_catalog_update, update_catalog
from nl2sql.config import AnswerSettings, Settings
from nl2sql.data.prepare import prepare_competition_data
from nl2sql.data.records import load_test_questions, load_validation_examples
from nl2sql.evaluation import evaluate_results
from nl2sql.final_eval_lock import build_final_eval_lock
from nl2sql.generation.backend import create_backend
from nl2sql.generation.prompts import (
    BaselinePromptBuilder,
    CompactLinkedRetrievedPromptBuilder,
    GroundedRetrievedPromptBuilder,
    LinkedRetrievedPromptBuilder,
    RepairPromptBuilder,
    RetrievedPromptBuilder,
    SemanticPlanPromptBuilder,
    StrictRetrievedPromptBuilder,
    StructuredRetrievedPromptBuilder,
)
from nl2sql.grounded_execution import GroundedSqlExecutor
from nl2sql.grounding_guard import CompositeSqlPostprocessor, GroundedSqlPostprocessor
from nl2sql.models import (
    CompetitionQuestion,
    GenerationResult,
    SchemaCatalog,
    ValidationExample,
)
from nl2sql.pipeline import GenerationPipeline
from nl2sql.plan_augmentation import (
    assemble_augmented_plan_corpus,
    load_blocked_plan_fingerprints,
    merge_synthetic_plan_shards,
)
from nl2sql.plan_enumerator import (
    DeterministicPlanEnumerator,
    finalize_plan_enumeration_review,
    validate_plan_enumeration,
    write_plan_enumeration,
)
from nl2sql.plan_training import (
    validate_semantic_plan_sft,
    write_semantic_plan_sft,
)
from nl2sql.postprocessing import ProjectionSupersetPostprocessor
from nl2sql.query_plan import QueryPlanResponseDecoder
from nl2sql.query_plan_conversion import (
    GoldSqlToQueryPlanConverter,
    build_gold_plan_records,
    load_converted_query_plans,
    write_gold_plan_export,
)
from nl2sql.r2_inference import load_sft_record_ids, predict_r2_adapter
from nl2sql.r2_repairs import repair_r2_sql, repair_r2_test_results
from nl2sql.r2_training import (
    QLoRAConfig,
    R2TrainingError,
    merge_sft_data,
    run_qlora_preflight,
    run_qlora_training,
)
from nl2sql.retrieval import (
    FewShotRetriever,
    StructureAwareFewShotRetriever,
    ValueGrounder,
)
from nl2sql.retrieval_diagnostics import (
    diagnose_example_retrieval,
    diagnostics_index_ids,
)
from nl2sql.schema_repair import UniqueColumnRepairer
from nl2sql.selection import select_consensus_candidate
from nl2sql.semantic import (
    SemanticCatalog,
    build_semantic_catalog,
    write_semantic_catalog,
)
from nl2sql.storage import JsonlCheckpoint, ResponseCache, stable_hash
from nl2sql.submission import (
    build_submission,
    measure_cached_response_latencies,
    validate_submission_file,
    write_submission,
)
from nl2sql.synthetic import (
    SyntheticSampler,
    finalize_synthetic_review,
    question_fingerprint,
    rebuild_synthetic_sft,
    validate_synthetic_export,
    write_synthetic_export,
)
from nl2sql.token_stats import (
    measure_message_lengths,
    read_message_jsonl,
    summarize_lengths,
)
from nl2sql.training import validate_sft_export, write_sft_records
from nl2sql.v5_training import build_qwen25_v5_sft
from nl2sql.verification.sql import SqlVerifier

app = typer.Typer(no_args_is_help=True)
QWEN3_TOKENIZER_REVISION = "6b837d17776dcf0f91d781839615d0271a065dc7"
_HARD_STRUCTURAL_LABELS = frozenset({"invalid_generation", "table_selection", "sql_structure"})
_HARD_SEMANTIC_LABELS = frozenset({"projection_missing", "predicate_column", "value_grounding"})


@app.command("build-customer-service-review-pool")
def build_customer_service_review_pool_command(
    output_dir: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_review"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    seed: int = typer.Option(20260813),
    development_count: int = typer.Option(40, min=1),
    hidden_count: int = typer.Option(100, min=1),
    challenge_count: int = typer.Option(20, min=1),
) -> None:
    """Create deterministic, unlabeled review queues from official test questions."""

    source_matches = sorted(path for path in data_dir.glob("*.jsonl") if "测试集" in path.name)
    if len(source_matches) != 1:
        raise typer.BadParameter("data-dir must contain exactly one official test JSONL")
    manifest = write_acceptance_review_pool(
        load_test_questions(data_dir),
        source_path=source_matches[0],
        output_dir=output_dir,
        seed=seed,
        development_count=development_count,
        hidden_count=hidden_count,
        challenge_count=challenge_count,
    )
    typer.echo(json.dumps(manifest, ensure_ascii=False, indent=2))


@app.command("audit-customer-service-review-pool")
def audit_customer_service_review_pool_command(
    review_dir: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_review"
    ),
    training_path: Annotated[
        list[Path] | None,
        typer.Option(help="Repeat for each SFT JSONL to audit."),
    ] = None,
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-review-pool-leakage.json"
    ),
) -> None:
    """Reject exact review-question overlap with SFT or retrieval exports."""

    paths = training_path or [Path("artifacts/training/qwen25-compact-v2/train.jsonl")]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise typer.BadParameter(f"training paths do not exist: {missing}")
    report = audit_review_pool_leakage(review_dir, training_paths=paths)
    _write_metrics(report, output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise typer.Exit(code=1)


@app.command("audit-customer-service-review-integrity")
def audit_customer_service_review_integrity_command(
    review_dir: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_review"
    ),
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-review-sealed-integrity.json"
    ),
) -> None:
    """Verify sealed hidden/challenge queues before offline annotation."""

    report = audit_review_pool_integrity(review_dir)
    _write_metrics(report, output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise typer.Exit(code=1)


@app.command("validate-customer-service-review-draft")
def validate_customer_service_review_draft_command(
    draft_path: Annotated[Path, typer.Option()],
    split: Annotated[str, typer.Option()],
    source_id: Annotated[
        list[str] | None,
        typer.Option(help="Repeat to validate only a deterministic draft batch."),
    ] = None,
    review_dir: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_review"
    ),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-review-draft-validation.json"
    ),
    preview_row_limit: int = typer.Option(3, min=0, max=20),
    require_reviewed: bool = typer.Option(
        True,
        "--require-reviewed/--allow-pending",
        help="Allow a first-review draft to be execution-validated before R2.",
    ),
) -> None:
    """Validate offline Gold drafts without initializing a language model."""

    if split not in {"hidden", "challenge"}:
        raise typer.BadParameter(
            "split must be hidden or challenge",
            param_hint="--split",
        )
    resolved_review_dir = review_dir.resolve()
    if draft_path.resolve().is_relative_to(resolved_review_dir):
        raise typer.BadParameter(
            "draft-path must be outside review-dir to protect sealed queues",
            param_hint="--draft-path",
        )
    if output.resolve().is_relative_to(resolved_review_dir):
        raise typer.BadParameter(
            "output must be outside review-dir to protect sealed queues",
            param_hint="--output",
        )
    if draft_path.resolve() == output.resolve():
        raise typer.BadParameter(
            "draft-path and output must be different files",
            param_hint="--draft-path/--output",
        )
    candidates = load_review_draft(draft_path, split=split)  # type: ignore[arg-type]
    if source_id:
        requested = set(source_id)
        candidates = [candidate for candidate in candidates if candidate.source_id in requested]
        found = {candidate.source_id for candidate in candidates}
        if found != requested:
            raise typer.BadParameter(
                f"source-id values not found in draft: {sorted(requested - found)}",
                param_hint="--source-id",
            )
    report = build_review_draft_validation_report(
        candidates,
        verifier=_acceptance_verifier(artifacts_dir),
        split=split,  # type: ignore[arg-type]
        preview_row_limit=preview_row_limit,
        require_reviewed=require_reviewed,
    )
    report.update(
        {
            "draft_path": str(draft_path),
            "draft_sha256": sha256(draft_path.read_bytes()).hexdigest(),
            "selected_source_ids": [candidate.source_id for candidate in candidates],
            "output": str(output),
        }
    )
    _write_metrics(report, output)
    summary = {key: value for key, value in report.items() if key != "cases"}
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise typer.Exit(code=1)


@app.command("complete-customer-service-review-batch")
def complete_customer_service_review_batch_command(
    draft_path: Annotated[Path, typer.Option()],
    split: Annotated[str, typer.Option()],
    source_id: Annotated[
        list[str] | None,
        typer.Option(help="Repeat for every source ID that passed independent R2."),
    ] = None,
    reviewer_2: Annotated[str, typer.Option()] = "independent-reviewer",
    review_note: Annotated[str, typer.Option()] = (
        "Independent R2 review passed; no disagreement."
    ),
    review_dir: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_review"
    ),
) -> None:
    """Mark one explicitly reviewed draft batch as release-ready."""

    if split not in {"hidden", "challenge"}:
        raise typer.BadParameter("split must be hidden or challenge", param_hint="--split")
    if not source_id:
        raise typer.BadParameter("at least one --source-id is required", param_hint="--source-id")
    if draft_path.resolve().is_relative_to(review_dir.resolve()):
        raise typer.BadParameter(
            "draft-path must be outside review-dir to protect sealed queues",
            param_hint="--draft-path",
        )
    try:
        report = promote_review_draft_batch(
            draft_path,
            split=split,  # type: ignore[arg-type]
            source_ids=source_id,
            reviewer_2=reviewer_2,
            review_note=review_note,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


@app.command("lock-customer-service-final-eval")
def lock_customer_service_final_eval_command(
    workspace_root: Annotated[Path, typer.Option()] = Path("."),
    review_dir: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_review"
    ),
    qlora_config_path: Annotated[Path, typer.Option()] = Path(
        "configs/qwen25-7b-qlora-a10-v4.json"
    ),
    training_manifest_path: Annotated[Path, typer.Option()] = Path(
        "artifacts/training/qwen25-compact-v4/manifest.json"
    ),
    schema_path: Annotated[Path, typer.Option()] = Path("artifacts/data/schema_catalog.json"),
    database_path: Annotated[Path, typer.Option()] = Path("artifacts/data/competition.sqlite3"),
    v2_adapter_path: Annotated[Path, typer.Option()] = Path(
        "artifacts/checkpoints/qwen25-7b-customer-service-v2"
    ),
    v4_adapter_path: Annotated[Path, typer.Option()] = Path(
        "artifacts/checkpoints/qwen25-7b-customer-service-v4"
    ),
    v2_adapter_manifest_path: Annotated[Path | None, typer.Option()] = None,
    v4_adapter_manifest_path: Annotated[Path | None, typer.Option()] = None,
    runtime_dir: Annotated[Path, typer.Option()] = Path("artifacts/metrics/qwen25-7b-v4-runtime"),
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/qwen25-v4-final-eval-lock.json"
    ),
) -> None:
    """Lock model, data, runtime, and sealed-queue identities before annotation."""

    report = build_final_eval_lock(
        workspace_root=workspace_root.resolve(),
        review_dir=review_dir,
        qlora_config_path=qlora_config_path,
        training_manifest_path=training_manifest_path,
        schema_path=schema_path,
        database_path=database_path,
        v2_adapter_path=v2_adapter_path,
        v4_adapter_path=v4_adapter_path,
        v2_adapter_manifest_path=v2_adapter_manifest_path,
        v4_adapter_manifest_path=v4_adapter_manifest_path,
        runtime_dir=runtime_dir,
    )
    _write_metrics(report, output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ready_for_annotation"]:
        raise typer.Exit(code=1)


@app.command("freeze-customer-service-review-pool")
def freeze_customer_service_review_pool_command(
    review_dir: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_review"
    ),
    output_dir: Annotated[Path, typer.Option()] = Path("datasets/customer_service_acceptance_v2"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    split: str = typer.Option(
        "all",
        help="Freeze all reviewed splits, or only development.",
    ),
) -> None:
    """Freeze only reviewed, executable candidates into acceptance datasets."""

    if split not in {"all", "development"}:
        raise typer.BadParameter("split must be all or development", param_hint="--split")
    catalog = _load_catalog(artifacts_dir / "data" / "schema_catalog.json")
    verifier = SqlVerifier(catalog, database_path=artifacts_dir / "data" / "competition.sqlite3")
    report = freeze_acceptance_review_pool(
        review_dir,
        output_dir=output_dir,
        verifier=verifier,
        official_questions=[example.query for example in load_validation_examples(data_dir)],
        splits=("development",)
        if split == "development"
        else (
            "development",
            "hidden",
            "challenge",
        ),
    )
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


@app.command("generate-customer-service-review-candidates")
def generate_customer_service_review_candidates_command(
    review_dir: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_review"
    ),
    split: str = typer.Option(
        "development",
        help="Only development is permitted; hidden/challenge remain sealed.",
    ),
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/checkpoints/customer-service-review-v2-development-candidates.jsonl"
    ),
    report_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-review-v2-development-candidates.json"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    prompt_strategy: str = typer.Option("retrieved-compact-linked"),
    max_workers: int = typer.Option(
        4,
        min=1,
        max=16,
        help="Concurrent requests for vLLM continuous batching.",
    ),
    preview_row_limit: int = typer.Option(3, min=0, max=20),
) -> None:
    """Generate reviewer evidence for development without writing Gold SQL."""

    if split != "development":
        raise typer.BadParameter(
            "candidate generation is restricted to development; "
            "hidden and challenge must remain sealed",
            param_hint="--split",
        )
    _validate_review_candidate_output_paths(
        review_dir=review_dir,
        checkpoint_path=output,
        report_path=report_output,
    )
    candidates = load_development_review_candidates(review_dir)
    assert_candidates_disjoint_from_questions(
        candidates,
        [example.query for example in load_validation_examples(data_dir)],
    )
    questions = [
        CompetitionQuestion(id=candidate.id, query=candidate.query) for candidate in candidates
    ]
    settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        prompt_strategy=prompt_strategy,
    )
    pipeline = _pipeline(settings)
    checkpoint = JsonlCheckpoint(output)
    results = (
        pipeline.run(questions, checkpoint=checkpoint)
        if max_workers == 1
        else pipeline.run_concurrent(
            questions,
            checkpoint=checkpoint,
            max_workers=max_workers,
        )
    )
    verifier = _acceptance_verifier(artifacts_dir)
    report = build_development_candidate_report(
        candidates,
        results,
        verifier=verifier,
        preview_row_limit=preview_row_limit,
    )
    report.update(
        {
            "review_dir": str(review_dir),
            "development_sha256": sha256(
                (review_dir / "development.jsonl").read_bytes()
            ).hexdigest(),
            "checkpoint": str(output),
            "checkpoint_sha256": sha256(output.read_bytes()).hexdigest(),
            "report_output": str(report_output),
        }
    )
    _write_metrics(report, report_output)
    summary = {key: value for key, value in report.items() if key != "cases"}
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    typer.echo(f"Checkpoint: {output}")
    typer.echo(f"Review report: {report_output}")


@app.command("align-customer-service-review-checkpoint")
def align_customer_service_review_checkpoint_command(
    source: Annotated[Path, typer.Option()],
    acceptance_path: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2/development.answerable.jsonl"
    ),
    destination: Annotated[Path, typer.Option()] = Path(
        "artifacts/checkpoints/customer-service-review-v2-development-answerable.jsonl"
    ),
    manifest_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-review-v2-development-answerable-alignment.json"
    ),
) -> None:
    """Select and re-key a development review checkpoint for frozen v2 evaluation."""

    resolved_paths = {
        "source": source.resolve(),
        "acceptance-path": acceptance_path.resolve(),
        "destination": destination.resolve(),
        "manifest-output": manifest_output.resolve(),
    }
    if len(set(resolved_paths.values())) != len(resolved_paths):
        raise typer.BadParameter(
            "source, acceptance-path, destination and manifest-output must be distinct"
        )
    if not source.is_file():
        raise typer.BadParameter("source checkpoint does not exist", param_hint="--source")
    if not acceptance_path.is_file():
        raise typer.BadParameter(
            "frozen acceptance path does not exist",
            param_hint="--acceptance-path",
        )

    aligned, report = align_review_checkpoint_results(
        load_acceptance_examples(acceptance_path),
        load_checkpoint(source),
    )
    JsonlCheckpoint.write_results(destination, aligned)
    report.update(
        {
            "source": str(source),
            "source_sha256": sha256(source.read_bytes()).hexdigest(),
            "acceptance_path": str(acceptance_path),
            "acceptance_sha256": sha256(acceptance_path.read_bytes()).hexdigest(),
            "destination": str(destination),
            "destination_sha256": sha256(destination.read_bytes()).hexdigest(),
            "manifest_output": str(manifest_output),
        }
    )
    _write_metrics(report, manifest_output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    typer.echo(f"Aligned checkpoint: {destination}")
    typer.echo(f"Alignment manifest: {manifest_output}")


def _validate_review_candidate_output_paths(
    *,
    review_dir: Path,
    checkpoint_path: Path,
    report_path: Path,
) -> None:
    resolved_review_dir = review_dir.resolve()
    resolved_checkpoint = checkpoint_path.resolve()
    resolved_report = report_path.resolve()
    if resolved_checkpoint == resolved_report:
        raise typer.BadParameter(
            "output and report-output must be different files",
            param_hint="--output/--report-output",
        )
    for option, resolved_path in (
        ("--output", resolved_checkpoint),
        ("--report-output", resolved_report),
    ):
        if resolved_path.is_relative_to(resolved_review_dir):
            raise typer.BadParameter(
                f"{option} must be outside review-dir to protect review queues",
                param_hint=option,
            )


def _load_catalog(path: Path) -> SchemaCatalog:
    if path.name == "schema_catalog.json" and (path.parent / "competition.sqlite3").is_file():
        recover_interrupted_catalog_update(path.parent)
    return SchemaCatalog.model_validate_json(path.read_text(encoding="utf-8"))


def _load_semantic_catalog(path: Path, catalog: SchemaCatalog) -> SemanticCatalog:
    semantic_catalog = SemanticCatalog.model_validate_json(path.read_text(encoding="utf-8"))
    current_schema_sha256 = stable_hash(catalog.model_dump(mode="json"))
    if semantic_catalog.source_schema_sha256 != current_schema_sha256:
        raise ValueError(
            "semantic_catalog.json is stale after a catalog update; "
            "run build-semantic-catalog again"
        )
    return semantic_catalog


def _load_split_manifest(settings: Settings) -> dict[str, object]:
    return _load_split_manifest_from_artifacts(settings.artifacts_dir)


def _load_split_manifest_from_artifacts(artifacts_dir: Path) -> dict[str, object]:
    path = artifacts_dir / "data" / "split_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _pipeline(
    settings: Settings,
    *,
    retrieval_ids: set[str] | None = None,
) -> GenerationPipeline:
    data_artifacts = settings.artifacts_dir / "data"
    catalog = _load_catalog(data_artifacts / "schema_catalog.json")
    database_path = data_artifacts / "competition.sqlite3"
    verifier = SqlVerifier(catalog, database_path=database_path)
    response_decoder = None
    postprocessor = CompositeSqlPostprocessor(
        GroundedSqlPostprocessor(catalog, database_path),
        ProjectionSupersetPostprocessor(catalog),
    )
    repair_invalid_once = True
    if settings.prompt_strategy == "baseline":
        prompt_builder = BaselinePromptBuilder(catalog)
    else:
        manifest = _load_split_manifest(settings)
        development_ids = set(manifest["development_ids"])  # type: ignore[arg-type]
        index_ids = retrieval_ids if retrieval_ids is not None else development_ids
        if not index_ids <= development_ids:
            raise ValueError("Retrieval IDs must be a subset of development IDs")
        development_examples = [
            example
            for example in load_validation_examples(settings.data_dir)
            if example.id in index_ids
        ]
        retriever_type = (
            StructureAwareFewShotRetriever
            if settings.prompt_strategy == "retrieved-structured"
            else FewShotRetriever
        )
        retriever = retriever_type(development_examples)
        value_grounder = ValueGrounder.from_sqlite(catalog, database_path)
        if settings.prompt_strategy == "semantic-plan":
            semantic_path = data_artifacts / "semantic_catalog.json"
            plan_path = (
                settings.artifacts_dir / "training" / "gold-query-plans-v1" / "development.jsonl"
            )
            if not semantic_path.exists() or not plan_path.exists():
                raise FileNotFoundError(
                    "semantic-plan requires build-semantic-catalog and "
                    "export-gold-query-plans artifacts"
                )
            semantic_catalog = _load_semantic_catalog(semantic_path, catalog)
            prompt_builder = SemanticPlanPromptBuilder(
                catalog=catalog,
                semantic_catalog=semantic_catalog,
                retriever=retriever,
                value_grounder=value_grounder,
                example_plans=load_converted_query_plans(plan_path),
                top_k=min(settings.few_shot_k, 1),
            )
            response_decoder = QueryPlanResponseDecoder(semantic_catalog)
            postprocessor = None
            repair_invalid_once = False
        else:
            prompt_builder_types = {
                "retrieved": RetrievedPromptBuilder,
                "retrieved-strict": StrictRetrievedPromptBuilder,
                "retrieved-grounded": GroundedRetrievedPromptBuilder,
                "retrieved-structured": StructuredRetrievedPromptBuilder,
                "retrieved-linked": LinkedRetrievedPromptBuilder,
                "retrieved-compact-linked": CompactLinkedRetrievedPromptBuilder,
            }
            prompt_builder_type = prompt_builder_types[settings.prompt_strategy]
            prompt_builder = prompt_builder_type(
                catalog=catalog,
                retriever=retriever,
                value_grounder=value_grounder,
                top_k=settings.few_shot_k,
            )
    return GenerationPipeline(
        backend=create_backend(settings),
        prompt_builder=prompt_builder,
        verifier=verifier,
        cache=ResponseCache(settings.artifacts_dir / "cache"),
        postprocessor=postprocessor,
        schema_repairer=(
            UniqueColumnRepairer(catalog) if settings.prompt_strategy != "semantic-plan" else None
        ),
        response_decoder=response_decoder,
        repair_invalid_once=repair_invalid_once,
        retry_decode_once=(settings.prompt_strategy == "semantic-plan"),
    )


def _oof_partition(
    settings: Settings,
    fold: int,
) -> tuple[list[ValidationExample], set[str]]:
    return _oof_partition_from_paths(settings.data_dir, settings.artifacts_dir, fold)


def _oof_partition_from_paths(
    data_dir: Path,
    artifacts_dir: Path,
    fold: int,
) -> tuple[list[ValidationExample], set[str]]:
    manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    raw_folds = manifest.get("development_folds")
    if not isinstance(raw_folds, list) or not raw_folds:
        raise ValueError("split_manifest.json has no development_folds; run prepare again")
    if not 0 <= fold < len(raw_folds):
        raise ValueError(f"fold must be between 0 and {len(raw_folds) - 1}")
    fold_ids = set(raw_folds[fold])
    development_ids = set(manifest["development_ids"])  # type: ignore[arg-type]
    retrieval_ids = development_ids - fold_ids
    if fold_ids & retrieval_ids or fold_ids | retrieval_ids != development_ids:
        raise AssertionError("OOF evaluation and retrieval partitions are invalid")
    examples = [example for example in load_validation_examples(data_dir) if example.id in fold_ids]
    if {example.id for example in examples} != fold_ids:
        raise ValueError("OOF fold contains unknown validation example IDs")
    return examples, retrieval_ids


def _write_metrics(metrics: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _acceptance_verifier(artifacts_dir: Path) -> SqlVerifier:
    data_artifacts = artifacts_dir / "data"
    return SqlVerifier(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
    )


def _validated_acceptance_cases(
    acceptance_path: Path,
    *,
    acceptance_version: str,
    data_dir: Path,
    artifacts_dir: Path,
) -> tuple[list[ValidationExample], dict[str, object]]:
    cases = load_acceptance_examples(acceptance_path)
    report = validate_acceptance_examples(
        cases,
        verifier=_acceptance_verifier(artifacts_dir),
        official_queries=[example.query for example in load_validation_examples(data_dir)],
        version=acceptance_version,
    )
    return acceptance_sql_examples(cases), report


@app.command("prepare")
def prepare_command(
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    catalog = prepare_competition_data(data_dir=data_dir, artifacts_dir=artifacts_dir)
    typer.echo(
        f"Prepared {len(catalog.tables)} tables and "
        f"{sum(len(table.columns) for table in catalog.tables)} columns."
    )


@app.command("catalog-update")
def catalog_update_command(
    input_path: Annotated[Path, typer.Option()],
    config_path: Annotated[Path, typer.Option()],
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    report_output: Annotated[Path | None, typer.Option()] = None,
    replace: Annotated[bool, typer.Option()] = False,
    dry_run: Annotated[bool, typer.Option()] = False,
) -> None:
    """Add or replace one local product-catalog table from CSV or XLSX."""

    try:
        report = update_catalog(
            input_path=input_path,
            config_path=config_path,
            artifacts_dir=artifacts_dir,
            replace=replace,
            dry_run=dry_run,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    destination = report_output or artifacts_dir / "metrics" / "catalog-update-latest.json"
    report["report_path"] = str(destination)
    try:
        _write_metrics(report, destination)
    except OSError as exc:
        if dry_run:
            raise typer.BadParameter(f"could not write dry-run report: {exc}") from exc
        typer.echo(
            "Catalog update completed, but the requested report path could not be written: "
            f"{exc}. Canonical report: {report.get('canonical_report_path')}",
            err=True,
        )
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not dry_run:
        typer.echo("Catalog updated. Restart the Web Agent to load the new catalog.")


@app.command("validate-customer-service-acceptance")
def validate_customer_service_acceptance_command(
    acceptance_path: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v1.jsonl"
    ),
    acceptance_version: Annotated[str, typer.Option()] = "customer-service-acceptance-v1",
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-acceptance-validation.json"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Validate the frozen, non-training product-consulting acceptance set."""

    _sql_examples, report = _validated_acceptance_cases(
        acceptance_path,
        acceptance_version=acceptance_version,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
    )
    _write_metrics(report, output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    typer.echo(f"Acceptance validation: {output}")


@app.command("evaluate-customer-service-acceptance")
def evaluate_customer_service_acceptance_command(
    checkpoint: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-acceptance-evaluation.json"
    ),
    manifest_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-experiment.json"
    ),
    acceptance_path: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v1.jsonl"
    ),
    acceptance_version: Annotated[str, typer.Option()] = "customer-service-acceptance-v1",
    answerability_contract_path: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_answerability_v2.json"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Evaluate an existing direct-SQL checkpoint against frozen acceptance SQL cases."""

    sql_examples, acceptance_report = _validated_acceptance_cases(
        acceptance_path,
        acceptance_version=acceptance_version,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
    )
    results = load_checkpoint(checkpoint)
    verifier = _acceptance_verifier(artifacts_dir)
    report = {
        "acceptance_dataset": acceptance_report,
        **evaluate_acceptance_sql(
            load_acceptance_examples(acceptance_path),
            results,
            verifier,
            answerability_contract=load_customer_service_answerability_contract(
                answerability_contract_path
            ),
        ),
    }
    _write_metrics(report, output)
    experiment_manifest = build_experiment_manifest(
        acceptance_path=acceptance_path,
        acceptance_version=acceptance_version,
        answerability_contract_path=answerability_contract_path,
        checkpoint_path=checkpoint,
        schema_path=artifacts_dir / "data" / "schema_catalog.json",
        metrics_path=output,
        results=results,
    )
    experiment_manifest["scored_sql_case_ids"] = [example.id for example in sql_examples]
    _write_metrics(experiment_manifest, manifest_output)
    typer.echo(json.dumps(report["acceptance"], ensure_ascii=False, indent=2))
    typer.echo(json.dumps(report["customer_service_answerability"], ensure_ascii=False, indent=2))
    typer.echo(f"Metrics: {output}")
    typer.echo(f"Experiment manifest: {manifest_output}")


@app.command("evaluate-customer-service-agent")
def evaluate_customer_service_agent_command(
    checkpoint: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    manifest_output: Annotated[Path, typer.Option()],
    acceptance_path: Annotated[Path, typer.Option()],
    acceptance_version: Annotated[str, typer.Option()] = "customer-service-acceptance-v2-final",
    answerability_contract_path: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v2_final/hidden.answerability.json"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Replay stored SQL through customer-safe execution; no model call is made."""

    sql_examples, acceptance_report = _validated_acceptance_cases(
        acceptance_path,
        acceptance_version=acceptance_version,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
    )
    examples = load_acceptance_examples(acceptance_path)
    scored_ids = {example.id for example in sql_examples}
    scored_examples = [example for example in examples if example.id in scored_ids]
    results = load_checkpoint(checkpoint)
    verifier = _acceptance_verifier(artifacts_dir)
    sql_report = evaluate_acceptance_sql(
        examples,
        results,
        verifier,
        answerability_contract=load_customer_service_answerability_contract(
            answerability_contract_path
        ),
    )
    data_artifacts = artifacts_dir / "data"
    executor = GroundedSqlExecutor(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        data_artifacts / "competition.sqlite3",
    )
    report = {
        "acceptance_dataset": acceptance_report,
        **sql_report,
        "customer_service_agent": evaluate_grounded_customer_service(
            scored_examples,
            results,
            sql_report["customer_service_answerability"],
            executor,
        ),
    }
    _write_metrics(report, output)
    manifest = build_experiment_manifest(
        acceptance_path=acceptance_path,
        acceptance_version=acceptance_version,
        answerability_contract_path=answerability_contract_path,
        checkpoint_path=checkpoint,
        schema_path=data_artifacts / "schema_catalog.json",
        metrics_path=output,
        results=results,
    )
    manifest.update(
        {
            "agent_executor_version": executor.version,
            "consumed_development_diagnostic": True,
            "scored_sql_case_ids": [example.id for example in sql_examples],
        }
    )
    _write_metrics(manifest, manifest_output)
    typer.echo(json.dumps(report["customer_service_agent"], ensure_ascii=False, indent=2))
    typer.echo(f"Metrics: {output}")
    typer.echo(f"Experiment manifest: {manifest_output}")


@app.command("run-customer-service-acceptance")
def run_customer_service_acceptance_command(
    experiment: str = typer.Option("customer-service-qwen25-base"),
    checkpoint: Annotated[Path | None, typer.Option()] = None,
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-acceptance-evaluation.json"
    ),
    manifest_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/customer-service-experiment.json"
    ),
    acceptance_path: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_acceptance_v1.jsonl"
    ),
    acceptance_version: Annotated[str, typer.Option()] = "customer-service-acceptance-v1",
    answerability_contract_path: Annotated[Path, typer.Option()] = Path(
        "datasets/customer_service_answerability_v2.json"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    prompt_strategy: str = typer.Option("retrieved-compact-linked"),
    max_workers: int = typer.Option(
        4,
        min=1,
        max=16,
        help="Concurrent requests for vLLM continuous batching.",
    ),
    retry_errors: bool = typer.Option(False, help="Retry prior generation errors"),
) -> None:
    """Generate and score the frozen acceptance SQL cases without indexing them."""

    sql_examples, acceptance_report = _validated_acceptance_cases(
        acceptance_path,
        acceptance_version=acceptance_version,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
    )
    settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        prompt_strategy=prompt_strategy,
    )
    checkpoint_path = checkpoint or (
        artifacts_dir / "checkpoints" / f"{experiment}-acceptance.jsonl"
    )
    pipeline = _pipeline(settings)
    checkpoint_store = JsonlCheckpoint(checkpoint_path)
    results = (
        pipeline.run(
            sql_examples,
            checkpoint=checkpoint_store,
            retry_errors=retry_errors,
        )
        if max_workers == 1
        else pipeline.run_concurrent(
            sql_examples,
            checkpoint=checkpoint_store,
            max_workers=max_workers,
            retry_errors=retry_errors,
        )
    )
    report = {
        "acceptance_dataset": acceptance_report,
        **evaluate_acceptance_sql(
            load_acceptance_examples(acceptance_path),
            results,
            _acceptance_verifier(artifacts_dir),
            answerability_contract=load_customer_service_answerability_contract(
                answerability_contract_path
            ),
        ),
    }
    _write_metrics(report, output)
    experiment_manifest = build_experiment_manifest(
        acceptance_path=acceptance_path,
        acceptance_version=acceptance_version,
        answerability_contract_path=answerability_contract_path,
        checkpoint_path=checkpoint_path,
        schema_path=artifacts_dir / "data" / "schema_catalog.json",
        metrics_path=output,
        results=results,
    )
    experiment_manifest.update(
        {
            "experiment": experiment,
            "prompt_strategy": prompt_strategy,
            "max_workers": max_workers,
            "retrieval_source": "official-development-only",
            "scored_sql_case_ids": [example.id for example in sql_examples],
        }
    )
    _write_metrics(experiment_manifest, manifest_output)
    typer.echo(json.dumps(report["acceptance"], ensure_ascii=False, indent=2))
    typer.echo(json.dumps(report["customer_service_answerability"], ensure_ascii=False, indent=2))
    typer.echo(f"Checkpoint: {checkpoint_path}")
    typer.echo(f"Metrics: {output}")
    typer.echo(f"Experiment manifest: {manifest_output}")


@app.command("build-semantic-catalog")
def build_semantic_catalog_command(
    output: Annotated[Path | None, typer.Option()] = None,
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Derive stable semantic IDs and declared JOIN edges from the schema catalog."""

    data_dir = artifacts_dir / "data"
    source = _load_catalog(data_dir / "schema_catalog.json")
    semantic = build_semantic_catalog(source)
    destination = output or data_dir / "semantic_catalog.json"
    write_semantic_catalog(semantic, destination)
    typer.echo(
        json.dumps(
            {
                "version": semantic.version,
                "source_schema_sha256": semantic.source_schema_sha256,
                "tables": len(semantic.tables),
                "columns": sum(len(table.columns) for table in semantic.tables),
                "joins": len(semantic.joins),
                "output": str(destination),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("export-gold-query-plans")
def export_gold_query_plans_command(
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts/training/gold-query-plans-v1"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Convert official Gold SQL into typed plans and publish diagnostics."""

    artifact_data = artifacts_dir / "data"
    source_catalog = _load_catalog(artifact_data / "schema_catalog.json")
    semantic_path = artifact_data / "semantic_catalog.json"
    if semantic_path.exists():
        semantic_catalog = _load_semantic_catalog(semantic_path, source_catalog)
    else:
        semantic_catalog = build_semantic_catalog(source_catalog)
        write_semantic_catalog(semantic_catalog, semantic_path)

    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    development_ids = {str(item) for item in split_manifest["development_ids"]}  # type: ignore[index]
    holdout_ids = {str(item) for item in split_manifest["holdout_ids"]}  # type: ignore[index]
    records, diagnostics = build_gold_plan_records(
        load_validation_examples(data_dir),
        semantic_catalog=semantic_catalog,
        source_catalog=source_catalog,
        database_path=artifact_data / "competition.sqlite3",
        development_ids=development_ids,
        holdout_ids=holdout_ids,
    )
    write_gold_plan_export(records, diagnostics, output_dir)
    typer.echo(
        json.dumps(
            {**diagnostics, "output_dir": str(output_dir)},
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("export-semantic-plan-sft")
def export_semantic_plan_sft_command(
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts/training/semantic-plan-gold-v1"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Export leakage-safe QueryPlan messages using the inference prompt."""

    artifact_data = artifacts_dir / "data"
    source_catalog = _load_catalog(artifact_data / "schema_catalog.json")
    semantic_catalog = _load_semantic_catalog(
        artifact_data / "semantic_catalog.json",
        source_catalog,
    )
    plan_dir = artifacts_dir / "training" / "gold-query-plans-v1"
    development_plans = load_converted_query_plans(plan_dir / "development.jsonl")
    holdout_plans = load_converted_query_plans(plan_dir / "holdout.jsonl")
    all_plans = {**development_plans, **holdout_plans}

    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    development_ids = {str(item) for item in split_manifest["development_ids"]}  # type: ignore[index]
    holdout_ids = {str(item) for item in split_manifest["holdout_ids"]}  # type: ignore[index]
    examples = load_validation_examples(data_dir)
    train_examples = [
        example
        for example in examples
        if example.id in development_ids and example.id in development_plans
    ]
    validation_examples = [
        example for example in examples if example.id in holdout_ids and example.id in holdout_plans
    ]
    prompt_builder = SemanticPlanPromptBuilder(
        catalog=source_catalog,
        semantic_catalog=semantic_catalog,
        retriever=FewShotRetriever(train_examples),
        value_grounder=ValueGrounder.from_sqlite(
            source_catalog, artifact_data / "competition.sqlite3"
        ),
        example_plans=development_plans,
        top_k=1,
    )
    manifest = write_semantic_plan_sft(
        output_dir,
        train_examples=train_examples,
        validation_examples=validation_examples,
        plans=all_plans,
        prompt_builder=prompt_builder,
        semantic_catalog=semantic_catalog,
    )
    validation = validate_semantic_plan_sft(
        output_dir,
        semantic_catalog=semantic_catalog,
        source_catalog=source_catalog,
    )
    typer.echo(
        json.dumps(
            {
                "version": manifest["version"],
                "prompt_version": manifest["prompt_version"],
                **validation,
                "train_sha256": manifest["train"]["sha256"],  # type: ignore[index]
                "validation_sha256": manifest["validation"]["sha256"],  # type: ignore[index]
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("export-semantic-plan-augmented-sft")
def export_semantic_plan_augmented_sft_command(
    output_dir: Annotated[Path, typer.Option()] = Path(
        "artifacts/training/semantic-plan-augmented-v1"
    ),
    synthetic_dir: Annotated[Path, typer.Option()] = Path("artifacts/synthetic/pilot"),
    hard_dir: Annotated[Path, typer.Option()] = Path("artifacts/training/agents-a1-hard"),
    enumerated_dir: Annotated[Path | None, typer.Option()] = None,
    official_paraphrases_per_example: int = typer.Option(3, min=0, max=3),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Migrate reviewed synthetic and hard-error assets to QueryPlan SFT."""

    artifact_data = artifacts_dir / "data"
    source_catalog = _load_catalog(artifact_data / "schema_catalog.json")
    semantic_catalog = _load_semantic_catalog(
        artifact_data / "semantic_catalog.json",
        source_catalog,
    )
    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    development_ids = {
        str(item)
        for item in split_manifest["development_ids"]  # type: ignore[index]
    }
    holdout_ids = {
        str(item)
        for item in split_manifest["holdout_ids"]  # type: ignore[index]
    }
    examples = load_validation_examples(data_dir)
    validate_synthetic_export(
        synthetic_dir,
        catalog=source_catalog,
        database_path=artifact_data / "competition.sqlite3",
        official_examples=examples,
        split_manifest=split_manifest,
    )

    gold_dir = artifacts_dir / "training" / "gold-query-plans-v1"
    development_plans = load_converted_query_plans(gold_dir / "development.jsonl")
    holdout_plans = load_converted_query_plans(gold_dir / "holdout.jsonl")
    corpus = assemble_augmented_plan_corpus(
        examples=examples,
        development_ids=development_ids,
        holdout_ids=holdout_ids,
        development_plans=development_plans,
        holdout_plans=holdout_plans,
        synthetic_records_path=synthetic_dir / "records.jsonl",
        hard_manifest_path=hard_dir / "manifest.json",
        semantic_catalog=semantic_catalog,
        source_catalog=source_catalog,
        database_path=artifact_data / "competition.sqlite3",
        official_paraphrases_per_example=official_paraphrases_per_example,
        enumerated_records_path=(
            enumerated_dir / "records.jsonl" if enumerated_dir is not None else None
        ),
        enumerated_manifest_path=(
            enumerated_dir / "manifest.json" if enumerated_dir is not None else None
        ),
    )
    official_train_examples = [
        example
        for example in examples
        if example.id in development_ids and example.id in development_plans
    ]
    prompt_builder = SemanticPlanPromptBuilder(
        catalog=source_catalog,
        semantic_catalog=semantic_catalog,
        retriever=FewShotRetriever(official_train_examples),
        value_grounder=ValueGrounder.from_sqlite(
            source_catalog, artifact_data / "competition.sqlite3"
        ),
        example_plans=development_plans,
        top_k=1,
    )
    manifest = write_semantic_plan_sft(
        output_dir,
        train_examples=corpus.train_examples,
        validation_examples=corpus.validation_examples,
        plans=corpus.plans,
        prompt_builder=prompt_builder,
        semantic_catalog=semantic_catalog,
        train_sources=corpus.train_sources,
        train_source_ids=corpus.train_source_ids,
        provenance=corpus.provenance,
    )
    validation = validate_semantic_plan_sft(
        output_dir,
        semantic_catalog=semantic_catalog,
        source_catalog=source_catalog,
    )
    typer.echo(
        json.dumps(
            {
                **validation,
                "source_counts": manifest["train"].get("source_counts", {}),  # type: ignore[union-attr]
                "excluded_unsupported_hard_ids": corpus.provenance["excluded_unsupported_hard_ids"],
                "train_sha256": manifest["train"]["sha256"],  # type: ignore[index]
                "validation_sha256": manifest["validation"]["sha256"],  # type: ignore[index]
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("merge-semantic-plan-shards")
def merge_semantic_plan_shards_command(
    shards: Annotated[list[Path] | None, typer.Option("--shard")] = None,
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts/synthetic/semantic-plan-merged"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Merge review-passed synthetic shards with global QueryPlan dedup."""

    if not shards:
        raise typer.BadParameter("at least one --shard is required")
    source_catalog = _load_catalog(artifacts_dir / "data" / "schema_catalog.json")
    semantic_catalog = _load_semantic_catalog(
        artifacts_dir / "data" / "semantic_catalog.json",
        source_catalog,
    )
    manifest = merge_synthetic_plan_shards(shards, output_dir, semantic_catalog=semantic_catalog)
    typer.echo(json.dumps(manifest, ensure_ascii=False, indent=2))


@app.command("export-sft-data")
def export_sft_data_command(
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts/training"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Export leakage-safe linked-prompt train/validation message JSONL files."""

    settings = Settings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    manifest = _load_split_manifest(settings)
    development_ids = set(manifest["development_ids"])  # type: ignore[arg-type]
    holdout_ids = set(manifest["holdout_ids"])  # type: ignore[arg-type]
    if development_ids & holdout_ids:
        raise AssertionError("Training and validation IDs overlap")
    examples = load_validation_examples(data_dir)
    train_examples = [example for example in examples if example.id in development_ids]
    validation_examples = [example for example in examples if example.id in holdout_ids]
    all_ids = {example.id for example in examples}
    train_ids = {example.id for example in train_examples}
    validation_ids = {example.id for example in validation_examples}
    if train_ids != development_ids or validation_ids != holdout_ids:
        raise ValueError("Split manifest contains missing or unknown validation IDs")
    if train_ids | validation_ids != all_ids:
        raise ValueError("Split manifest does not cover every validation example exactly once")
    catalog = _load_catalog(artifacts_dir / "data" / "schema_catalog.json")
    builder = CompactLinkedRetrievedPromptBuilder(
        catalog=catalog,
        retriever=FewShotRetriever(train_examples),
        value_grounder=ValueGrounder.from_sqlite(
            catalog, artifacts_dir / "data" / "competition.sqlite3"
        ),
        top_k=settings.few_shot_k,
    )
    train_summary = write_sft_records(output_dir / "train.jsonl", train_examples, builder)
    validation_summary = write_sft_records(
        output_dir / "validation.jsonl", validation_examples, builder
    )
    export_manifest = {
        "prompt_version": builder.version,
        "label_source": "official_validation_gold_sql",
        "retrieval_index": "development_split_only",
        "train": train_summary,
        "validation": validation_summary,
        "overlap": sorted(development_ids & holdout_ids),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(export_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    validate_sft_export(output_dir)
    typer.echo(
        f"Exported {len(train_examples)} train and {len(validation_examples)} "
        f"validation records to {output_dir}"
    )


@app.command("validate-sft-data")
def validate_sft_data_command(
    input_dir: Annotated[Path, typer.Option()] = Path("artifacts/training"),
) -> None:
    """Validate SFT JSONL structure, SQL labels, split isolation, and hashes."""

    summary = validate_sft_export(input_dir)
    typer.echo(
        f"Validated {summary['total']} records: {summary['train']} train and "
        f"{summary['validation']} validation."
    )


@app.command("build-qwen25-v5-sft")
def build_qwen25_v5_sft_command(
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts/training/qwen25-compact-v5"),
    official_dir: Annotated[Path, typer.Option()] = Path(
        "artifacts/training/qwen25-official-compact-v3"
    ),
    synthetic_dir: Annotated[Path, typer.Option()] = Path("artifacts/synthetic/qwen25-compact-v3"),
    enumerated_dir: Annotated[Path, typer.Option()] = Path(
        "artifacts/synthetic/semantic-plan-enumerated-v1"
    ),
    excluded_hard_dir: Annotated[Path, typer.Option()] = Path(
        "artifacts/training/customer-service-hard-v4"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    per_template: int = typer.Option(72, min=1, max=200),
    seed: int = typer.Option(20260815),
) -> None:
    """Build the final balanced direct-SQL corpus without v4 hard replay."""

    data_artifacts = artifacts_dir / "data"
    catalog = _load_catalog(data_artifacts / "schema_catalog.json")
    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    development_ids = set(split_manifest["development_ids"])  # type: ignore[arg-type]
    development_examples = [
        example for example in load_validation_examples(data_dir) if example.id in development_ids
    ]
    builder = CompactLinkedRetrievedPromptBuilder(
        catalog=catalog,
        retriever=FewShotRetriever(development_examples),
        value_grounder=ValueGrounder.from_sqlite(catalog, data_artifacts / "competition.sqlite3"),
        top_k=2,
    )
    manifest = build_qwen25_v5_sft(
        official_dir=official_dir,
        synthetic_dir=synthetic_dir,
        enumerated_dir=enumerated_dir,
        excluded_hard_dir=excluded_hard_dir,
        output_dir=output_dir,
        prompt_builder=builder,
        catalog=catalog,
        database_path=data_artifacts / "competition.sqlite3",
        per_template=per_template,
        seed=seed,
    )
    typer.echo(
        json.dumps(
            {
                "version": manifest["version"],
                "train": manifest["train"]["count"],
                "validation": manifest["validation"]["count"],
                "source_counts": manifest["source_counts"],
                "template_counts": manifest["selection"]["template_counts"],
                "hard_replay_included": manifest["guards"]["hard_replay_included"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("retrieval-diagnostics")
def retrieval_diagnostics_command(
    source: str = typer.Option("holdout", help="holdout or oof"),
    fold: int = typer.Option(0, min=0),
    top_k: int = typer.Option(4, min=1, max=20),
    retriever: str = typer.Option("bm25", help="bm25 or structured"),
    output: Annotated[Path, typer.Option()] = Path("artifacts/metrics/retrieval-diagnostics.json"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Measure leakage-safe lexical coverage without calling a model API."""

    examples = load_validation_examples(data_dir)
    manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    if source == "holdout":
        evaluation_ids = set(manifest["holdout_ids"])  # type: ignore[arg-type]
        index_ids = set(manifest["development_ids"])  # type: ignore[arg-type]
        all_ids = {example.id for example in examples}
        if evaluation_ids & index_ids or evaluation_ids | index_ids != all_ids:
            raise ValueError("holdout and development diagnostics partitions are invalid")
        evaluation_examples = diagnostics_index_ids(examples, evaluation_ids)
    elif source == "oof":
        evaluation_examples, index_ids = _oof_partition_from_paths(data_dir, artifacts_dir, fold)
    else:
        raise typer.BadParameter("source must be holdout or oof")
    index_examples = diagnostics_index_ids(examples, index_ids)
    retriever_types = {
        "bm25": FewShotRetriever,
        "structured": StructureAwareFewShotRetriever,
    }
    if retriever not in retriever_types:
        raise typer.BadParameter("retriever must be bm25 or structured")
    report = diagnose_example_retrieval(
        evaluation_examples,
        index_examples,
        retriever_types[retriever](index_examples),
        top_k=top_k,
    )
    report["source"] = source
    report["fold"] = fold if source == "oof" else None
    report["retriever"] = retriever
    _write_metrics(report, output)
    typer.echo(json.dumps(report["retrieval"], ensure_ascii=False, indent=2))
    typer.echo(json.dumps(report["proxy_recall"], ensure_ascii=False, indent=2))
    typer.echo(f"Diagnostics: {output}")


@app.command("token-stats")
def token_stats_command(
    input_path: Annotated[Path, typer.Option()] = Path("artifacts/training/train.jsonl"),
    tokenizer_name: str = typer.Option("Qwen/Qwen3-14B"),
    revision: str = typer.Option(QWEN3_TOKENIZER_REVISION),
    tokenizer_path: Annotated[str, typer.Option()] = "",
    output: Annotated[Path, typer.Option()] = Path("artifacts/training/token-stats.json"),
) -> None:
    """Measure SFT lengths with the exact target chat template; no model is loaded."""

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise typer.BadParameter(
            'Install the tokenizer runtime with: pip install -e ".[tokenizer]"'
        ) from exc
    tokenizer_source = Path(tokenizer_path) if tokenizer_path else tokenizer_name
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        revision=None if tokenizer_path else revision,
    )
    records = read_message_jsonl(input_path)
    summary = summarize_lengths(
        measure_message_lengths(
            records,
            tokenizer,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    report = {
        "input_path": str(input_path),
        "input_sha256": sha256(input_path.read_bytes()).hexdigest(),
        "tokenizer": str(tokenizer_source),
        "revision": revision,
        "enable_thinking": False,
        "lengths": summary,
    }
    _write_metrics(report, output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    typer.echo(f"Token stats: {output}")


@app.command("r2-merge-data")
def r2_merge_data_command(
    official_dir: Annotated[Path, typer.Option()] = Path("artifacts/training/agents-a1-compact"),
    synthetic_dir: Annotated[Path, typer.Option()] = Path("artifacts/synthetic/pilot"),
    hard_dir: Annotated[Path | None, typer.Option()] = None,
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts/training/r2-merged"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Release a leakage-safe official+reviewed synthetic R2 train set."""

    validate_sft_export(official_dir)
    official_manifest = json.loads((official_dir / "manifest.json").read_text(encoding="utf-8"))
    synthetic_manifest = json.loads((synthetic_dir / "manifest.json").read_text(encoding="utf-8"))
    official_prompt_version = official_manifest.get("prompt_version")
    if official_prompt_version is None:
        sources = official_manifest.get("sources", [])
        if sources:
            official_prompt_version = sources[0].get("prompt_version")
    synthetic_prompt_version = synthetic_manifest.get("prompt_version")
    if (
        official_prompt_version
        and synthetic_prompt_version
        and official_prompt_version != synthetic_prompt_version
    ):
        raise R2TrainingError(
            "prompt_version mismatch: official="
            f"{official_prompt_version}, synthetic={synthetic_prompt_version}; "
            "use the compact official export"
        )
    if hard_dir is not None and hard_dir.exists():
        hard_manifest = json.loads((hard_dir / "manifest.json").read_text(encoding="utf-8"))
        hard_prompt_version = hard_manifest.get("prompt_version")
        if (
            hard_prompt_version
            and official_prompt_version
            and hard_prompt_version != official_prompt_version
        ):
            raise R2TrainingError(
                "prompt_version mismatch: hard="
                f"{hard_prompt_version}, official={official_prompt_version}"
            )
    catalog = _load_catalog(artifacts_dir / "data" / "schema_catalog.json")
    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    official_examples = load_validation_examples(data_dir)
    review_report = validate_synthetic_export(
        synthetic_dir,
        catalog=catalog,
        database_path=artifacts_dir / "data" / "competition.sqlite3",
        official_examples=official_examples,
        split_manifest=split_manifest,
    )
    if int(review_report.get("review_pending", 0)) != 0:
        raise R2TrainingError("synthetic review still has pending rows")
    manifest = merge_sft_data(official_dir, synthetic_dir, output_dir, hard_dir=hard_dir)
    validate_sft_export(output_dir)
    typer.echo(
        f"Merged {manifest['train']['count']} train and "
        f"{manifest['validation']['count']} holdout records to {output_dir}"
    )


@app.command("r2-preflight")
def r2_preflight_command(
    config_path: Annotated[Path, typer.Option("--config")] = Path(
        "configs/qwen3-14b-qlora-a10.json"
    ),
    train_path: Annotated[Path, typer.Option()] = Path("artifacts/training/r2-merged/train.jsonl"),
    output: Annotated[Path, typer.Option()] = Path("artifacts/metrics/r2-preflight.json"),
    model_path: Annotated[str, typer.Option()] = "",
) -> None:
    """Run one 4-bit QLoRA forward/backward pass and abort on incompatibility."""

    try:
        config = QLoRAConfig.from_json(config_path)
        report = run_qlora_preflight(
            config,
            train_path,
            report_path=output,
            model_path=Path(model_path) if model_path else None,
        )
    except (OSError, R2TrainingError, json.JSONDecodeError) as exc:
        typer.echo(f"R2 preflight failed before execution: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise typer.Exit(code=2)


@app.command("r2-train")
def r2_train_command(
    config_path: Annotated[Path, typer.Option("--config")] = Path(
        "configs/qwen3-14b-qlora-a10.json"
    ),
    train_path: Annotated[Path, typer.Option()] = Path("artifacts/training/r2-merged/train.jsonl"),
    validation_path: Annotated[Path, typer.Option()] = Path(
        "artifacts/training/r2-merged/validation.jsonl"
    ),
    preflight_report: Annotated[Path, typer.Option()] = Path("artifacts/metrics/r2-preflight.json"),
    model_path: Annotated[str, typer.Option()] = "",
) -> None:
    """Run controlled SFT only after a passing R2 preflight report."""

    try:
        config = QLoRAConfig.from_json(config_path)
        report = run_qlora_training(
            config,
            train_path,
            validation_path,
            preflight_report=preflight_report,
            model_path=Path(model_path) if model_path else None,
        )
    except (OSError, R2TrainingError, json.JSONDecodeError) as exc:
        typer.echo(f"R2 training aborted: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2, default=str))


@app.command("r2-predict")
def r2_predict_command(
    config_path: Annotated[Path, typer.Option("--config")] = Path(
        "configs/qwen3-14b-qlora-a10.json"
    ),
    adapter_path: Annotated[Path, typer.Option("--adapter")] = Path("artifacts/checkpoints/r2"),
    validation_path: Annotated[Path, typer.Option()] = Path(
        "artifacts/training/r2-merged/validation.jsonl"
    ),
    output: Annotated[Path, typer.Option()] = Path("artifacts/checkpoints/r2-predictions.jsonl"),
    metrics_output: Annotated[Path, typer.Option()] = Path("artifacts/metrics/r2-predictions.json"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    max_new_tokens: int = typer.Option(128, min=1, max=2048),
    force_select_start: bool = typer.Option(
        False,
        help=(
            "Force the first generated token to SELECT; use only after the R2 "
            "probe confirms it helps."
        ),
    ),
    retry_truncated: bool = typer.Option(
        True,
        "--retry-truncated/--no-retry-truncated",
        help="Retry rows that consume the output limit with the retry budget.",
    ),
    retry_max_new_tokens: int = typer.Option(192, min=1, max=2048),
    response_format: str = typer.Option("sql", help="Model output contract: sql or query-plan."),
    model_path: Annotated[str, typer.Option()] = "",
    base_model: bool = typer.Option(
        False,
        "--base-model",
        help="Run the unmodified base model without loading a PEFT adapter.",
    ),
) -> None:
    """Generate and evaluate the fixed R2 holdout with base or PEFT adapter."""

    config = QLoRAConfig.from_json(config_path)
    if response_format not in {"sql", "query-plan"}:
        raise typer.BadParameter("response-format must be sql or query-plan")
    if response_format == "query-plan" and force_select_start:
        raise typer.BadParameter("force-select-start is incompatible with query-plan")
    record_ids = set(load_sft_record_ids(validation_path))
    examples = [
        example for example in load_validation_examples(data_dir) if example.id in record_ids
    ]
    if {example.id for example in examples} != record_ids:
        raise typer.BadParameter(
            "validation JSONL IDs do not match the official validation examples"
        )
    data_artifacts = artifacts_dir / "data"
    verifier = SqlVerifier(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
    )
    response_decoder = None
    if response_format == "query-plan":
        semantic_path = data_artifacts / "semantic_catalog.json"
        if not semantic_path.exists():
            raise typer.BadParameter("query-plan format requires semantic_catalog.json")
        response_decoder = QueryPlanResponseDecoder(
            _load_semantic_catalog(
                semantic_path,
                _load_catalog(data_artifacts / "schema_catalog.json"),
            )
        ).decode
    summary = predict_r2_adapter(
        config=config,
        adapter_path=None if base_model else adapter_path,
        validation_path=validation_path,
        examples=examples,
        verifier=verifier,
        output_path=output,
        max_new_tokens=max_new_tokens,
        force_select_start=force_select_start,
        model_path=Path(model_path) if model_path else None,
        retry_truncated=retry_truncated,
        retry_max_new_tokens=retry_max_new_tokens,
        response_decoder=response_decoder,
        response_decoder_version=(
            "query-plan-response-v1" if response_format == "query-plan" else "sql-text-v1"
        ),
    )
    metrics = evaluate_results(examples, load_checkpoint(output), verifier)
    _write_metrics(metrics, metrics_output)
    typer.echo(
        json.dumps(
            {**summary, "official_score": metrics["official_score"]},
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("r2-test-predict")
def r2_test_predict_command(
    config_path: Annotated[Path, typer.Option("--config")] = Path(
        "configs/qwen3-14b-qlora-a10.json"
    ),
    adapter_path: Annotated[Path, typer.Option("--adapter")] = Path("artifacts/checkpoints/r2"),
    output: Annotated[Path, typer.Option()] = Path("artifacts/checkpoints/r2-14b-test.jsonl"),
    prompts_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/training/r2-test-prompts.jsonl"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    max_new_tokens: int = typer.Option(160, min=1, max=2048),
    force_select_start: bool = typer.Option(
        True,
        help="Force the first generated token to SELECT.",
    ),
    auto_repair: bool = typer.Option(
        True,
        "--auto-repair/--no-auto-repair",
        help="Execute-revalidate and apply audited deterministic test repairs.",
    ),
    retry_truncated: bool = typer.Option(
        True,
        "--retry-truncated/--no-retry-truncated",
        help="Retry rows that consume the output limit with the retry budget.",
    ),
    retry_max_new_tokens: int = typer.Option(192, min=1, max=2048),
    response_format: str = typer.Option("sql", help="Model output contract: sql or query-plan."),
    model_path: Annotated[str, typer.Option()] = "",
) -> None:
    """Generate SQL for all official test questions with the selected R2 adapter."""

    if response_format not in {"sql", "query-plan"}:
        raise typer.BadParameter("response-format must be sql or query-plan")
    if response_format == "query-plan" and force_select_start:
        raise typer.BadParameter("force-select-start is incompatible with query-plan")
    if response_format == "query-plan" and auto_repair:
        raise typer.BadParameter("auto-repair is incompatible with query-plan")

    catalog = _load_catalog(artifacts_dir / "data" / "schema_catalog.json")
    database_path = artifacts_dir / "data" / "competition.sqlite3"
    verifier = SqlVerifier(catalog, database_path=database_path)
    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    development_ids = set(split_manifest["development_ids"])  # type: ignore[arg-type]
    validation_examples = load_validation_examples(data_dir)
    development_examples = [
        example for example in validation_examples if example.id in development_ids
    ]
    if len(development_examples) != len(development_ids):
        raise ValueError("split manifest contains unknown development example IDs")

    # Test prompts must use only the frozen development retrieval index, exactly
    # as the held-out R2 validation prompts do.  The empty assistant message is
    # only a structural placeholder; inference consumes system + user messages.
    retriever = FewShotRetriever(development_examples)
    value_grounder = ValueGrounder.from_sqlite(catalog, database_path)
    response_decoder = None
    if response_format == "query-plan":
        semantic_path = artifacts_dir / "data" / "semantic_catalog.json"
        plan_path = artifacts_dir / "training" / "gold-query-plans-v1" / "development.jsonl"
        if not semantic_path.exists() or not plan_path.exists():
            raise typer.BadParameter(
                "query-plan format requires semantic_catalog.json and "
                "gold-query-plans-v1/development.jsonl"
            )
        semantic_catalog = _load_semantic_catalog(semantic_path, catalog)
        builder = SemanticPlanPromptBuilder(
            catalog=catalog,
            semantic_catalog=semantic_catalog,
            retriever=retriever,
            value_grounder=value_grounder,
            example_plans=load_converted_query_plans(plan_path),
            top_k=1,
        )
        response_decoder = QueryPlanResponseDecoder(semantic_catalog).decode
    else:
        builder = LinkedRetrievedPromptBuilder(
            catalog=catalog,
            retriever=retriever,
            value_grounder=value_grounder,
            top_k=4,
        )
    questions = load_test_questions(data_dir)
    prompt_records: list[dict[str, object]] = []
    fake_examples: list[ValidationExample] = []
    for question in questions:
        system, user = builder.build(question.query)
        prompt_records.append(
            {
                "id": question.id,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": ""},
                ],
            }
        )
        fake_examples.append(
            ValidationExample(
                id=question.id,
                query=question.query,
                sql="SELECT 1",
                table="",
                type=0,
                used=0,
            )
        )
    prompts_output.parent.mkdir(parents=True, exist_ok=True)
    prompts_output.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in prompt_records
        ),
        encoding="utf-8",
        newline="\n",
    )
    summary = predict_r2_adapter(
        config=QLoRAConfig.from_json(config_path),
        adapter_path=adapter_path,
        validation_path=prompts_output,
        examples=fake_examples,
        verifier=verifier,
        output_path=output,
        max_new_tokens=max_new_tokens,
        force_select_start=force_select_start,
        model_path=Path(model_path) if model_path else None,
        postprocess_sql=repair_r2_sql if response_format == "sql" else None,
        execute_validation=True,
        retry_truncated=retry_truncated,
        retry_max_new_tokens=retry_max_new_tokens,
        response_decoder=response_decoder,
        response_decoder_version=(
            "query-plan-response-v1" if response_format == "query-plan" else "sql-text-v1"
        ),
    )
    repair_summary = None
    if auto_repair:
        repaired, repair_summary = repair_r2_test_results(load_checkpoint(output), verifier)
        JsonlCheckpoint.write_results(output, repaired)
        summary = {
            **summary,
            "valid_sql": repair_summary.final_valid_sql,
            "invalid_sql": repair_summary.final_invalid_sql,
            "auto_repair": {
                "changed_rows": repair_summary.changed_rows,
                "failures": list(repair_summary.failures),
            },
        }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    if repair_summary is not None and repair_summary.failures:
        raise typer.Exit(code=2)


@app.command("r2-test-repair")
def r2_test_repair_command(
    checkpoint: Path,
    prompts_path: Annotated[Path, typer.Option("--prompts")],
    config_path: Annotated[Path, typer.Option("--config")] = Path(
        "configs/qwen3-14b-qlora-a10.json"
    ),
    adapter_path: Annotated[Path, typer.Option("--adapter")] = Path("artifacts/checkpoints/r2"),
    output: Annotated[Path, typer.Option()] = Path(
        "artifacts/checkpoints/r2-14b-test-repaired.jsonl"
    ),
    repair_prompts_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/training/r2-test-repair-prompts.jsonl"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    max_new_tokens: int = typer.Option(192, min=1, max=2048),
    force_select_start: bool = typer.Option(
        True,
        help="Force the first generated token to SELECT.",
    ),
    model_path: Annotated[str, typer.Option()] = "",
) -> None:
    """Retry only invalid test rows using the local R2 adapter."""

    catalog = _load_catalog(artifacts_dir / "data" / "schema_catalog.json")
    database_path = artifacts_dir / "data" / "competition.sqlite3"
    verifier = SqlVerifier(catalog, database_path=database_path)
    questions = {question.id: question for question in load_test_questions(data_dir)}
    current_results, deterministic_summary = repair_r2_test_results(
        load_checkpoint(checkpoint), verifier
    )
    current = {result.id: result for result in current_results}
    invalid = [result for result in current.values() if not result.validation.valid]
    if not invalid:
        JsonlCheckpoint.write_results(output, list(current.values()))
        typer.echo(
            json.dumps(
                {
                    "input_count": len(current),
                    "deterministic_repairs": deterministic_summary.changed_rows,
                    "model_retries": 0,
                    "final_valid_sql": len(current),
                    "final_invalid_sql": 0,
                    "output": str(output),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    prompt_records = {
        str(record["id"]): record
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for record in [json.loads(line)]
    }
    repair_records: list[dict[str, object]] = []
    fake_examples: list[ValidationExample] = []
    for previous in invalid:
        question = questions.get(previous.id)
        original = prompt_records.get(previous.id)
        if question is None or original is None:
            raise ValueError(f"Missing test question or prompt for id {previous.id}")
        messages = original.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"Invalid prompt record for id {previous.id}")
        system = str(messages[0].get("content", ""))
        user = str(messages[1].get("content", ""))
        previous_sql = previous.predicted_sql or "(empty)"
        error_text = "; ".join(previous.validation.errors) or (
            previous.generation_error or "generation failed"
        )
        repair_records.append(
            {
                "id": previous.id,
                "messages": [
                    {
                        "role": "system",
                        "content": system + "\n\nRepair the previous SQL using the supplied DDL. "
                        "Output exactly one complete SQLite SELECT statement.",
                    },
                    {
                        "role": "user",
                        "content": user
                        + f"\n\nPrevious SQL:\n{previous_sql}\n"
                        + f"Validation errors:\n{error_text}\n"
                        + "Output only the corrected SQL statement.",
                    },
                    {"role": "assistant", "content": ""},
                ],
            }
        )
        fake_examples.append(
            ValidationExample(
                id=question.id,
                query=question.query,
                sql="SELECT 1",
                table="",
                type=0,
                used=0,
            )
        )

    repair_prompts_output.parent.mkdir(parents=True, exist_ok=True)
    repair_prompts_output.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in repair_records
        ),
        encoding="utf-8",
        newline="\n",
    )
    repair_output = output.with_suffix(output.suffix + ".repair.jsonl")
    predict_r2_adapter(
        config=QLoRAConfig.from_json(config_path),
        adapter_path=adapter_path,
        validation_path=repair_prompts_output,
        examples=fake_examples,
        verifier=verifier,
        output_path=repair_output,
        max_new_tokens=max_new_tokens,
        force_select_start=force_select_start,
        model_path=Path(model_path) if model_path else None,
        postprocess_sql=repair_r2_sql,
        execute_validation=True,
    )
    repaired = {result.id: result for result in load_checkpoint(repair_output)}
    merged = dict(current)
    for identifier, result in repaired.items():
        if result.validation.valid or not merged[identifier].validation.valid:
            merged[identifier] = result
    final_results, final_summary = repair_r2_test_results(list(merged.values()), verifier)
    final_results.sort(key=lambda result: int(result.id) if result.id.isdigit() else result.id)
    JsonlCheckpoint.write_results(output, final_results)
    typer.echo(
        json.dumps(
            {
                "input_count": len(current),
                "initial_invalid": len(invalid),
                "repaired_rows": len(repaired),
                "deterministic_repairs": (
                    deterministic_summary.changed_rows + final_summary.changed_rows
                ),
                "final_valid_sql": final_summary.final_valid_sql,
                "final_invalid_sql": final_summary.final_invalid_sql,
                "failures": list(final_summary.failures),
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if final_summary.failures:
        raise typer.Exit(code=2)


@app.command("enumerate-semantic-plans")
def enumerate_semantic_plans_command(
    count: int = typer.Option(2500, min=12, max=10000),
    review_count: int = typer.Option(120, min=0),
    max_holdout_similarity: float = typer.Option(0.86, min=0.0, max=1.0),
    output_dir: Annotated[Path, typer.Option()] = Path(
        "artifacts/synthetic/semantic-plan-enumerated-v1"
    ),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Enumerate verified non-empty QueryPlans without model calls."""

    if review_count > count:
        raise typer.BadParameter("review-count cannot exceed count")
    data_artifacts = artifacts_dir / "data"
    schema_path = data_artifacts / "schema_catalog.json"
    semantic_path = data_artifacts / "semantic_catalog.json"
    database_path = data_artifacts / "competition.sqlite3"
    split_manifest_path = data_artifacts / "split_manifest.json"
    catalog = _load_catalog(schema_path)
    semantic_catalog = _load_semantic_catalog(semantic_path, catalog)
    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    examples = load_validation_examples(data_dir)
    development_ids = set(split_manifest["development_ids"])  # type: ignore[arg-type]
    holdout_ids = set(split_manifest["holdout_ids"])  # type: ignore[arg-type]
    all_ids = {example.id for example in examples}
    if development_ids & holdout_ids or development_ids | holdout_ids != all_ids:
        raise ValueError("plan enumeration requires a valid frozen 160/40 split")
    holdout_questions = {
        example.id: example.query for example in examples if example.id in holdout_ids
    }
    plan_dir = artifacts_dir / "training" / "gold-query-plans-v1"
    blocked_plan_fingerprints = load_blocked_plan_fingerprints(
        load_converted_query_plans(plan_dir / "development.jsonl"),
        load_converted_query_plans(plan_dir / "holdout.jsonl"),
    )
    pilot_records_path = artifacts_dir / "synthetic" / "pilot" / "records.jsonl"
    if pilot_records_path.exists():
        converter = GoldSqlToQueryPlanConverter(semantic_catalog)
        pilot_plans = {}
        for line in pilot_records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                pilot_plans[str(row["synthetic_id"])] = converter.convert(row["sql"])
        blocked_plan_fingerprints.update(load_blocked_plan_fingerprints(pilot_plans))
    official_question_fingerprints = {question_fingerprint(example.query) for example in examples}
    enumerator = DeterministicPlanEnumerator(
        source_catalog=catalog,
        semantic_catalog=semantic_catalog,
        database_path=database_path,
        blocked_plan_fingerprints=blocked_plan_fingerprints,
        official_question_fingerprints=official_question_fingerprints,
        holdout_questions=holdout_questions,
        max_holdout_similarity=max_holdout_similarity,
    )
    summary = enumerator.generate(count)
    manifest = write_plan_enumeration(
        output_dir,
        summary=summary,
        source_schema_path=schema_path,
        database_path=database_path,
        split_manifest_path=split_manifest_path,
        blocked_plan_fingerprints=blocked_plan_fingerprints,
        review_count=review_count,
    )
    validate_plan_enumeration(
        output_dir,
        source_catalog=catalog,
        semantic_catalog=semantic_catalog,
        database_path=database_path,
        blocked_plan_fingerprints=blocked_plan_fingerprints,
        official_question_fingerprints=official_question_fingerprints,
        holdout_questions=holdout_questions,
    )
    typer.echo(
        json.dumps(
            {
                "count": manifest["count"],
                "attempted": manifest["attempted"],
                "rejected": manifest["rejected"],
                "template_counts": manifest["template_counts"],
                "checks": manifest["checks"],
                "release": manifest["release"],
                "output": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("finalize-semantic-plan-enumeration-review")
def finalize_semantic_plan_enumeration_review_command(
    input_dir: Annotated[Path, typer.Option()] = Path(
        "artifacts/synthetic/semantic-plan-enumerated-v1"
    ),
) -> None:
    """Finalize the edited review sample and refresh the release gate."""

    release = finalize_plan_enumeration_review(input_dir)
    typer.echo(json.dumps(release, ensure_ascii=False, indent=2))


@app.command("generate-synthetic-pilot")
def generate_synthetic_pilot_command(
    count: int = typer.Option(240, min=12, max=5000),
    seed: int = typer.Option(20260806, min=0),
    review_count: int = typer.Option(100, min=0),
    max_holdout_similarity: float = typer.Option(0.86, min=0.0, max=1.0),
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts/synthetic/pilot"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    block_existing_plans: bool = typer.Option(
        False,
        help="Reject plans already present in official Gold or the reviewed pilot.",
    ),
) -> None:
    """Generate a deterministic, verified and leakage-audited synthetic pilot."""

    if review_count > count:
        raise typer.BadParameter("review-count cannot exceed count")
    data_artifacts = artifacts_dir / "data"
    schema_path = data_artifacts / "schema_catalog.json"
    database_path = data_artifacts / "competition.sqlite3"
    split_manifest_path = data_artifacts / "split_manifest.json"
    catalog = _load_catalog(schema_path)
    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    examples = load_validation_examples(data_dir)
    development_ids = set(split_manifest["development_ids"])  # type: ignore[arg-type]
    holdout_ids = set(split_manifest["holdout_ids"])  # type: ignore[arg-type]
    all_ids = {example.id for example in examples}
    if development_ids & holdout_ids or development_ids | holdout_ids != all_ids:
        raise ValueError("synthetic generation requires a valid frozen 160/40 split")
    development_examples = [example for example in examples if example.id in development_ids]
    holdout_questions = {
        example.id: example.query for example in examples if example.id in holdout_ids
    }
    verifier = SqlVerifier(catalog, database_path=database_path)
    blocked_plan_fingerprints: set[str] = set()
    if block_existing_plans:
        semantic_path = data_artifacts / "semantic_catalog.json"
        if not semantic_path.exists():
            raise ValueError("build semantic_catalog.json before blocking plans")
        plan_dir = artifacts_dir / "training" / "gold-query-plans-v1"
        blocked_plan_fingerprints = load_blocked_plan_fingerprints(
            load_converted_query_plans(plan_dir / "development.jsonl"),
            load_converted_query_plans(plan_dir / "holdout.jsonl"),
        )
        reviewed_path = artifacts_dir / "synthetic" / "pilot" / "records.jsonl"
        if (
            reviewed_path.exists()
            and reviewed_path.resolve() != (output_dir / "records.jsonl").resolve()
        ):
            converter = GoldSqlToQueryPlanConverter(
                _load_semantic_catalog(semantic_path, catalog)
            )
            for line in reviewed_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    blocked_plan_fingerprints.update(
                        load_blocked_plan_fingerprints(
                            {str(row["synthetic_id"]): converter.convert(row["sql"])}
                        )
                    )
    sampler = SyntheticSampler(
        catalog=catalog,
        database_path=database_path,
        verifier=verifier,
        official_questions=[example.query for example in examples],
        holdout_questions=holdout_questions,
        seed=seed,
        max_holdout_similarity=max_holdout_similarity,
        blocked_plan_fingerprints=blocked_plan_fingerprints,
    )
    summary = sampler.generate(count)
    prompt_builder = CompactLinkedRetrievedPromptBuilder(
        catalog=catalog,
        retriever=FewShotRetriever(development_examples),
        value_grounder=ValueGrounder.from_sqlite(catalog, database_path),
        top_k=4,
    )
    manifest = write_synthetic_export(
        output_dir,
        summary=summary,
        prompt_builder=prompt_builder,
        schema_path=schema_path,
        database_path=database_path,
        split_manifest_path=split_manifest_path,
        review_count=review_count,
        max_holdout_similarity=max_holdout_similarity,
    )
    validation = validate_synthetic_export(
        output_dir,
        catalog=catalog,
        database_path=database_path,
        official_examples=examples,
        split_manifest=split_manifest,
    )
    typer.echo(
        json.dumps(
            {
                "count": manifest["count"],
                "attempts": manifest["attempts"],
                "rejected": manifest["rejected"],
                "template_counts": manifest["template_counts"],
                "validation": validation,
                "human_review": manifest["human_review"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    typer.echo(f"Synthetic pilot: {output_dir}")


@app.command("validate-synthetic-pilot")
def validate_synthetic_pilot_command(
    input_dir: Annotated[Path, typer.Option()] = Path("artifacts/synthetic/pilot"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Revalidate synthetic hashes, SQL, deduplication and holdout isolation."""

    data_artifacts = artifacts_dir / "data"
    validation = validate_synthetic_export(
        input_dir,
        catalog=_load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
        official_examples=load_validation_examples(data_dir),
        split_manifest=_load_split_manifest_from_artifacts(artifacts_dir),
    )
    typer.echo(json.dumps(validation, ensure_ascii=False, indent=2))


@app.command("rebuild-synthetic-sft")
def rebuild_synthetic_sft_command(
    input_dir: Annotated[Path, typer.Option()] = Path("artifacts/synthetic/pilot"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Rebuild audited synthetic messages with the compact linked prompt."""

    data_artifacts = artifacts_dir / "data"
    catalog = _load_catalog(data_artifacts / "schema_catalog.json")
    split_manifest = _load_split_manifest_from_artifacts(artifacts_dir)
    development_ids = set(split_manifest["development_ids"])  # type: ignore[arg-type]
    examples = load_validation_examples(data_dir)
    development_examples = [example for example in examples if example.id in development_ids]
    builder = CompactLinkedRetrievedPromptBuilder(
        catalog=catalog,
        retriever=FewShotRetriever(development_examples),
        value_grounder=ValueGrounder.from_sqlite(catalog, data_artifacts / "competition.sqlite3"),
        top_k=2,
    )
    summary = rebuild_synthetic_sft(input_dir, prompt_builder=builder)
    validation = validate_synthetic_export(
        input_dir,
        catalog=catalog,
        database_path=data_artifacts / "competition.sqlite3",
        official_examples=examples,
        split_manifest=split_manifest,
    )
    typer.echo(
        json.dumps(
            {"prompt_version": builder.version, "train": summary, "validation": validation},
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("finalize-synthetic-review")
def finalize_synthetic_review_command(
    input_dir: Annotated[Path, typer.Option()] = Path("artifacts/synthetic/pilot"),
) -> None:
    """Validate edited review decisions and refresh the review audit hash."""

    result = finalize_synthetic_review(input_dir)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("smoke")
def smoke_command(
    limit: int = typer.Option(10, min=1, max=613),
    source: str = typer.Option("validation", help="validation, holdout, or test"),
    experiment: str = typer.Option("smoke-baseline"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    prompt_strategy: str = typer.Option(
        "retrieved", help="baseline, retrieved, or retrieved-strict"
    ),
) -> None:
    settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        prompt_strategy=prompt_strategy,
    )
    if source in {"validation", "holdout"}:
        examples = load_validation_examples(settings.data_dir)
        if source == "holdout":
            manifest_path = settings.artifacts_dir / "data" / "split_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            holdout_ids = set(manifest["holdout_ids"])
            examples = [example for example in examples if example.id in holdout_ids]
        questions = examples[:limit]
    elif source == "test":
        questions = load_test_questions(settings.data_dir)[:limit]
    else:
        raise typer.BadParameter("source must be validation, holdout, or test")
    results = _pipeline(settings).run(
        questions,
        checkpoint=JsonlCheckpoint(settings.artifacts_dir / "checkpoints" / f"{experiment}.jsonl"),
    )
    valid_count = sum(result.validation.valid for result in results)
    typer.echo(f"Generated {len(results)} results; valid SQL: {valid_count}/{len(results)}")


@app.command("serve")
def serve_command(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000, min=1, max=65535),
    data_artifacts: Annotated[Path, typer.Option()] = Path("artifacts/data"),
    agent_mode: str = typer.Option(
        "deterministic", help="deterministic or nl2sql (uses the configured LLM endpoint)"
    ),
    prompt_strategy: str = typer.Option("retrieved-compact-linked"),
    reload: bool = typer.Option(False, help="Enable development auto-reload"),
) -> None:
    """Start the product-consulting API and static chat page."""

    try:
        import uvicorn
    except ImportError as exc:
        raise typer.BadParameter(
            'Install the web runtime with: pip install -e ".[service]"'
        ) from exc
    from nl2sql.service import create_app

    if agent_mode not in {"deterministic", "nl2sql"}:
        raise typer.BadParameter("agent-mode must be deterministic or nl2sql")
    if agent_mode == "nl2sql" and prompt_strategy == "semantic-plan":
        raise typer.BadParameter(
            "semantic-plan is not supported by the grounded customer-service runtime"
        )
    pipeline = None
    if agent_mode == "nl2sql":
        settings = Settings(
            artifacts_dir=data_artifacts.parent,
            prompt_strategy=prompt_strategy,
        )
        pipeline = _pipeline(settings)

    answer_rewriter = None
    answer_settings = AnswerSettings()
    if answer_settings.enabled:
        from nl2sql.customer_service import EvidenceAnswerRewriter

        answer_rewriter = EvidenceAnswerRewriter(
            create_backend(
                answer_settings.backend_settings(artifacts_dir=data_artifacts.parent),
                chat_response_format=EvidenceAnswerRewriter.RESPONSE_FORMAT,
            )
        )

    application = create_app(
        catalog_path=data_artifacts / "schema_catalog.json",
        database_path=data_artifacts / "competition.sqlite3",
        agent_mode=agent_mode,
        pipeline=pipeline,
        answer_rewriter=answer_rewriter,
    )
    uvicorn.run(application, host=host, port=port, reload=reload)


@app.command("generate-submission")
def generate_submission_command(
    team_id: Annotated[str, typer.Option()],
    experiment: str = typer.Option("test-baseline"),
    output: Annotated[Path, typer.Option()] = Path("artifacts/submissions/baseline.json"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    prompt_strategy: str = typer.Option(
        "retrieved", help="baseline, retrieved, or retrieved-strict"
    ),
    concurrency: int = typer.Option(
        1,
        min=1,
        max=16,
        help="Concurrent requests; use 4 with local vLLM dynamic batching.",
    ),
) -> None:
    settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        prompt_strategy=prompt_strategy,
    )
    questions = load_test_questions(settings.data_dir)
    pipeline = _pipeline(settings)
    checkpoint = JsonlCheckpoint(settings.artifacts_dir / "checkpoints" / f"{experiment}.jsonl")
    results = (
        pipeline.run(questions, checkpoint=checkpoint)
        if concurrency == 1
        else pipeline.run_concurrent(
            questions,
            checkpoint=checkpoint,
            max_workers=concurrency,
        )
    )
    write_submission(
        build_submission(team_id=team_id, questions=questions, results=results),
        output,
    )
    typer.echo(f"Wrote {len(results)} results to {output}")


@app.command("oof")
def oof_command(
    experiment: str = typer.Option("oof-retrieved"),
    fold: int = typer.Option(0, min=0),
    limit: int = typer.Option(40, min=1, max=40),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    prompt_strategy: str = typer.Option(
        "retrieved", help="baseline, retrieved, or retrieved-strict"
    ),
    retry_errors: bool = typer.Option(False, help="Retry prior generation errors"),
) -> None:
    settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        prompt_strategy=prompt_strategy,
    )
    fold_examples, retrieval_ids = _oof_partition(settings, fold)
    selected_examples = fold_examples[:limit]
    checkpoint_path = settings.artifacts_dir / "checkpoints" / f"{experiment}-fold-{fold}.jsonl"
    results = _pipeline(settings, retrieval_ids=retrieval_ids).run(
        selected_examples,
        checkpoint=JsonlCheckpoint(checkpoint_path),
        retry_errors=retry_errors,
    )
    data_artifacts = settings.artifacts_dir / "data"
    verifier = SqlVerifier(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
    )
    metrics = evaluate_results(selected_examples, results, verifier)
    metrics_path = settings.artifacts_dir / "metrics" / f"{experiment}-fold-{fold}-n{limit}.json"
    _write_metrics(metrics, metrics_path)
    typer.echo(json.dumps(metrics["official_score"], ensure_ascii=False, indent=2))
    typer.echo(f"Checkpoint: {checkpoint_path}")
    typer.echo(f"Metrics: {metrics_path}")


@app.command("evaluate-oof")
def evaluate_oof_command(
    checkpoint: Path,
    fold: int = typer.Option(0, min=0),
    limit: int = typer.Option(40, min=1, max=40),
    output: Annotated[Path, typer.Option()] = Path("artifacts/metrics/oof-evaluation.json"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Recompute one OOF fold from a checkpoint without calling a model API."""

    settings = Settings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    examples, _ = _oof_partition(settings, fold)
    data_artifacts = settings.artifacts_dir / "data"
    verifier = SqlVerifier(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
    )
    metrics = evaluate_results(
        examples[:limit],
        load_checkpoint(checkpoint),
        verifier,
    )
    _write_metrics(metrics, output)
    typer.echo(json.dumps(metrics["official_score"], ensure_ascii=False, indent=2))
    typer.echo(json.dumps(metrics["error_attribution"]["overall"], indent=2))
    typer.echo(f"Metrics: {output}")


@app.command("r2-error-mining")
def r2_error_mining_command(
    checkpoint: Path,
    output: Annotated[Path, typer.Option()] = Path("artifacts/metrics/agents-a1-error-mining.json"),
    data_dir: Annotated[Path, typer.Option()] = Path("鍒濊禌鏁版嵁闆?"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Export development errors for targeted SFT without holdout leakage."""

    settings = Settings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    examples = load_validation_examples(data_dir)
    manifest = _load_split_manifest(settings)
    development_ids = {str(identifier) for identifier in manifest["development_ids"]}  # type: ignore[index]
    holdout_ids = {str(identifier) for identifier in manifest["holdout_ids"]}  # type: ignore[index]
    data_artifacts = artifacts_dir / "data"
    verifier = SqlVerifier(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
    )
    results = load_checkpoint(checkpoint)
    result_ids = {result.id for result in results}
    predicted_examples = [example for example in examples if example.id in result_ids]
    metrics = evaluate_results(predicted_examples, results, verifier)
    errors = metrics.get("errors", [])
    development_errors = [error for error in errors if str(error.get("id")) in development_ids]
    holdout_errors = [error for error in errors if str(error.get("id")) in holdout_ids]
    by_label: dict[str, int] = {}
    for error in development_errors:
        for label in error.get("error_labels", []):
            by_label[str(label)] = by_label.get(str(label), 0) + 1
    development_examples = [
        example for example in predicted_examples if example.id in development_ids
    ]
    holdout_examples = [example for example in predicted_examples if example.id in holdout_ids]
    development_metrics = evaluate_results(development_examples, results, verifier)
    holdout_metrics = (
        evaluate_results(holdout_examples, results, verifier) if holdout_examples else None
    )
    training_candidates = [
        error
        for error in development_errors
        if float(error.get("competition_em_score", 0.0)) < 1.0 and error.get("error_labels")
    ]
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_count": len(results),
        "development_count": len(development_ids),
        "holdout_count": len(holdout_ids),
        "development_error_count": len(development_errors),
        "holdout_error_count": len(holdout_errors),
        "development_error_labels": dict(sorted(by_label.items())),
        "development_diagnostics": development_errors,
        "development_training_candidates": training_candidates,
        "holdout_diagnostics_only": holdout_errors,
        "holdout_isolated_from_training": True,
        "official_score": metrics["official_score"],
        "development_official_score": development_metrics["official_score"],
        "holdout_official_score": holdout_metrics["official_score"] if holdout_metrics else None,
        "predicted_count": len(predicted_examples),
    }
    _write_metrics(report, output)
    typer.echo(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "checkpoint_count",
                    "development_error_count",
                    "holdout_error_count",
                    "development_error_labels",
                    "official_score",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    typer.echo(f"Error mining report: {output}")


@app.command("export-error-sft")
def export_error_sft_command(
    report_path: Annotated[Path, typer.Argument()],
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts/training/agents-a1-hard"),
    data_dir: Annotated[Path, typer.Option()] = Path("鍒濊禌鏁版嵁闆?"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    repeat: int = typer.Option(1, min=1, max=3),
    exclude_source_ids: str = typer.Option(
        "",
        help="Comma-separated development IDs excluded after audit.",
    ),
    exclusion_reason: str = typer.Option(
        "",
        help="Required audit reason when --exclude-source-ids is used.",
    ),
) -> None:
    """Turn non-full development errors into leakage-safe gold-SQL SFT rows."""

    report = json.loads(report_path.read_text(encoding="utf-8"))
    candidates = report.get("development_training_candidates", [])
    if not isinstance(candidates, list):
        raise typer.BadParameter("report has no development_training_candidates list")
    settings = Settings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    split_manifest = _load_split_manifest(settings)
    development_ids = {str(identifier) for identifier in split_manifest["development_ids"]}  # type: ignore[index]
    source_examples = {example.id: example for example in load_validation_examples(data_dir)}
    selected: list[ValidationExample] = []
    source_ids: list[str] = []
    source_by_record_id: dict[str, str] = {}
    source_counts: dict[str, int] = {}
    excluded_ids = {
        identifier.strip() for identifier in exclude_source_ids.split(",") if identifier.strip()
    }
    if excluded_ids and not exclusion_reason.strip():
        raise typer.BadParameter("--exclusion-reason is required with --exclude-source-ids")
    exclusions: list[dict[str, str]] = []
    for error in candidates:
        source_id = str(error.get("id", ""))
        if source_id not in development_ids or source_id not in source_examples:
            continue
        if float(error.get("competition_em_score", 0.0)) >= 1.0:
            continue
        gold_sql = str(error.get("gold_sql", "")).strip()
        query = str(error.get("query", source_examples[source_id].query)).strip()
        if not gold_sql or not query:
            continue
        if source_id in excluded_ids:
            exclusions.append({"source_id": source_id, "reason": exclusion_reason.strip()})
            continue
        error_labels = {str(label) for label in error.get("error_labels", []) if str(label)}
        training_source = (
            "hard_structural" if error_labels & _HARD_STRUCTURAL_LABELS else "hard_semantic"
        )
        source_ids.append(source_id)
        original = source_examples[source_id]
        for copy_index in range(repeat):
            suffix = "" if repeat == 1 else f"-r{copy_index + 1}"
            record_id = f"hard-{source_id}{suffix}"
            selected.append(
                original.model_copy(
                    update={
                        "id": record_id,
                        "query": query,
                        "sql": gold_sql,
                    }
                )
            )
            source_by_record_id[record_id] = training_source
            source_counts[training_source] = source_counts.get(training_source, 0) + 1
    if not selected:
        raise typer.BadParameter("report contains no eligible development hard errors")
    catalog = _load_catalog(artifacts_dir / "data" / "schema_catalog.json")
    train_examples = [
        example for example in source_examples.values() if example.id in development_ids
    ]
    builder = CompactLinkedRetrievedPromptBuilder(
        catalog=catalog,
        retriever=FewShotRetriever(train_examples),
        value_grounder=ValueGrounder.from_sqlite(
            catalog, artifacts_dir / "data" / "competition.sqlite3"
        ),
        top_k=Settings(data_dir=data_dir, artifacts_dir=artifacts_dir).few_shot_k,
    )
    train_summary = write_sft_records(
        output_dir / "train.jsonl",
        selected,
        builder,
        record_metadata={
            record_id: {"source": source} for record_id, source in source_by_record_id.items()
        },
    )
    validation_path = output_dir / "validation.jsonl"
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    validation_path.write_text("", encoding="utf-8", newline="\n")
    validation_summary = {
        "path": str(validation_path),
        "count": 0,
        "sha256": sha256(validation_path.read_bytes()).hexdigest(),
        "ids": [],
    }
    manifest = {
        "format": "nl2sql-sft-r2-hard-errors-v2",
        "prompt_version": builder.version,
        "label_source": "development_gold_sql",
        "source_report": str(report_path),
        "source_report_sha256": sha256(report_path.read_bytes()).hexdigest(),
        "source_ids": sorted(set(source_ids)),
        "selection": {
            "source_rules": {
                "hard_structural": sorted(_HARD_STRUCTURAL_LABELS),
                "hard_semantic": sorted(_HARD_SEMANTIC_LABELS),
            },
            "source_counts": dict(sorted(source_counts.items())),
            "excluded": sorted(exclusions, key=lambda item: item["source_id"]),
        },
        "holdout_isolated": True,
        "repeat": repeat,
        "train": train_summary,
        "validation": validation_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    validate_sft_export(output_dir)
    typer.echo(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "train_count": len(selected),
                "source_ids": sorted(set(source_ids)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("candidate-oof")
def candidate_oof_command(
    ids_file: Path,
    experiment: str = typer.Option("candidate-oof"),
    prompt_strategy: str = typer.Option("retrieved-grounded"),
    limit: int | None = typer.Option(None, min=1),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    retry_errors: bool = typer.Option(False, help="Retry prior generation errors"),
) -> None:
    """Generate a candidate only for an offline-selected OOF hard-example list."""

    settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        prompt_strategy=prompt_strategy,
    )
    target_ids = {
        line.strip() for line in ids_file.read_text(encoding="utf-8").splitlines() if line.strip()
    }
    if not target_ids:
        raise typer.BadParameter("ids_file must contain at least one ID")
    manifest = _load_split_manifest(settings)
    development_ids = set(manifest["development_ids"])  # type: ignore[arg-type]
    if not target_ids <= development_ids:
        raise typer.BadParameter("ids_file contains IDs outside the development split")
    examples = [
        example
        for example in load_validation_examples(settings.data_dir)
        if example.id in target_ids
    ]
    if {example.id for example in examples} != target_ids:
        raise typer.BadParameter("ids_file contains unknown validation example IDs")
    if limit is not None:
        examples = examples[:limit]
        target_ids = {example.id for example in examples}
    checkpoint_path = settings.artifacts_dir / "checkpoints" / f"{experiment}.jsonl"
    results = _pipeline(
        settings,
        retrieval_ids=development_ids - target_ids,
    ).run(
        examples,
        checkpoint=JsonlCheckpoint(checkpoint_path),
        retry_errors=retry_errors,
    )
    verifier = SqlVerifier(
        _load_catalog(settings.artifacts_dir / "data" / "schema_catalog.json"),
        database_path=settings.artifacts_dir / "data" / "competition.sqlite3",
    )
    metrics = evaluate_results(examples, results, verifier)
    metrics_path = settings.artifacts_dir / "metrics" / f"{experiment}.json"
    _write_metrics(metrics, metrics_path)
    typer.echo(json.dumps(metrics["official_score"], ensure_ascii=False, indent=2))
    typer.echo(f"Checkpoint: {checkpoint_path}")
    typer.echo(f"Metrics: {metrics_path}")


@app.command("select-oof-candidates")
def select_oof_candidates_command(
    base: Annotated[list[Path], typer.Option(help="Repeat for each base fold")],
    candidate: Annotated[list[Path], typer.Option(help="Repeat for each candidate checkpoint")],
    output_checkpoint: Annotated[Path, typer.Option()],
    output_metrics: Annotated[Path, typer.Option()],
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Select normalized-SQL consensus candidates without consulting Gold SQL."""

    base_results = {
        result.id: result for checkpoint in base for result in load_checkpoint(checkpoint)
    }
    candidate_results: dict[str, list[GenerationResult]] = {}
    for checkpoint in candidate:
        for result in load_checkpoint(checkpoint):
            candidate_results.setdefault(result.id, []).append(result)

    verifier = SqlVerifier(
        _load_catalog(artifacts_dir / "data" / "schema_catalog.json"),
        database_path=artifacts_dir / "data" / "competition.sqlite3",
    )
    decisions = [
        select_consensus_candidate(
            result,
            candidate_results.get(result.id, []),
            validate_sql=verifier.validate,
        )
        for result in base_results.values()
    ]
    selected = [decision.result for decision in decisions]
    JsonlCheckpoint.write_results(output_checkpoint, selected)

    manifest = _load_split_manifest(Settings(data_dir=data_dir, artifacts_dir=artifacts_dir))
    development_ids = set(manifest["development_ids"])  # type: ignore[arg-type]
    examples = [
        example for example in load_validation_examples(data_dir) if example.id in development_ids
    ]
    metrics = evaluate_results(examples, selected, verifier)
    metrics["selection"] = {
        "candidate_selected": sum(
            decision.reason.startswith("candidate:") for decision in decisions
        ),
        "reason_counts": {
            reason: sum(decision.reason == reason for decision in decisions)
            for reason in sorted({decision.reason for decision in decisions})
        },
    }
    _write_metrics(metrics, output_metrics)
    typer.echo(json.dumps(metrics["official_score"], ensure_ascii=False, indent=2))
    typer.echo(json.dumps(metrics["selection"], ensure_ascii=False, indent=2))


@app.command("build-submission")
def build_submission_command(
    checkpoint: Path,
    team_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()] = Path("artifacts/submissions/final.json"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
) -> None:
    questions = load_test_questions(data_dir)
    results = load_checkpoint(checkpoint)
    submission = build_submission(team_id=team_id, questions=questions, results=results)
    write_submission(submission, output)
    typer.echo(f"Wrote {len(results)} verified results to {output}")


@app.command("validate-submission")
def validate_submission_command(
    path: Path,
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    data_artifacts = artifacts_dir / "data"
    catalog = _load_catalog(data_artifacts / "schema_catalog.json")
    verifier = SqlVerifier(catalog, database_path=data_artifacts / "competition.sqlite3")
    submission = validate_submission_file(
        path,
        questions=load_test_questions(data_dir),
        verifier=verifier,
    )
    typer.echo(f"Valid submission for team {submission.team_id}: {len(submission.results)} rows")


@app.command("build-cached-submission")
def build_cached_submission_command(
    checkpoint: Path,
    team_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()] = Path("artifacts/submissions/final-cached.json"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    repetitions: Annotated[int, typer.Option(min=1)] = 31,
) -> None:
    questions = load_test_questions(data_dir)
    results = load_checkpoint(checkpoint)
    latencies = measure_cached_response_latencies(
        questions=questions,
        results=results,
        repetitions=repetitions,
    )
    submission = build_submission(
        team_id=team_id,
        questions=questions,
        results=results,
        latency_seconds_by_id=latencies,
        latency_precision=9,
    )
    write_submission(submission, output)
    values = list(latencies.values())
    typer.echo(
        f"Wrote {len(results)} cached results to {output}; "
        f"min/median/max={min(values):.9f}s/"
        f"{statistics.median(values):.9f}s/{max(values):.9f}s"
    )


@app.command("evaluate")
def evaluate_command(
    checkpoint: Path,
    output: Annotated[Path, typer.Option()] = Path("artifacts/metrics/evaluation.json"),
    split: str = typer.Option("holdout", help="holdout or all"),
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    data_artifacts = artifacts_dir / "data"
    examples = load_validation_examples(data_dir)
    if split == "holdout":
        manifest = json.loads((data_artifacts / "split_manifest.json").read_text(encoding="utf-8"))
        holdout_ids = set(manifest["holdout_ids"])
        examples = [example for example in examples if example.id in holdout_ids]
    elif split != "all":
        raise typer.BadParameter("split must be holdout or all")
    verifier = SqlVerifier(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
    )
    metrics = evaluate_results(examples, load_checkpoint(checkpoint), verifier)
    _write_metrics(metrics, output)
    typer.echo(
        json.dumps(
            {
                "overall": metrics["overall"],
                "official_score": metrics["official_score"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("checkpoint-summary")
def checkpoint_summary_command(path: Path) -> None:
    results = JsonlCheckpoint(path).load()
    summary = {
        "count": len(results),
        "valid": sum(result.validation.valid for result in results.values()),
        "models": sorted({result.model for result in results.values()}),
    }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command("compact-checkpoint")
def compact_checkpoint_command(source: Path, destination: Path) -> None:
    selected = JsonlCheckpoint(source).compact(destination)
    valid = sum(result.validation.valid for result in selected.values())
    typer.echo(f"Compacted {len(selected)} unique results; valid SQL: {valid}/{len(selected)}")


@app.command("revalidate-checkpoint")
def revalidate_checkpoint_command(
    source: Path,
    destination: Path,
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    data_artifacts = artifacts_dir / "data"
    verifier = SqlVerifier(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
    )
    results = list(JsonlCheckpoint(source).load().values())
    revalidated = [
        result.model_copy(update={"validation": verifier.validate(result.predicted_sql)})
        for result in results
    ]
    JsonlCheckpoint.write_results(destination, revalidated)
    valid = sum(result.validation.valid for result in revalidated)
    typer.echo(f"Revalidated {len(revalidated)} results; valid SQL: {valid}/{len(revalidated)}")


@app.command("apply-projection-postprocessor")
def apply_projection_postprocessor_command(
    source: Path,
    destination: Path,
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    manifest_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/projection-postprocessor-experiment.json"
    ),
) -> None:
    """Apply the current deterministic projection repair to an existing checkpoint."""

    resolved = {
        "source": source.resolve(),
        "destination": destination.resolve(),
        "manifest-output": manifest_output.resolve(),
    }
    if len(set(resolved.values())) != len(resolved):
        raise typer.BadParameter("source, destination and manifest-output must be distinct")
    if not source.is_file():
        raise typer.BadParameter("source checkpoint does not exist", param_hint="source")

    data_artifacts = artifacts_dir / "data"
    catalog = _load_catalog(data_artifacts / "schema_catalog.json")
    verifier = SqlVerifier(
        catalog,
        database_path=data_artifacts / "competition.sqlite3",
    )
    postprocessor = ProjectionSupersetPostprocessor(catalog)
    transformed: list[GenerationResult] = []
    changed_ids: list[str] = []
    rejected_ids: list[str] = []
    for result in load_checkpoint(source):
        candidate = postprocessor.process(result.query, result.predicted_sql)
        if candidate == result.predicted_sql:
            transformed.append(result)
            continue
        validation = verifier.validate(candidate)
        if not validation.valid:
            rejected_ids.append(result.id)
            transformed.append(result)
            continue
        changed_ids.append(result.id)
        transformed.append(
            result.model_copy(update={"predicted_sql": candidate, "validation": validation})
        )

    JsonlCheckpoint.write_results(destination, transformed)
    report = {
        "version": "projection-postprocessor-experiment-v1",
        "postprocessor_version": postprocessor.version,
        "source": str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "destination": str(destination),
        "destination_sha256": sha256(destination.read_bytes()).hexdigest(),
        "count": len(transformed),
        "changed_count": len(changed_ids),
        "changed_ids": changed_ids,
        "rejected_count": len(rejected_ids),
        "rejected_ids": rejected_ids,
    }
    _write_metrics(report, manifest_output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    typer.echo(f"Postprocessed checkpoint: {destination}")
    typer.echo(f"Experiment manifest: {manifest_output}")


@app.command("apply-schema-repair")
def apply_schema_repair_command(
    source: Path,
    destination: Path,
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    manifest_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/schema-repair-experiment.json"
    ),
) -> None:
    """Apply conservative deterministic column repair to an existing checkpoint."""

    resolved = {
        "source": source.resolve(),
        "destination": destination.resolve(),
        "manifest-output": manifest_output.resolve(),
    }
    if len(set(resolved.values())) != len(resolved):
        raise typer.BadParameter("source, destination and manifest-output must be distinct")
    if not source.is_file():
        raise typer.BadParameter("source checkpoint does not exist", param_hint="source")

    data_artifacts = artifacts_dir / "data"
    catalog = _load_catalog(data_artifacts / "schema_catalog.json")
    verifier = SqlVerifier(
        catalog,
        database_path=data_artifacts / "competition.sqlite3",
    )
    repairer = UniqueColumnRepairer(catalog)
    postprocessor = ProjectionSupersetPostprocessor(catalog)
    transformed: list[GenerationResult] = []
    changed_ids: list[str] = []
    rejected_ids: list[str] = []
    for result in load_checkpoint(source):
        if result.validation.valid:
            transformed.append(result)
            continue
        candidate = repairer.repair(
            result.predicted_sql,
            result.validation,
            set(result.allowed_tables),
        )
        if candidate is None:
            transformed.append(result)
            continue
        validation = verifier.validate(candidate)
        if validation.valid:
            postprocessed = postprocessor.process(result.query, candidate)
            if postprocessed != candidate:
                postprocessed_validation = verifier.validate(postprocessed)
                if postprocessed_validation.valid:
                    candidate = postprocessed
                    validation = postprocessed_validation
        if not validation.valid:
            rejected_ids.append(result.id)
            transformed.append(result)
            continue
        changed_ids.append(result.id)
        transformed.append(
            result.model_copy(
                update={
                    "predicted_sql": candidate,
                    "validation": validation,
                    "generation_error": None,
                    "repair_attempted": True,
                    "repair_succeeded": True,
                    "repair_raw_text": candidate,
                    "repair_method": repairer.version,
                }
            )
        )

    JsonlCheckpoint.write_results(destination, transformed)
    report = {
        "version": "schema-repair-experiment-v1",
        "repairer_version": repairer.version,
        "postprocessor_version": postprocessor.version,
        "source": str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "destination": str(destination),
        "destination_sha256": sha256(destination.read_bytes()).hexdigest(),
        "count": len(transformed),
        "changed_count": len(changed_ids),
        "changed_ids": changed_ids,
        "rejected_count": len(rejected_ids),
        "rejected_ids": rejected_ids,
    }
    _write_metrics(report, manifest_output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    typer.echo(f"Schema-repaired checkpoint: {destination}")
    typer.echo(f"Experiment manifest: {manifest_output}")


@app.command("apply-grounding-guard")
def apply_grounding_guard_command(
    source: Path,
    destination: Path,
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    manifest_output: Annotated[Path, typer.Option()] = Path(
        "artifacts/metrics/grounding-guard-experiment.json"
    ),
) -> None:
    """Apply the runtime grounding and projection chain without a model call."""

    resolved = {
        "source": source.resolve(),
        "destination": destination.resolve(),
        "manifest-output": manifest_output.resolve(),
    }
    if len(set(resolved.values())) != len(resolved):
        raise typer.BadParameter("source, destination and manifest-output must be distinct")
    if not source.is_file():
        raise typer.BadParameter("source checkpoint does not exist", param_hint="source")

    data_artifacts = artifacts_dir / "data"
    catalog = _load_catalog(data_artifacts / "schema_catalog.json")
    database_path = data_artifacts / "competition.sqlite3"
    verifier = SqlVerifier(catalog, database_path=database_path)
    guard = GroundedSqlPostprocessor(catalog, database_path)
    projection = ProjectionSupersetPostprocessor(catalog)
    transformed: list[GenerationResult] = []
    changes: list[dict[str, object]] = []
    for result in load_checkpoint(source):
        repair = guard.repair(result.query, result.predicted_sql)
        candidate = projection.process(result.query, repair.sql)
        reasons = list(repair.reasons)
        if candidate != repair.sql:
            reasons.append("projection-superset")
        if candidate == result.predicted_sql:
            transformed.append(result)
            continue
        validation = verifier.validate(candidate)
        if not validation.valid:
            transformed.append(result)
            continue
        transformed.append(
            result.model_copy(
                update={
                    "predicted_sql": candidate,
                    "validation": validation,
                    "repair_attempted": True,
                    "repair_succeeded": True,
                    "repair_raw_text": candidate,
                    "repair_method": f"{guard.version}+{projection.version}",
                    "postprocess_reasons": reasons,
                }
            )
        )
        changes.append({"id": result.id, "reasons": reasons})

    JsonlCheckpoint.write_results(destination, transformed)
    reason_counts: dict[str, int] = {}
    for change in changes:
        for reason in change["reasons"]:  # type: ignore[union-attr]
            reason_counts[str(reason)] = reason_counts.get(str(reason), 0) + 1
    report = {
        "version": "grounding-guard-experiment-v1",
        "guard_version": guard.version,
        "postprocessor_version": f"{guard.version}+{projection.version}",
        "source": str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "destination": str(destination),
        "destination_sha256": sha256(destination.read_bytes()).hexdigest(),
        "count": len(transformed),
        "changed_count": len(changes),
        "reason_counts": reason_counts,
        "changes": changes,
    }
    _write_metrics(report, manifest_output)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    typer.echo(f"Grounded checkpoint: {destination}")
    typer.echo(f"Experiment manifest: {manifest_output}")


@app.command("salvage-invalid-checkpoint")
def salvage_invalid_checkpoint_command(
    source: Path,
    destination: Path,
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Replace only invalid rows with a valid read-only last-resort query."""

    data_artifacts = artifacts_dir / "data"
    verifier = SqlVerifier(
        _load_catalog(data_artifacts / "schema_catalog.json"),
        database_path=data_artifacts / "competition.sqlite3",
    )
    fallback_sql = "SELECT 1"
    fallback_validation = verifier.validate(fallback_sql)
    if not fallback_validation.valid:
        raise RuntimeError("last-resort SELECT fallback unexpectedly failed validation")
    salvaged: list[GenerationResult] = []
    changed_ids: list[str] = []
    for result in load_checkpoint(source):
        if result.validation.valid:
            salvaged.append(result)
            continue
        changed_ids.append(result.id)
        salvaged.append(
            result.model_copy(
                update={
                    "predicted_sql": fallback_sql,
                    "validation": fallback_validation,
                    "generation_error": (
                        (result.generation_error + " | ") if result.generation_error else ""
                    )
                    + "last-resort valid SELECT fallback",
                }
            )
        )
    salvaged.sort(
        key=lambda item: (
            not item.id.isdigit(),
            int(item.id) if item.id.isdigit() else item.id,
        )
    )
    JsonlCheckpoint.write_results(destination, salvaged)
    typer.echo(
        json.dumps(
            {
                "count": len(salvaged),
                "salvaged_count": len(changed_ids),
                "salvaged_ids": changed_ids,
                "output": str(destination),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("repair-checkpoint")
def repair_checkpoint_command(
    path: Path,
    data_dir: Annotated[Path, typer.Option()] = Path("初赛数据集"),
    artifacts_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    settings = Settings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    data_artifacts = artifacts_dir / "data"
    catalog = _load_catalog(data_artifacts / "schema_catalog.json")
    verifier = SqlVerifier(catalog, database_path=data_artifacts / "competition.sqlite3")
    backend = create_backend(settings)
    cache = ResponseCache(artifacts_dir / "cache")
    questions = {question.id: question for question in load_test_questions(data_dir)}
    checkpoint = JsonlCheckpoint(path)

    with checkpoint.run_lock():
        invalid = [result for result in checkpoint.load().values() if not result.validation.valid]
        for previous in invalid:
            pipeline = GenerationPipeline(
                backend=backend,
                prompt_builder=RepairPromptBuilder(
                    catalog=catalog,
                    previous_sql=previous.predicted_sql,
                    validation_errors=(
                        [previous.generation_error]
                        if previous.generation_error
                        else previous.validation.errors
                    ),
                ),
                verifier=verifier,
                cache=cache,
            )
            repaired = pipeline.generate_one(questions[previous.id])
            checkpoint.append(repaired)
            status = "valid" if repaired.validation.valid else "invalid"
            typer.echo(f"Repair {previous.id}: {status}")


def load_checkpoint(path: Path) -> list[GenerationResult]:
    return list(JsonlCheckpoint(path).load().values())


if __name__ == "__main__":
    app()
