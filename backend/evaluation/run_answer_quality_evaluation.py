import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from evaluation.llm_judge import (  # noqa: E402
    evaluate_answer as evaluate_with_judge,
    get_retry_after_seconds,
    is_rate_limit_error,
)
from evaluation.answer_evaluation_v2 import validate_citations  # noqa: E402
from services.llm_provider import (  # noqa: E402
    extract_api_error_diagnostics,
    get_provider_name,
    required_api_key_env,
)
from services.settings import settings  # noqa: E402


EVALUATION_DIR = Path(__file__).parent
DATASET_FILE = EVALUATION_DIR / "answer_test_cases.json"
RESULTS_FILE = EVALUATION_DIR / "answer_quality_evaluation_results.json"
REPORT_FILE = EVALUATION_DIR / "answer_quality_evaluation_report.md"
HISTORICAL_RESULTS_FILE = EVALUATION_DIR / "answer_evaluation_results.json"

QUALITY_SCORE_MAP = {
    "correctness": "correctness",
    "groundedness": "faithfulness",
    "citation_correctness": "citation_accuracy",
    "completeness": "completeness",
    "evidence_handling": "evidence_handling",
}
SCORE_RANGE = range(1, 6)
LIVE_PROVIDER_MODES = {
    "live_gemini": "gemini",
    "live_ollama": "ollama",
}


def validate_evaluation_mode_provider(
    evaluation_mode: str,
    provider: str | None = None,
) -> str | None:
    if not evaluation_mode.startswith("live_"):
        return None

    expected_provider = LIVE_PROVIDER_MODES.get(evaluation_mode)
    if expected_provider is None:
        supported_modes = ", ".join(sorted(LIVE_PROVIDER_MODES))
        raise ValueError(
            f"Unsupported live evaluation mode: {evaluation_mode}. "
            f"Supported modes: {supported_modes}"
        )

    selected_provider = get_provider_name(provider)
    if selected_provider != expected_provider:
        raise ValueError(
            f"{evaluation_mode} requires LLM_PROVIDER="
            f"{expected_provider}, but LLM_PROVIDER={selected_provider}"
        )
    return selected_provider


def load_test_cases(path: Path = DATASET_FILE) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        cases = json.load(file)
    if not isinstance(cases, list):
        raise ValueError("Answer test case dataset must be a JSON list")

    required_fields = {
        "id",
        "question",
        "expected_answer",
        "expected_pages",
        "topic",
    }
    ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict) or not required_fields.issubset(case):
            raise ValueError("Each answer test case must have all required fields")
        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError("Each answer test case must have a nonempty question")
        case_id = str(case["id"])
        if case_id in ids:
            raise ValueError(f"Duplicate answer test case id: {case_id}")
        ids.add(case_id)
    return cases


def dataset_sha256(path: Path = DATASET_FILE) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def construct_context(retrieved_chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"Page {chunk.get('page')}:\n{chunk.get('text', '').strip()}"
        for chunk in retrieved_chunks
        if isinstance(chunk.get("text"), str) and chunk["text"].strip()
    )


def validate_retrieved_chunks(
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return usable chunks and deterministic metadata validation details."""
    valid_chunks: list[dict[str, Any]] = []
    invalid_chunks: list[dict[str, Any]] = []

    for index, chunk in enumerate(retrieved_chunks):
        issues: list[str] = []
        if not isinstance(chunk, dict):
            issues.append("Chunk must be an object.")
        else:
            page = chunk.get("page")
            text = chunk.get("text")
            if "page" not in chunk or page is None:
                issues.append("Missing page metadata.")
            elif (
                not isinstance(page, int)
                or isinstance(page, bool)
                or page <= 0
            ):
                issues.append("Page must be a positive integer.")

            if "text" not in chunk or not isinstance(text, str):
                issues.append("Missing text.")
            elif not text.strip():
                issues.append("Text is empty or whitespace-only.")

        if issues:
            invalid_chunks.append({"index": index, "issues": issues})
        else:
            valid_chunks.append(chunk)

    return valid_chunks, {
        "status": "passed" if not invalid_chunks else "failed",
        "all_chunks_valid": not invalid_chunks,
        "valid_chunk_count": len(valid_chunks),
        "invalid_chunk_count": len(invalid_chunks),
        "invalid_chunks": invalid_chunks,
    }


def _validation_not_performed(reason: str) -> dict[str, Any]:
    return {
        "status": "not_performed",
        "reason": reason,
    }


def _valid_retrieval_validation(validation: Any) -> bool:
    return (
        isinstance(validation, dict)
        and validation.get("status") == "passed"
        and validation.get("all_chunks_valid") is True
        and isinstance(validation.get("valid_chunk_count"), int)
        and not isinstance(validation.get("valid_chunk_count"), bool)
        and validation["valid_chunk_count"] >= 0
        and validation.get("invalid_chunk_count") == 0
        and validation.get("invalid_chunks") == []
    )


def _valid_citation_validation(validation: Any) -> bool:
    if not isinstance(validation, dict):
        return False
    required_fields = (
        "cited_pages",
        "invalid_citations",
        "has_citations",
        "available_pages",
        "missing_from_context",
        "evidence_by_page",
        "all_citations_have_evidence",
    )
    cited_pages = validation.get("cited_pages")
    available_pages = validation.get("available_pages")
    evidence_by_page = validation.get("evidence_by_page")

    if (
        not isinstance(cited_pages, list)
        or not isinstance(available_pages, list)
        or not isinstance(evidence_by_page, dict)
        or len(cited_pages) != len(set(cited_pages))
        or len(available_pages) != len(set(available_pages))
        or not all(
            isinstance(page, int)
            and not isinstance(page, bool)
            and page > 0
            for page in cited_pages
        )
        or not all(
            isinstance(page, int)
            and not isinstance(page, bool)
            and page > 0
            for page in available_pages
        )
    ):
        return False

    evidence_page_numbers: set[int] = set()
    for page_key, evidence in evidence_by_page.items():
        if isinstance(page_key, bool):
            return False
        if isinstance(page_key, int):
            page_number = page_key
        elif (
            isinstance(page_key, str)
            and page_key.isdigit()
            and page_key == str(int(page_key))
        ):
            page_number = int(page_key)
        else:
            return False
        if page_number <= 0:
            return False
        if page_number in evidence_page_numbers:
            return False
        evidence_page_numbers.add(page_number)
        if (
            not isinstance(evidence, list)
            or not evidence
            or not all(
                isinstance(text, str) and text.strip()
                for text in evidence
            )
        ):
            return False

    return (
        validation.get("status") == "passed"
        and all(field in validation for field in required_fields)
        and validation.get("all_citations_have_evidence") is True
        and validation.get("has_citations") is True
        and validation.get("invalid_citations") == []
        and validation.get("missing_from_context") == []
        and set(cited_pages) == set(available_pages)
        and evidence_page_numbers == set(cited_pages)
    )


def _quality_scores(judge: dict[str, Any]) -> dict[str, int] | None:
    if judge.get("evaluation_error"):
        return None
    scores = judge.get("scores")
    if not isinstance(scores, dict):
        return None

    quality_scores: dict[str, int] = {}
    for quality_dimension, judge_dimension in QUALITY_SCORE_MAP.items():
        value = scores.get(judge_dimension)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value not in SCORE_RANGE
        ):
            return None
        quality_scores[quality_dimension] = value
    return quality_scores


def _is_successful(result: dict[str, Any]) -> bool:
    scores = result.get("quality_scores")
    return (
        result.get("status") == "successful"
        and _valid_retrieval_validation(result.get("retrieval_validation"))
        and _valid_citation_validation(result.get("citation_validation"))
        and isinstance(scores, dict)
        and set(scores) == set(QUALITY_SCORE_MAP)
        and all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value in SCORE_RANGE
            for value in scores.values()
        )
    )


def _score_averages(
    results: list[dict[str, Any]],
) -> tuple[dict[str, float | None], float | None]:
    successful = [result for result in results if _is_successful(result)]
    averages: dict[str, float | None] = {}
    for dimension in QUALITY_SCORE_MAP:
        values = [result["quality_scores"][dimension] for result in successful]
        averages[dimension] = (
            round(sum(values) / len(values), 3) if values else None
        )

    overall_values = [
        sum(result["quality_scores"].values()) / len(QUALITY_SCORE_MAP)
        for result in successful
    ]
    overall = (
        round(sum(overall_values) / len(overall_values), 3)
        if overall_values
        else None
    )
    return averages, overall


def _aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    successful_count = sum(_is_successful(result) for result in results)
    failed_count = sum(result.get("status") == "failed" for result in results)
    pending_count = sum(result.get("status") == "pending" for result in results)
    attempted_count = successful_count + failed_count
    averages, overall_average = _score_averages(results)
    return {
        "evaluated_questions": attempted_count,
        "successful_evaluations": successful_count,
        "failed_evaluations": failed_count,
        "pending_evaluations": pending_count,
        "failure_rate": (
            round(failed_count / attempted_count, 3)
            if attempted_count
            else None
        ),
        "average_scores": averages,
        "overall_answer_quality_score": overall_average,
    }


def _pending_result(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case["id"],
        "topic": case["topic"],
        "question": case["question"],
        "generated_answer": None,
        "expected_answer": case["expected_answer"],
        "expected_pages": case["expected_pages"],
        "retrieved_source_pages": [],
        "retrieval_validation": _validation_not_performed(
            "Evaluation has not started."
        ),
        "citation_validation": _validation_not_performed(
            "Citation validation has not started."
        ),
        "judge": {},
        "quality_scores": None,
        "overall_answer_quality_score": None,
        "unsupported_claims": [],
        "evaluation_error": None,
        "status": "pending",
    }


def _failed_result(
    case: dict[str, Any],
    error: str,
    *,
    generated_answer: str | None = None,
    source_pages: list[int] | None = None,
    judge: dict[str, Any] | None = None,
    error_diagnostics: dict[str, Any] | None = None,
    retrieval_validation: dict[str, Any] | None = None,
    citation_validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    judge_result = judge or {}
    return {
        "id": case["id"],
        "topic": case["topic"],
        "question": case["question"],
        "generated_answer": generated_answer,
        "expected_answer": case["expected_answer"],
        "expected_pages": case["expected_pages"],
        "retrieved_source_pages": source_pages or [],
        "retrieval_validation": (
            retrieval_validation
            or _validation_not_performed("Validation did not run.")
        ),
        "citation_validation": (
            citation_validation
            or _validation_not_performed("Validation did not run.")
        ),
        "judge": judge_result,
        "quality_scores": None,
        "overall_answer_quality_score": None,
        "unsupported_claims": judge_result.get("unsupported_claims", []),
        "evaluation_error": error,
        "error_diagnostics": error_diagnostics or {},
        "status": "failed",
    }


def _completed_result(
    case: dict[str, Any],
    generated_answer: str,
    source_pages: list[int],
    judge: dict[str, Any],
    quality_scores: dict[str, int],
    retrieval_validation: dict[str, Any],
    citation_validation: dict[str, Any],
) -> dict[str, Any]:
    overall_score = round(
        sum(quality_scores.values()) / len(quality_scores),
        3,
    )
    return {
        "id": case["id"],
        "topic": case["topic"],
        "question": case["question"],
        "generated_answer": generated_answer,
        "expected_answer": case["expected_answer"],
        "expected_pages": case["expected_pages"],
        "retrieved_source_pages": source_pages,
        "retrieval_validation": retrieval_validation,
        "citation_validation": citation_validation,
        "judge": judge,
        "quality_scores": quality_scores,
        "overall_answer_quality_score": overall_score,
        "unsupported_claims": judge.get("unsupported_claims", []),
        "evaluation_error": None,
        "status": "successful",
    }


def retrieval_configuration() -> dict[str, Any]:
    return {
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "candidate_k": settings.candidate_k,
        "final_top_k": settings.final_top_k,
        "page_diversity_enabled": settings.page_diversity_enabled,
        "max_chunks_per_page": settings.max_chunks_per_page,
    }


def validate_persistent_document(
    document_id: str,
    collection: Any = None,
) -> dict[str, Any]:
    if not document_id or not document_id.strip():
        raise ValueError("A document ID is required for index validation")

    if collection is None:
        from services.vector_service import collection as persistent_collection

        collection = persistent_collection

    indexed = collection.get(
        where={"document_id": document_id},
        include=["metadatas", "embeddings"],
    )
    ids = indexed.get("ids") or []
    metadatas = indexed.get("metadatas") or []
    embeddings = indexed.get("embeddings")

    if not ids:
        raise ValueError(
            f"No persistent chunks found for document ID {document_id}"
        )
    if len(metadatas) != len(ids):
        raise ValueError(
            "Persistent index returned incomplete chunk metadata"
        )
    if embeddings is None or len(embeddings) != len(ids):
        raise ValueError(
            "Persistent index returned incomplete chunk embeddings"
        )

    for field, expected in (
        ("chunk_size", 1000),
        ("chunk_overlap", 200),
    ):
        invalid_values = [
            metadata.get(field) if isinstance(metadata, dict) else None
            for metadata in metadatas
            if not isinstance(metadata, dict)
            or not isinstance(metadata.get(field), int)
            or isinstance(metadata.get(field), bool)
            or metadata.get(field) != expected
        ]
        if invalid_values:
            raise ValueError(
                f"Persistent document {document_id} rejected: every chunk "
                f"must record {field}={expected}; missing or inconsistent "
                "metadata was found"
            )

    mismatched_document_ids = [
        metadata.get("document_id") if isinstance(metadata, dict) else None
        for metadata in metadatas
        if not isinstance(metadata, dict)
        or metadata.get("document_id") != document_id
    ]
    if mismatched_document_ids:
        raise ValueError(
            "Persistent chunk metadata does not match the selected document ID"
        )

    dimensions: set[int] = set()
    for embedding in embeddings:
        try:
            dimensions.add(len(embedding))
        except TypeError as error:
            raise ValueError(
                "Persistent index contains an invalid embedding vector"
            ) from error
    if dimensions != {384}:
        raise ValueError(
            "Persistent document embeddings must all have dimension 384; "
            f"observed dimensions: {sorted(dimensions)}"
        )

    return {
        "document_id": document_id,
        "chunk_count": len(ids),
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "embedding_dimension": 384,
    }


def _build_report(
    *,
    document_id: str | None,
    cases: list[dict[str, Any]],
    results: list[dict[str, Any]],
    mode: str,
    source_dataset_hash: str,
    stopped_early: bool = False,
    validated_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    aggregate = _aggregate(results)
    pending = aggregate["pending_evaluations"]
    status = (
        "not_run"
        if mode == "preflight_only"
        else "stopped_early"
        if stopped_early
        else "completed"
        if pending == 0
        else "in_progress"
    )
    return {
        "evaluation": "DocuMind AI answer quality",
        "status": status,
        "evaluation_mode": mode,
        "document_id": document_id,
        "dataset": {
            "filename": DATASET_FILE.name,
            "sha256": source_dataset_hash,
            "question_count": len(cases),
            "question_ids": [case["id"] for case in cases],
        },
        "retrieval_configuration": retrieval_configuration(),
        "validated_index": validated_index,
        "score_mapping": QUALITY_SCORE_MAP,
        "overall_score_definition": (
            "Unweighted arithmetic mean of correctness, groundedness, "
            "citation_correctness, completeness, and evidence_handling."
        ),
        "failure_rate_definition": (
            "Failed evaluations divided by attempted evaluations; pending "
            "questions are excluded. Null when no question has been attempted."
        ),
        "stopped_early": stopped_early,
        **aggregate,
        "results": results,
    }


def _historical_checkpoint_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"available": False}
    try:
        with open(path, "r", encoding="utf-8") as file:
            checkpoint = json.load(file)
    except (OSError, json.JSONDecodeError):
        return {"available": True, "readable": False}

    results = checkpoint.get("results", [])
    failures = [
        {
            "id": result.get("id"),
            "error": result.get("evaluation_error"),
        }
        for result in results
        if isinstance(result, dict) and result.get("evaluation_error")
    ]
    return {
        "available": True,
        "readable": True,
        "document_id": checkpoint.get("document_id"),
        "recorded_test_cases": checkpoint.get(
            "total_test_cases",
            len(results),
        ),
        "successful_evaluations": checkpoint.get("successful_evaluations"),
        "failed_evaluations": checkpoint.get("failed_evaluations"),
        "provenance": "unknown; excluded from this evaluation",
        "failure_examples": failures,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    failure_rate = report["failure_rate"]
    failure_rate_text = (
        "not available" if failure_rate is None else f"{failure_rate:.1%}"
    )
    document_id_text = (
        f"`{report['document_id']}`"
        if report["document_id"]
        else "not specified (preflight only)"
    )
    lines = [
        "# DocuMind AI Answer Quality Evaluation",
        "",
        f"- **Status:** {report['status']}",
        f"- **Mode:** {report['evaluation_mode']}",
        f"- **Document ID:** {document_id_text}",
        f"- **Dataset cases:** {report['dataset']['question_count']}",
        f"- **Evaluated:** {report['evaluated_questions']}",
        f"- **Successful:** {report['successful_evaluations']}",
        f"- **Failed:** {report['failed_evaluations']}",
        f"- **Pending:** {report['pending_evaluations']}",
        f"- **Failure rate:** {failure_rate_text}",
        "",
        "## Retrieval configuration",
        "",
    ]
    for key, value in report["retrieval_configuration"].items():
        lines.append(f"- `{key}`: `{value}`")

    lines.extend(["", "## Aggregate scores", ""])
    for dimension, score in report["average_scores"].items():
        formatted = "not measured" if score is None else f"{score:.3f}/5"
        lines.append(f"- **{dimension}:** {formatted}")
    overall = report["overall_answer_quality_score"]
    lines.append(
        "- **Overall answer quality:** "
        + ("not measured" if overall is None else f"{overall:.3f}/5")
    )
    lines.extend(
        [
            "",
            report["overall_score_definition"],
            "",
            "Only successful evaluations contribute to score averages. "
            + report["failure_rate_definition"],
            "",
            "## Per-question results",
            "",
            "| ID | Topic | Status | Scores | Error |",
            "|---:|---|---|---|---|",
        ]
    )
    for result in report["results"]:
        scores = result.get("quality_scores")
        score_text = (
            ", ".join(f"{key}={value}" for key, value in scores.items())
            if isinstance(scores, dict)
            else "not scored"
        )
        error = (result.get("evaluation_error") or "").replace("|", "\\|")
        topic = str(result.get("topic", "")).replace("|", "\\|")
        lines.append(
            f"| {result.get('id')} | {topic} | {result.get('status')} "
            f"| {score_text} | {error} |"
        )

        if result.get("status") == "successful":
            judge = result.get("judge", {})
            explanations = judge.get("explanations", {})
            lines.extend(
                [
                    "",
                    f"### Case {result.get('id')} — {topic}",
                    "",
                    f"**Question:** {result.get('question', '')}",
                    "",
                    f"**Generated answer:** {result.get('generated_answer', '')}",
                    "",
                    f"**Expected answer:** {result.get('expected_answer', '')}",
                    "",
                    f"**Retrieved pages:** "
                    f"{result.get('retrieved_source_pages', [])}",
                    "",
                    f"**Explanations:** {json.dumps(explanations, ensure_ascii=False)}",
                    "",
                    f"**Unsupported claims:** "
                    f"{json.dumps(result.get('unsupported_claims', []), ensure_ascii=False)}",
                ]
            )

    failed_results = [
        result
        for result in report["results"]
        if result.get("status") == "failed"
    ]
    lines.extend(["", "## Important failure examples", ""])
    if failed_results:
        for result in failed_results:
            lines.extend(
                [
                    f"- **Case {result.get('id')} — {result.get('topic', '')}:** "
                    f"{result.get('evaluation_error')}",
                    f"  - Unsupported claims: "
                    f"{json.dumps(result.get('unsupported_claims', []), ensure_ascii=False)}",
                ]
            )
    else:
        lines.append("No failures were recorded in this run.")

    if report["evaluation_mode"] == "preflight_only":
        historical = report.get("historical_checkpoint", {})
        lines.extend(
            [
                "",
                "## Evaluation run status",
                "",
                "No retrieval, answer-generation, or judge API calls were made. "
                "No model-quality scores were generated; all dataset cases remain pending.",
                "This is a preflight artifact, not an answer-quality measurement.",
            ]
        )
        if historical.get("available") and historical.get("readable"):
            lines.extend(
                [
                    "",
                    "The pre-existing `answer_evaluation_results.json` was "
                    "read only and preserved. Its provenance is unknown, it "
                    "covers a partial checkpoint, and it is excluded from "
                    "these results.",
                ]
            )
            for failure in historical.get("failure_examples", []):
                lines.append(
                    f"- Historical failure (case {failure.get('id')}): "
                    f"{failure.get('error')}"
                )
    else:
        lines.extend(
            [
                "",
                "## Limitations and recommendations",
                "",
                "Judge scores are model-generated, should be reviewed against "
                "the supplied evidence, and are not objective ground truth.",
                "Review failed cases and unsupported-claim examples before "
                "using aggregate scores to change production behavior.",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    except Exception:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except OSError:
                pass
        raise


def _write_report(
    report: dict[str, Any],
    results_path: Path,
    report_path: Path,
) -> None:
    _atomic_write(
        results_path,
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    )
    _atomic_write(report_path, _render_markdown(report))


def write_preflight_artifacts(
    document_id: str | None = None,
    results_path: Path = RESULTS_FILE,
    report_path: Path = REPORT_FILE,
) -> dict[str, Any]:
    if results_path.exists() or report_path.exists():
        raise FileExistsError(
            "Answer-quality output exists; refusing to overwrite it. "
            "Choose another output path."
        )
    cases = load_test_cases()
    report = _build_report(
        document_id=document_id,
        cases=cases,
        results=[_pending_result(case) for case in cases],
        mode="preflight_only",
        source_dataset_hash=dataset_sha256(),
    )
    report["historical_checkpoint"] = _historical_checkpoint_summary(
        HISTORICAL_RESULTS_FILE
    )
    _write_report(report, results_path, report_path)
    return report


def run_answer_quality_evaluation(
    document_id: str,
    *,
    retrieve_fn: Any,
    answer_fn: Any,
    judge_fn: Any = evaluate_with_judge,
    cases: list[dict[str, Any]] | None = None,
    resume: bool = False,
    results_path: Path = RESULTS_FILE,
    report_path: Path = REPORT_FILE,
    evaluation_mode: str = "live_gemini",
    judge_provider: str | None = None,
    index_validator: Any = validate_persistent_document,
) -> dict[str, Any]:
    if not document_id or not document_id.strip():
        raise ValueError("A document ID is required")
    provider = validate_evaluation_mode_provider(evaluation_mode)
    resolved_judge_provider = (
        get_provider_name(judge_provider)
        if judge_provider is not None
        else provider
    )
    if results_path.exists() and not resume:
        raise FileExistsError(
            f"{results_path} already exists; use --resume or choose another path"
        )
    validated_index = (
        index_validator(document_id)
        if evaluation_mode.startswith("live_")
        else None
    )
    test_cases = load_test_cases() if cases is None else cases
    source_hash = dataset_sha256() if cases is None else "injected-test-cases"

    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume:
        if not results_path.exists():
            raise FileNotFoundError("Cannot resume: result checkpoint does not exist")
        with open(results_path, "r", encoding="utf-8") as file:
            previous = json.load(file)
        if (
            previous.get("document_id") != document_id
            or previous.get("dataset", {}).get("sha256") != source_hash
            or previous.get("evaluation_mode") != evaluation_mode
        ):
            raise ValueError(
                "Cannot resume: document, dataset, or evaluation mode differs"
            )
        existing_by_id = {
            str(result["id"]): result
            for result in previous.get("results", [])
            if isinstance(result, dict) and result.get("id") is not None
        }

    by_id = dict(existing_by_id)
    stopped_early = False

    def persist() -> dict[str, Any]:
        ordered_results = [
            by_id.get(str(case["id"]), _pending_result(case))
            for case in test_cases
        ]
        report = _build_report(
            document_id=document_id,
            cases=test_cases,
            results=ordered_results,
            mode=evaluation_mode,
            source_dataset_hash=source_hash,
            stopped_early=stopped_early,
            validated_index=validated_index,
        )
        _write_report(report, results_path, report_path)
        return report

    for case in test_cases:
        case_id = str(case["id"])
        previous_result = by_id.get(case_id)
        if resume and previous_result and _is_successful(previous_result):
            continue

        generated_answer: str | None = None
        source_pages: list[int] = []
        retrieval_validation: dict[str, Any] | None = None
        citation_validation: dict[str, Any] | None = None
        try:
            try:
                retrieved_chunks = retrieve_fn(
                    question=case["question"],
                    document_id=document_id,
                    top_k=5,
                )
            except Exception as error:
                by_id[case_id] = _failed_result(
                    case,
                    f"Retrieval failure: {type(error).__name__}",
                    retrieval_validation=_validation_not_performed(
                        "Retrieval raised an exception."
                    ),
                    citation_validation=_validation_not_performed(
                        "Citation validation was not performed because "
                        "retrieval failed."
                    ),
                    error_diagnostics={
                        "exception_type": type(error).__name__,
                    },
                )
                persist()
                continue

            valid_chunks, retrieval_validation = validate_retrieved_chunks(
                retrieved_chunks
            )
            if not retrieval_validation["all_chunks_valid"]:
                by_id[case_id] = _failed_result(
                    case,
                    "Retrieved chunk validation failed.",
                    source_pages=[
                        chunk["page"] for chunk in valid_chunks
                    ],
                    retrieval_validation=retrieval_validation,
                    citation_validation=_validation_not_performed(
                        "Citation validation was not performed because "
                        "retrieval validation failed."
                    ),
                )
                persist()
                continue

            retrieved_chunks = valid_chunks
            source_pages = sorted({
                int(chunk["page"])
                for chunk in retrieved_chunks
                if chunk.get("page") is not None
                and str(chunk["page"]).strip().isdigit()
            })
            context = construct_context(retrieved_chunks)
            if not context:
                by_id[case_id] = _failed_result(
                    case,
                    "No retrieved context; answer quality was not scored.",
                    source_pages=source_pages,
                    retrieval_validation=retrieval_validation,
                    citation_validation=_validation_not_performed(
                        "Citation validation was not performed because "
                        "no usable context was available."
                    ),
                )
                persist()
                continue

            gen_start = time.perf_counter()
            generation_latency_seconds: float | None = None
            try:
                generated_answer = answer_fn(
                    question=case["question"],
                    context=context,
                )
                generation_latency_seconds = round(
                    time.perf_counter() - gen_start,
                    4,
                )
            except Exception as error:
                generation_latency_seconds = round(
                    time.perf_counter() - gen_start,
                    4,
                )
                error_diagnostics = extract_api_error_diagnostics(error)
                if is_rate_limit_error(error):
                    provider_name = (
                        LIVE_PROVIDER_MODES.get(evaluation_mode)
                        or get_provider_name()
                    )
                    by_id[case_id] = _failed_result(
                        case,
                        f"{provider_name.upper()} HTTP 429 rate limit: "
                        "evaluation stopped safely",
                        source_pages=source_pages,
                        judge={
                            "response_diagnostics": {
                                "http_status": 429,
                                "retry_after_seconds": get_retry_after_seconds(error),
                                "retry_policy": "terminal_no_retry",
                            }
                        },
                        error_diagnostics=error_diagnostics,
                        retrieval_validation=retrieval_validation,
                        citation_validation=_validation_not_performed(
                            "Citation validation was not performed because "
                            "answer generation failed."
                        ),
                    )
                    by_id[case_id]["generation_latency_seconds"] = generation_latency_seconds
                    stopped_early = True
                    persist()
                    break
                by_id[case_id] = _failed_result(
                    case,
                    f"Answer generation failure: {type(error).__name__}",
                    source_pages=source_pages,
                    error_diagnostics=error_diagnostics,
                    retrieval_validation=retrieval_validation,
                    citation_validation=_validation_not_performed(
                        "Citation validation was not performed because "
                        "answer generation failed."
                    ),
                )
                by_id[case_id]["generation_latency_seconds"] = generation_latency_seconds
                persist()
                continue

            if (
                not isinstance(generated_answer, str)
                or not generated_answer.strip()
                or generated_answer.strip().casefold()
                == "no answer was generated."
            ):
                by_id[case_id] = _failed_result(
                    case,
                    "Answer generation returned no usable answer.",
                    generated_answer=(
                        generated_answer
                        if isinstance(generated_answer, str)
                        else None
                    ),
                    source_pages=source_pages,
                    retrieval_validation=retrieval_validation,
                    citation_validation=_validation_not_performed(
                        "Citation validation was not performed because "
                        "answer generation returned no usable answer."
                    ),
                )
                persist()
                continue

            citation_validation = validate_citations(
                generated_answer,
                retrieved_chunks,
                case["expected_pages"],
            )
            citation_validation["status"] = (
                "passed"
                if citation_validation["all_citations_have_evidence"]
                else "failed"
            )
            if not citation_validation["all_citations_have_evidence"]:
                by_id[case_id] = _failed_result(
                    case,
                    "Deterministic citation validation failed.",
                    generated_answer=generated_answer,
                    source_pages=source_pages,
                    retrieval_validation=retrieval_validation,
                    citation_validation=citation_validation,
                )
                persist()
                continue

            judge_kwargs: dict[str, Any] = {
                "question": case["question"],
                "generated_answer": generated_answer,
                "document_context": context,
                "expected_answer": case["expected_answer"],
                "expected_pages": case["expected_pages"],
            }
            if judge_provider is not None:
                judge_kwargs["provider"] = resolved_judge_provider
            judge = judge_fn(**judge_kwargs)
            if not isinstance(judge, dict):
                by_id[case_id] = _failed_result(
                    case,
                    "Judge returned an invalid response object.",
                    generated_answer=generated_answer,
                    source_pages=source_pages,
                    retrieval_validation=retrieval_validation,
                    citation_validation=citation_validation,
                )
                persist()
                continue

            quality_scores = _quality_scores(judge)
            if quality_scores is None:
                error = judge.get("evaluation_error") or (
                    "Judge output lacks valid scores for all required dimensions."
                )
                by_id[case_id] = _failed_result(
                    case,
                    str(error),
                    generated_answer=generated_answer,
                    source_pages=source_pages,
                    judge=judge,
                    retrieval_validation=retrieval_validation,
                    citation_validation=citation_validation,
                )
                if judge.get("response_diagnostics", {}).get("http_status") == 429:
                    stopped_early = True
                    persist()
                    break
            else:
                by_id[case_id] = _completed_result(
                    case,
                    generated_answer,
                    source_pages,
                    judge,
                    quality_scores,
                    retrieval_validation,
                    citation_validation,
                )
                by_id[case_id]["generation_latency_seconds"] = generation_latency_seconds
        except Exception as error:
            by_id[case_id] = _failed_result(
                case,
                f"Test case failure: {type(error).__name__}",
                generated_answer=generated_answer,
                source_pages=source_pages,
                retrieval_validation=retrieval_validation,
                citation_validation=citation_validation,
            )

        persist()
        if stopped_early:
            break

    final_report = persist()
    final_report["generation_provider"] = provider
    final_report["judge_provider"] = resolved_judge_provider
    return final_report


def _require_production_configuration() -> None:
    expected = {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "candidate_k": 10,
        "final_top_k": 5,
        "page_diversity_enabled": True,
        "max_chunks_per_page": 1,
    }
    actual = retrieval_configuration()
    if actual != expected:
        raise ValueError(
            "Live answer-quality evaluation requires the validated production "
            f"retrieval configuration. Current values: {actual}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare or explicitly run answer-quality evaluation"
    )
    parser.add_argument(
        "--document-id",
        default=os.getenv("DOCUMIND_DOCUMENT_ID"),
        help="Indexed ChromaDB document ID (required for --live)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicitly allow production retrieval and LLM API calls",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the answer-quality checkpoint, skipping successful cases",
    )
    parser.add_argument("--results", type=Path, default=RESULTS_FILE)
    parser.add_argument("--report", type=Path, default=REPORT_FILE)
    parser.add_argument(
        "--judge-provider",
        default=None,
        help="Optional independent LLM provider for judging (gemini or ollama)",
    )
    args = parser.parse_args()

    if not args.live:
        if args.resume:
            parser.error("--resume requires --live")
        report = write_preflight_artifacts(
            args.document_id,
            args.results,
            args.report,
        )
        print(
            "Preflight artifacts written; no ChromaDB or LLM calls were made. "
            f"Status: {report['status']}"
        )
        return

    if not args.document_id or not args.document_id.strip():
        parser.error("--live requires --document-id or DOCUMIND_DOCUMENT_ID")

    provider = get_provider_name()
    evaluation_mode = f"live_{provider}"
    validate_evaluation_mode_provider(evaluation_mode, provider)
    api_key_env = required_api_key_env(provider)
    if api_key_env and not os.getenv(api_key_env):
        parser.error(f"--live requires {api_key_env} to be configured")
    if args.judge_provider is not None:
        judge_prov = get_provider_name(args.judge_provider)
        judge_key_env = required_api_key_env(judge_prov)
        if judge_key_env and not os.getenv(judge_key_env):
            parser.error(f"--judge-provider={judge_prov} requires {judge_key_env} to be configured")
    try:
        _require_production_configuration()
    except ValueError as error:
        parser.error(str(error))

    from services.llm_provider import generate_answer
    from services.retrieval_service import search_documents

    report = run_answer_quality_evaluation(
        args.document_id,
        retrieve_fn=search_documents,
        answer_fn=generate_answer,
        resume=args.resume,
        results_path=args.results,
        report_path=args.report,
        evaluation_mode=evaluation_mode,
        judge_provider=args.judge_provider,
    )
    print(
        f"Status: {report['status']}; evaluated "
        f"{report['evaluated_questions']}/{report['dataset']['question_count']}; "
        f"successes={report['successful_evaluations']}; "
        f"failures={report['failed_evaluations']}; "
        f"pending={report['pending_evaluations']}"
    )


if __name__ == "__main__":
    main()
