import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from evaluation.llm_judge import (
    evaluate_answer as evaluate_with_judge,
    is_rate_limit_error,
    get_retry_after_seconds,
)
from services.llm_provider import generate_answer, get_provider_name
from services.retrieval_service import search_documents


EVALUATION_DIR = Path(__file__).parent
DATASET_FILE = EVALUATION_DIR / "answer_test_cases.json"
RESULTS_FILE = EVALUATION_DIR / "answer_evaluation_results.json"
logger = logging.getLogger(__name__)


def load_test_cases(path: Path = DATASET_FILE) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        test_cases = json.load(file)
    if not isinstance(test_cases, list):
        raise ValueError("Answer test case dataset must be a JSON list")
    return test_cases


def construct_context(retrieved_chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"Page {chunk.get('page')}:\n{chunk.get('text', '').strip()}"
        for chunk in retrieved_chunks
        if isinstance(chunk.get("text"), str) and chunk["text"].strip()
    )


def average_scores(
    results: list[dict[str, Any]],
) -> dict[str, float | None]:
    averages: dict[str, float | None] = {}
    for dimension in (
        "correctness",
        "relevance",
        "faithfulness",
        "citation_accuracy",
    ):
        values = [
            result["judge"]["scores"][dimension]
            for result in results
            if not result.get("evaluation_error")
            and isinstance(result["judge"].get("scores"), dict)
            and dimension in result["judge"].get("scores", {})
            and isinstance(result["judge"]["scores"][dimension], int)
            and not isinstance(result["judge"]["scores"][dimension], bool)
            and 1 <= result["judge"]["scores"][dimension] <= 5
        ]
        averages[dimension] = (
            round(sum(values) / len(values), 3)
            if values
            else None
        )
    return averages


def successful_evaluation_count(results: list[dict[str, Any]]) -> int:
    return sum(
        1
        for result in results
        if not result.get("evaluation_error")
        and isinstance(result.get("judge", {}).get("scores"), dict)
        and all(
            isinstance(result["judge"]["scores"].get(dimension), int)
            and not isinstance(result["judge"]["scores"][dimension], bool)
            and 1 <= result["judge"]["scores"][dimension] <= 5
            for dimension in (
                "correctness",
                "relevance",
                "faithfulness",
                "citation_accuracy",
            )
        )
    )


def is_successful_result(result: dict[str, Any]) -> bool:
    if result.get("evaluation_error"):
        return False
    scores = result.get("judge", {}).get("scores", {})
    return isinstance(scores, dict) and all(
        isinstance(scores.get(dimension), int)
        and not isinstance(scores[dimension], bool)
        and 1 <= scores[dimension] <= 5
        for dimension in (
            "correctness",
            "relevance",
            "faithfulness",
            "citation_accuracy",
        )
    )


def is_failed_result(result: dict[str, Any]) -> bool:
    return bool(result.get("evaluation_error")) or not is_successful_result(result)


def load_checkpoint(path: Path = RESULTS_FILE) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            loaded = json.load(file)
        return loaded if isinstance(loaded, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def write_checkpoint_atomic(report: dict[str, Any], path: Path) -> None:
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
            json.dump(report, temporary_file, indent=4, ensure_ascii=False)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)
        temporary_path = None
    except Exception:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def save_checkpoint(
    document_id: str,
    results: list[dict[str, Any]],
    path: Path = RESULTS_FILE,
    stopped_early: bool = False,
    total_test_cases: int | None = None,
) -> dict[str, Any]:
    successful_count = successful_evaluation_count(results)
    failed_count = sum(
        1
        for result in results
        if is_failed_result(result)
    )
    total = (
        total_test_cases
        if total_test_cases is not None
        else len(results)
    )
    pending_count = max(0, total - successful_count - failed_count)
    successful_averages = average_scores(results) if successful_count else {}
    report = {
        "document_id": document_id,
        "total_test_cases": total,
        "successful_evaluations": successful_count,
        "failed_evaluations": failed_count,
        "pending_evaluations": pending_count,
        "failure_rate": (
            round(failed_count / total, 3)
            if total
            else 0.0
        ),
        "stopped_early": stopped_early,
        "successful_case_average_scores": successful_averages,
        "average_scores": successful_averages,
        "results": results,
    }
    try:
        write_checkpoint_atomic(report, path)
        report["checkpoint_save_error"] = None
    except Exception as error:
        report["checkpoint_save_error"] = type(error).__name__
        logger.warning(
            "Atomic checkpoint save failed (%s); previous checkpoint preserved",
            type(error).__name__,
        )
    return report


def run_evaluation(
    document_id: str,
    resume: bool = False,
    retry_failed: bool = False,
    rerun_successful: bool = False,
    checkpoint_path: Path = RESULTS_FILE,
    retrieve_fn: Any = search_documents,
    answer_fn: Any = generate_answer,
    judge_fn: Any = evaluate_with_judge,
) -> dict[str, Any]:
    if not document_id or not document_id.strip():
        raise ValueError("A document ID is required")
    test_cases = load_test_cases()
    results: list[dict[str, Any]] = []
    stopped_early = False

    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume:
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint.get("document_id") == document_id:
            existing_by_id = {
                str(result.get("id")): result
                for result in checkpoint.get("results", [])
                if result.get("id") is not None
            }

    if resume and retry_failed:
        results = [
            existing_by_id[str(test_case["id"])]
            for test_case in test_cases
            if str(test_case["id"]) in existing_by_id
            and is_successful_result(existing_by_id[str(test_case["id"])])
        ]
    elif resume and rerun_successful:
        results = [
            existing_by_id[str(test_case["id"])]
            for test_case in test_cases
            if str(test_case["id"]) in existing_by_id
            and is_failed_result(existing_by_id[str(test_case["id"])])
        ]

    for test_case in test_cases:
        test_id = str(test_case.get("id"))
        existing = existing_by_id.get(test_id)

        if resume:
            if retry_failed:
                if not existing or is_successful_result(existing):
                    continue
                if not is_failed_result(existing):
                    continue
            elif rerun_successful:
                if not existing or not is_successful_result(existing):
                    continue
            elif existing and is_successful_result(existing):
                results.append(existing)
                continue

        result: dict[str, Any] = {
            "id": test_case.get("id"),
            "topic": test_case.get("topic"),
            "question": test_case.get("question", ""),
            "generated_answer": "",
            "expected_answer": test_case.get("expected_answer"),
            "expected_pages": test_case.get("expected_pages", []),
            "retrieved_source_pages": [],
            "judge": {},
            "evaluation_error": None,
        }

        try:
            retrieved_chunks = retrieve_fn(
                question=result["question"],
                document_id=document_id,
                top_k=5,
            )
            result["retrieved_source_pages"] = sorted({
                chunk["page"]
                for chunk in retrieved_chunks
                if chunk.get("page") is not None
            })
            context = construct_context(retrieved_chunks)

            try:
                result["generated_answer"] = answer_fn(
                    question=result["question"],
                    context=context,
                )
            except Exception as error:
                if is_rate_limit_error(error):
                    provider_name = get_provider_name().upper()
                    result["evaluation_error"] = (
                        f"{provider_name} HTTP 429 rate limit: "
                        "evaluation stopped safely"
                    )
                    result["judge"] = {
                        "scores": {},
                        "explanations": {},
                        "supporting_evidence": [],
                        "overall_assessment": result["evaluation_error"],
                        "unsupported_claims": [],
                        "evaluation_error": result["evaluation_error"],
                        "dimensions": {},
                        "response_diagnostics": {
                            "http_status": 429,
                            "retry_after_seconds": get_retry_after_seconds(error),
                            "retry_policy": "terminal_no_retry",
                        },
                    }
                    results.append(result)
                    save_checkpoint(
                        document_id,
                        results,
                        checkpoint_path,
                        stopped_early=True,
                        total_test_cases=len(test_cases),
                    )
                    stopped_early = True
                    break

                result["evaluation_error"] = (
                    f"Answer generation failure: {type(error).__name__}"
                )
                result["judge"] = {
                    "scores": {},
                    "explanations": {},
                    "supporting_evidence": [],
                    "overall_assessment": result["evaluation_error"],
                    "unsupported_claims": [],
                    "evaluation_error": result["evaluation_error"],
                    "dimensions": {},
                }
                results.append(result)
                save_checkpoint(
                    document_id,
                    results,
                    checkpoint_path,
                    stopped_early=False,
                    total_test_cases=len(test_cases),
                )
                continue

            judge_result = judge_fn(
                question=result["question"],
                generated_answer=result["generated_answer"],
                document_context=context,
                expected_answer=result["expected_answer"],
                expected_pages=result["expected_pages"],
            )
            result["judge"] = judge_result
            if judge_result.get("evaluation_error"):
                result["evaluation_error"] = judge_result["evaluation_error"]
                diagnostics = judge_result.get("response_diagnostics", {})
                if diagnostics.get("http_status") == 429:
                    results.append(result)
                    save_checkpoint(
                        document_id,
                        results,
                        checkpoint_path,
                        stopped_early=True,
                        total_test_cases=len(test_cases),
                    )
                    stopped_early = True
                    break

        except Exception as error:
            result["evaluation_error"] = (
                f"Test case failure: {type(error).__name__}"
            )
            result["judge"] = {
                "scores": {},
                "explanations": {},
                "supporting_evidence": [],
                "overall_assessment": result["evaluation_error"],
                "unsupported_claims": [],
                "evaluation_error": result["evaluation_error"],
            }

        results.append(result)
        save_checkpoint(
            document_id,
            results,
            checkpoint_path,
            stopped_early=stopped_early,
            total_test_cases=len(test_cases),
        )

    return save_checkpoint(
        document_id,
        results,
        checkpoint_path,
        stopped_early=stopped_early,
        total_test_cases=len(test_cases),
    )


def print_report(report: dict[str, Any]) -> None:
    print("\nLLM-AS-A-JUDGE ANSWER EVALUATION")
    print(f"Document ID: {report['document_id']}")
    print(f"Test cases: {report['total_test_cases']}")
    print(f"Successful: {report['successful_evaluations']}")
    print(f"Failed: {report['failed_evaluations']}")
    print(f"Pending: {report['pending_evaluations']}")
    print(f"Failure rate: {report['failure_rate']:.1%}")
    if report.get("stopped_early"):
        print("Stopped early: HTTP 429 or rate-limit protection")
    print(
        "Successful-case average scores:",
        report["successful_case_average_scores"],
    )

    for result in report["results"]:
        print("\n" + "=" * 60)
        print(f"ID {result['id']} | {result['topic']}")
        print("Question:", result["question"])
        print("Generated answer:", result["generated_answer"])
        print("Expected answer:", result["expected_answer"])
        print("Retrieved source pages:", result["retrieved_source_pages"])
        print("Scores:", result["judge"].get("scores", {}))
        print("Explanations:", result["judge"].get("explanations", {}))
        print(
            "Unsupported claims:",
            result["judge"].get("unsupported_claims", []),
        )
        print("Evaluation error:", result["evaluation_error"])

    print("\nResults saved to:", RESULTS_FILE)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run live LLM-as-a-Judge answer evaluation"
    )
    parser.add_argument(
        "--document-id",
        default=os.getenv("DOCUMIND_DOCUMENT_ID"),
        help="Indexed ChromaDB document ID (or DOCUMIND_DOCUMENT_ID)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the checkpoint, skipping successful completed questions",
    )
    retry_group = parser.add_mutually_exclusive_group()
    retry_group.add_argument(
        "--retry-failed",
        action="store_true",
        help="With --resume, rerun failed questions only",
    )
    retry_group.add_argument(
        "--rerun-successful",
        action="store_true",
        help="With --resume, rerun successful questions only",
    )
    args = parser.parse_args()
    if not args.document_id or not args.document_id.strip():
        parser.error("--document-id or DOCUMIND_DOCUMENT_ID is required")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    if args.rerun_successful and not args.resume:
        parser.error("--rerun-successful requires --resume")
    report = run_evaluation(
        args.document_id,
        resume=args.resume,
        retry_failed=args.retry_failed,
        rerun_successful=args.rerun_successful,
    )
    print_report(report)


if __name__ == "__main__":
    main()
