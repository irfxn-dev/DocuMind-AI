from typing import Any, Callable, Mapping, Sequence
from unittest.mock import patch

from services import retrieval_service
from evaluation.retrieval_evaluation import (
    METRIC_KEYS,
    evaluate_retrieval_dataset,
)


ORIGINAL_QUERY_MODE = "original_query"
EXPANDED_QUERY_MODE = "expanded_query"
ABLATION_MODES = (ORIGINAL_QUERY_MODE, EXPANDED_QUERY_MODE)


def retrieve_for_mode(
    mode: str,
    question: str,
    document_id: str,
    top_k: int,
    search_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    search = search_fn or retrieval_service.search_documents
    arguments = {
        "question": question,
        "document_id": document_id,
        "top_k": top_k,
    }

    if mode == ORIGINAL_QUERY_MODE:
        with patch.object(
            retrieval_service,
            "expand_query",
            side_effect=lambda query: query,
        ):
            return search(**arguments)

    if mode == EXPANDED_QUERY_MODE:
        return search(**arguments)

    raise ValueError(f"Unknown query expansion mode: {mode}")


def run_query_expansion_ablation(
    document_id: str,
    test_cases: Sequence[Mapping[str, Any]],
    collection: Any,
    search_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    mode_results: dict[str, dict[str, Any]] = {}

    for mode in ABLATION_MODES:
        def mode_retriever(
            question: str,
            document_id: str,
            top_k: int,
        ) -> list[dict[str, Any]]:
            return retrieve_for_mode(
                mode,
                question,
                document_id,
                top_k,
                search_fn=search_fn,
            )

        mode_results[mode] = evaluate_retrieval_dataset(
            document_id=document_id,
            test_cases=test_cases,
            collection=collection,
            retrieve_fn=mode_retriever,
        )
        for test_case, question_result in zip(
            test_cases,
            mode_results[mode]["question_results"],
        ):
            question = test_case["question"]
            question_result["query_used"] = (
                question
                if mode == ORIGINAL_QUERY_MODE
                else retrieval_service.expand_query(question)
            )

    metric_comparison = {
        metric: {
            ORIGINAL_QUERY_MODE: mode_results[ORIGINAL_QUERY_MODE][
                "overall_metrics"
            ][metric],
            EXPANDED_QUERY_MODE: mode_results[EXPANDED_QUERY_MODE][
                "overall_metrics"
            ][metric],
            "expanded_minus_original": round(
                mode_results[EXPANDED_QUERY_MODE]["overall_metrics"][metric]
                - mode_results[ORIGINAL_QUERY_MODE]["overall_metrics"][metric],
                4,
            ),
        }
        for metric in METRIC_KEYS
    }

    original_by_id = {
        result["question_id"]: result
        for result in mode_results[ORIGINAL_QUERY_MODE]["question_results"]
    }
    expanded_by_id = {
        result["question_id"]: result
        for result in mode_results[EXPANDED_QUERY_MODE]["question_results"]
    }

    question_comparisons = []
    for test_case in test_cases:
        question_id = test_case["id"]
        original = original_by_id[question_id]
        expanded = expanded_by_id[question_id]
        question_comparisons.append({
            "question_id": question_id,
            "topic": test_case.get("topic"),
            "question": test_case["question"],
            "original_query_text": test_case["question"],
            "expanded_query_text": retrieval_service.expand_query(
                test_case["question"]
            ),
            "expected_pages": sorted(set(test_case["expected_pages"])),
            ORIGINAL_QUERY_MODE: {
                "retrieved_pages": original["unique_retrieved_pages"],
                "metrics": original["metrics"],
            },
            EXPANDED_QUERY_MODE: {
                "retrieved_pages": expanded["unique_retrieved_pages"],
                "metrics": expanded["metrics"],
            },
            "metric_deltas_expanded_minus_original": {
                metric: round(
                    expanded["metrics"][metric]
                    - original["metrics"][metric],
                    4,
                )
                for metric in METRIC_KEYS
            },
        })

    return {
        "document_id": document_id,
        "source_filename": mode_results[ORIGINAL_QUERY_MODE][
            "source_filename"
        ],
        "evaluation_question_count": len(test_cases),
        "retrieval_top_k": 5,
        "metric_unit": "unique source pages from the retrieved top-five chunks",
        "mode_results": mode_results,
        "metric_comparison": metric_comparison,
        "question_comparisons": question_comparisons,
    }
