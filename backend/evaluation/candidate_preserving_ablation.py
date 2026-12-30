import math
from typing import Any, Callable, Mapping, Sequence

from evaluation.query_expansion_ablation import (
    EXPANDED_QUERY_MODE,
    ORIGINAL_QUERY_MODE,
    retrieve_for_mode,
)
from evaluation.retrieval_evaluation import (
    METRIC_KEYS,
    TOP_K,
    calculate_page_metrics,
    validate_indexed_document,
)
from services import retrieval_service


MAX_RRF_STRATEGY = "max_rrf"
SUM_RRF_STRATEGY = "sum_rrf"
ORIGINAL_PRIMARY_STRATEGY = "original_rrf_primary"
RANKING_STRATEGIES = (
    MAX_RRF_STRATEGY,
    SUM_RRF_STRATEGY,
    ORIGINAL_PRIMARY_STRATEGY,
)


def build_chunk_id_lookup(
    indexed_ids: Sequence[str],
    metadatas: Sequence[Mapping[str, Any] | None],
) -> dict[tuple[int, int], str]:
    if len(indexed_ids) != len(metadatas):
        raise ValueError("Indexed IDs and metadata must have matching lengths")

    lookup: dict[tuple[int, int], str] = {}
    for chunk_id, metadata in zip(indexed_ids, metadatas):
        if metadata is None:
            raise ValueError("Indexed chunk is missing metadata")
        page = metadata.get("page")
        chunk_index = metadata.get("chunk_index")
        if (
            not isinstance(page, int)
            or isinstance(page, bool)
            or not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
        ):
            raise ValueError(
                "Indexed chunks require integer page and chunk_index metadata"
            )
        key = (page, chunk_index)
        if key in lookup:
            raise ValueError(
                "Cannot uniquely map retrieval results to Chroma IDs: "
                f"duplicate page/chunk_index {key}"
            )
        lookup[key] = chunk_id
    return lookup


def _score(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number or None") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number or None")
    return result


def _normalize_mode_candidates(
    chunks: Sequence[Mapping[str, Any]],
    mode: str,
    chunk_id_by_location: Mapping[tuple[int, int], str],
) -> list[dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}
    for rank, chunk in enumerate(chunks[:TOP_K], start=1):
        page = chunk.get("page")
        chunk_index = chunk.get("chunk_index")
        if (
            not isinstance(page, int)
            or isinstance(page, bool)
            or not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
        ):
            raise ValueError(
                "Retrieved candidates require integer page and chunk_index"
            )
        location = (page, chunk_index)
        if location not in chunk_id_by_location:
            raise ValueError(
                f"Retrieved candidate {location} is absent from indexed metadata"
            )
        chunk_id = chunk_id_by_location[location]
        candidate = candidates.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "page": page,
                "chunk_index": chunk_index,
                "original_query": None,
                "expanded_query": None,
            },
        )
        if (candidate["page"], candidate["chunk_index"]) != location:
            raise ValueError(f"Chroma ID {chunk_id} has conflicting metadata")
        if candidate[mode] is None:
            rrf_score = _score(chunk.get("rrf_score"), "rrf_score")
            if rrf_score is None:
                raise ValueError("Retrieved candidates require an RRF score")
            candidate[mode] = {
                "rank": rank,
                "bm25_score": _score(chunk.get("bm25_score"), "bm25_score"),
                "semantic_distance": _score(
                    chunk.get("distance"),
                    "distance",
                ),
                "rrf_score": rrf_score,
            }
    return list(candidates.values())


def merge_candidates(
    original_chunks: Sequence[Mapping[str, Any]],
    expanded_chunks: Sequence[Mapping[str, Any]],
    chunk_id_by_location: Mapping[tuple[int, int], str],
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for mode, chunks in (
        (ORIGINAL_QUERY_MODE, original_chunks),
        (EXPANDED_QUERY_MODE, expanded_chunks),
    ):
        for candidate in _normalize_mode_candidates(
            chunks,
            mode,
            chunk_id_by_location,
        ):
            chunk_id = candidate["chunk_id"]
            existing = merged.get(chunk_id)
            if existing is None:
                merged[chunk_id] = candidate
                continue
            if (
                existing["page"] != candidate["page"]
                or existing["chunk_index"] != candidate["chunk_index"]
            ):
                raise ValueError(f"Chroma ID {chunk_id} has conflicting metadata")
            existing[mode] = candidate[mode]
    return list(merged.values())


def rank_candidates(
    candidates: Sequence[Mapping[str, Any]],
    strategy: str,
) -> list[dict[str, Any]]:
    if strategy not in RANKING_STRATEGIES:
        raise ValueError(f"Unknown candidate ranking strategy: {strategy}")

    ranked = [dict(candidate) for candidate in candidates]
    for candidate in ranked:
        original = candidate[ORIGINAL_QUERY_MODE]
        expanded = candidate[EXPANDED_QUERY_MODE]
        original_score = (
            original["rrf_score"] if original is not None else 0.0
        )
        expanded_score = (
            expanded["rrf_score"] if expanded is not None else 0.0
        )
        if strategy == MAX_RRF_STRATEGY:
            candidate["ranking_score"] = max(original_score, expanded_score)
        elif strategy == SUM_RRF_STRATEGY:
            candidate["ranking_score"] = original_score + expanded_score
        else:
            candidate["ranking_score"] = original_score
        candidate["tie_break_score"] = expanded_score

    if strategy == ORIGINAL_PRIMARY_STRATEGY:
        ranked.sort(
            key=lambda candidate: (
                -candidate["ranking_score"],
                -candidate["tie_break_score"],
                candidate["chunk_id"],
            )
        )
    else:
        ranked.sort(
            key=lambda candidate: (
                -candidate["ranking_score"],
                candidate["chunk_id"],
            )
        )

    for rank, candidate in enumerate(ranked, start=1):
        candidate["rank"] = rank
    return ranked


def _ranked_metrics(
    ranked_candidates: Sequence[Mapping[str, Any]],
    expected_pages: Sequence[int],
) -> dict[str, float]:
    metrics = calculate_page_metrics(
        ranked_candidates[:TOP_K],
        expected_pages,
        k=TOP_K,
    )
    return {
        key: metrics[key]
        for key in METRIC_KEYS
    }


def run_candidate_preserving_ablation(
    document_id: str,
    test_cases: Sequence[Mapping[str, Any]],
    collection: Any,
    search_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if not test_cases:
        raise ValueError("The evaluation dataset must not be empty")

    indexed = collection.get(
        where={"document_id": document_id},
        include=["metadatas"],
    )
    indexed_ids = indexed.get("ids") or []
    metadatas = indexed.get("metadatas") or []
    validate_indexed_document(document_id, indexed_ids, metadatas)
    chunk_id_by_location = build_chunk_id_lookup(indexed_ids, metadatas)

    question_results: list[dict[str, Any]] = []
    strategy_metric_totals = {
        strategy: {metric: 0.0 for metric in METRIC_KEYS}
        for strategy in RANKING_STRATEGIES
    }

    for test_case in test_cases:
        question = test_case["question"]
        original_chunks = retrieve_for_mode(
            ORIGINAL_QUERY_MODE,
            question,
            document_id,
            TOP_K,
            search_fn=search_fn,
        )
        expanded_chunks = retrieve_for_mode(
            EXPANDED_QUERY_MODE,
            question,
            document_id,
            TOP_K,
            search_fn=search_fn,
        )
        if not isinstance(original_chunks, list) or not isinstance(
            expanded_chunks,
            list,
        ):
            raise TypeError("Retrieval service must return lists of candidates")

        original_candidates = _normalize_mode_candidates(
            original_chunks,
            ORIGINAL_QUERY_MODE,
            chunk_id_by_location,
        )
        expanded_candidates = _normalize_mode_candidates(
            expanded_chunks,
            EXPANDED_QUERY_MODE,
            chunk_id_by_location,
        )
        merged_candidates = merge_candidates(
            original_chunks,
            expanded_chunks,
            chunk_id_by_location,
        )
        expected_pages = test_case["expected_pages"]
        strategy_results: dict[str, Any] = {}
        for strategy in RANKING_STRATEGIES:
            ranked = rank_candidates(merged_candidates, strategy)
            metrics = _ranked_metrics(ranked, expected_pages)
            for metric in METRIC_KEYS:
                strategy_metric_totals[strategy][metric] += metrics[metric]
            strategy_results[strategy] = {
                "metrics": metrics,
                "top_5": ranked[:TOP_K],
                "ranked_candidates": ranked,
            }

        question_results.append({
            "question_id": test_case["id"],
            "topic": test_case.get("topic"),
            "question": question,
            "expected_pages": sorted(set(expected_pages)),
            "original_candidates": original_candidates,
            "expanded_candidates": expanded_candidates,
            "merged_candidate_count": len(merged_candidates),
            "merged_candidates": merged_candidates,
            "candidate_union_pages": sorted({
                candidate["page"] for candidate in merged_candidates
            }),
            "strategy_results": strategy_results,
        })

    overall_metrics = {
        strategy: {
            metric: round(
                strategy_metric_totals[strategy][metric] / len(question_results),
                4,
            )
            for metric in METRIC_KEYS
        }
        for strategy in RANKING_STRATEGIES
    }
    return {
        "document_id": document_id,
        "source_filename": "1706.03762v7.pdf",
        "indexed_chunk_count": len(indexed_ids),
        "evaluation_question_count": len(question_results),
        "retrieval_top_k_per_query": TOP_K,
        "maximum_merged_candidate_count": TOP_K * 2,
        "rrf_constant": 60,
        "candidate_identity": "unique ChromaDB chunk ID",
        "metric_unit": "unique source pages from the ranked merged top five",
        "overall_metrics": overall_metrics,
        "question_results": question_results,
    }
