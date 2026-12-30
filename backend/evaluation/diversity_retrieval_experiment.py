import hashlib
import math
from typing import Any, Callable, Mapping, Sequence

from evaluation.chunk_level_retrieval_analysis import (
    duplicate_page_concentration,
)
from evaluation.retrieval_evaluation import (
    METRIC_KEYS,
    SOURCE_FILENAME,
    TOP_K,
    calculate_page_metrics,
)


RRF_CONSTANT = 60
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
MMR_LAMBDA_VALUES = (0.5, 0.7, 0.9)
EXISTING_CHUNK_CONFIG = "existing_4000_200"
SMALL_CHUNK_CONFIG = "smaller_1000_200"
CANDIDATE_POOL_SIZE = 10


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_experiment_source(
    source_results: Mapping[str, Any],
    test_cases: Sequence[Mapping[str, Any]],
) -> None:
    source_document_id = source_results.get("document_id")
    if (
        not isinstance(source_document_id, str)
        or not source_document_id.strip()
    ):
        raise ValueError("Source results must include a non-empty document ID")
    if source_results.get("source_filename") != SOURCE_FILENAME:
        raise ValueError("Source results do not match the expected source PDF")
    if source_results.get("evaluation_question_count") != len(test_cases):
        raise ValueError("Source results and dataset question counts differ")
    if source_results.get("rrf_constant") != RRF_CONSTANT:
        raise ValueError("Source results use an unexpected RRF constant")
    if source_results.get("embedding_model") != EMBEDDING_MODEL:
        raise ValueError("Source results use an unexpected embedding model")
    current_config = source_results["current_index"]["runtime_splitter_defaults"]
    if (
        current_config.get("chunk_size") != 4000
        or current_config.get("chunk_overlap") != 200
    ):
        raise ValueError("Existing chunk configuration is not 4000/200")
    small_config = source_results["smaller_chunk_experiment"]
    if (
        small_config.get("chunk_size") != 1000
        or small_config.get("chunk_overlap") != 200
    ):
        raise ValueError("Smaller chunk configuration is not 1000/200")

    source_questions = {
        int(question["question_id"]): question
        for question in source_results.get("question_results", [])
    }
    dataset_questions = {
        int(question["id"]): question
        for question in test_cases
    }
    if source_questions.keys() != dataset_questions.keys():
        raise ValueError("Source results and dataset question IDs differ")
    for question_id, test_case in dataset_questions.items():
        saved = source_questions[question_id]
        if (
            saved["question"] != test_case["question"]
            or saved["expected_pages"] != sorted(set(test_case["expected_pages"]))
        ):
            raise ValueError(
                f"Question or expected-page labels differ for Q{question_id}"
            )


def _finite_score(candidate: Mapping[str, Any], key: str) -> float:
    try:
        score = float(candidate[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Candidate requires numeric {key}") from error
    if not math.isfinite(score):
        raise ValueError(f"Candidate {key} must be finite")
    return score


def extract_candidate_pools(
    source_results: Mapping[str, Any],
    chunk_configuration: str,
) -> list[dict[str, Any]]:
    if chunk_configuration not in (
        EXISTING_CHUNK_CONFIG,
        SMALL_CHUNK_CONFIG,
    ):
        raise ValueError(f"Unknown chunk configuration: {chunk_configuration}")

    if chunk_configuration == EXISTING_CHUNK_CONFIG:
        chunks_by_id = {
            chunk["chunk_id"]: chunk
            for chunk in source_results["current_index"]["chunk_records"]
        }

    question_pools: list[dict[str, Any]] = []
    for question in source_results["question_results"]:
        if chunk_configuration == EXISTING_CHUNK_CONFIG:
            retrieved = question["expanded_query"]["ranked_top_10_chunks"]
        else:
            retrieved = question["smaller_chunks"]["expanded_query"]["top_10"]

        candidates: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for item in retrieved[:CANDIDATE_POOL_SIZE]:
            chunk_id = str(item["chunk_id"])
            if chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID {chunk_id} in Q{question['question_id']} "
                    f"candidate pool"
                )
            seen_ids.add(chunk_id)
            if chunk_configuration == EXISTING_CHUNK_CONFIG:
                indexed = chunks_by_id.get(chunk_id)
                if indexed is None:
                    raise ValueError(
                        f"Candidate chunk ID {chunk_id} is absent from index data"
                    )
                text = str(indexed["full_text"])
                if len(text) != item["character_count"]:
                    raise ValueError(
                        f"Text length mismatch for indexed chunk {chunk_id}"
                    )
            else:
                text = str(item["text"])
                if len(text) != item["character_count"]:
                    raise ValueError(
                        f"Text length mismatch for experimental chunk {chunk_id}"
                    )

            candidates.append({
                "chunk_id": chunk_id,
                "page": int(item["page"]),
                "chunk_index": int(item["chunk_index"]),
                "rrf_rank": int(item["rank"]),
                "rrf_score": _finite_score(item, "rrf_score"),
                "bm25_score": _finite_score(item, "bm25_score"),
                "semantic_distance": (
                    float(item["semantic_distance"])
                    if item.get("semantic_distance") is not None
                    else None
                ),
                "bm25_rank": item.get("bm25_rank"),
                "semantic_rank": item.get("semantic_rank"),
                "character_count": len(text),
                "text": text,
            })
        if not candidates:
            raise ValueError(
                f"No retrieval candidates for Q{question['question_id']}"
            )
        question_pools.append({
            "question_id": int(question["question_id"]),
            "topic": question.get("topic"),
            "question": question["question"],
            "query": question["expanded_query"]["query"],
            "expected_pages": sorted(set(question["expected_pages"])),
            "candidates": candidates,
        })
    return question_pools


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    if len(left) != len(right) or len(left) == 0:
        raise ValueError("Embedding vectors must have equal non-zero lengths")
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(value) ** 2 for value in left))
    right_norm = math.sqrt(sum(float(value) ** 2 for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Embedding vectors must not have zero norm")
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))


def normalize_relevance_scores(
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    if not candidates:
        return {}
    scores = {
        str(candidate["chunk_id"]): _finite_score(candidate, "rrf_score")
        for candidate in candidates
    }
    minimum = min(scores.values())
    maximum = max(scores.values())
    if maximum == minimum:
        return {chunk_id: 1.0 for chunk_id in scores}
    return {
        chunk_id: (score - minimum) / (maximum - minimum)
        for chunk_id, score in scores.items()
    }


def normalize_cosine_similarity(similarity: float) -> float:
    if not math.isfinite(similarity):
        raise ValueError("Cosine similarity must be finite")
    return max(0.0, min(1.0, similarity))


def mmr_score(
    relevance: float,
    maximum_similarity_to_selected: float,
    lambda_value: float,
) -> float:
    if not 0.0 <= lambda_value <= 1.0:
        raise ValueError("MMR lambda must be between 0 and 1")
    if not 0.0 <= relevance <= 1.0:
        raise ValueError("Normalized relevance must be between 0 and 1")
    if not 0.0 <= maximum_similarity_to_selected <= 1.0:
        raise ValueError("Normalized similarity must be between 0 and 1")
    return (
        lambda_value * relevance
        - (1.0 - lambda_value) * maximum_similarity_to_selected
    )


def _stable_rrf_order(
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return sorted(
        (dict(candidate) for candidate in candidates),
        key=lambda candidate: (
            -_finite_score(candidate, "rrf_score"),
            int(candidate["rrf_rank"]),
            str(candidate["chunk_id"]),
        ),
    )


def standard_rrf_selection(
    candidates: Sequence[Mapping[str, Any]],
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    return [
        {
            **candidate,
            "selected_rank": rank,
            "selection_score": candidate["rrf_score"],
        }
        for rank, candidate in enumerate(
            _stable_rrf_order(candidates)[:top_k],
            start=1,
        )
    ]


def page_diversity_selection(
    candidates: Sequence[Mapping[str, Any]],
    max_per_page: int,
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    if max_per_page <= 0:
        raise ValueError("max_per_page must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    remaining = _stable_rrf_order(candidates)
    selected: list[dict[str, Any]] = []
    page_counts: dict[int, int] = {}
    while remaining and len(selected) < top_k:
        eligible = [
            item
            for item in remaining
            if page_counts.get(int(item["page"]), 0) < max_per_page
        ]
        quota_relaxed = not eligible
        pool = eligible if eligible else remaining
        chosen = pool[0]
        remaining.remove(chosen)
        page = int(chosen["page"])
        page_counts[page] = page_counts.get(page, 0) + 1
        selected.append({
            **chosen,
            "selected_rank": len(selected) + 1,
            "selection_score": chosen["rrf_score"],
            "quota_relaxed": quota_relaxed,
        })
    return selected


def maximal_marginal_relevance_selection(
    candidates: Sequence[Mapping[str, Any]],
    embeddings_by_id: Mapping[str, Sequence[float]],
    lambda_value: float,
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    if not 0.0 <= lambda_value <= 1.0:
        raise ValueError("MMR lambda must be between 0 and 1")
    if not candidates or top_k <= 0:
        return []

    remaining = _stable_rrf_order(candidates)
    relevance = normalize_relevance_scores(remaining)
    for candidate in remaining:
        chunk_id = str(candidate["chunk_id"])
        if chunk_id not in embeddings_by_id:
            raise ValueError(f"Missing embedding for candidate {chunk_id}")

    selected: list[dict[str, Any]] = []
    while remaining and len(selected) < top_k:
        best: dict[str, Any] | None = None
        best_score = float("-inf")
        best_similarity = 0.0
        for candidate in remaining:
            chunk_id = str(candidate["chunk_id"])
            if selected:
                maximum_similarity = max(
                    normalize_cosine_similarity(cosine_similarity(
                        embeddings_by_id[chunk_id],
                        embeddings_by_id[str(chosen["chunk_id"])],
                    ))
                    for chosen in selected
                )
            else:
                maximum_similarity = 0.0
            score = mmr_score(
                relevance[chunk_id],
                maximum_similarity,
                lambda_value,
            )
            if best is None or score > best_score:
                best = candidate
                best_score = score
                best_similarity = maximum_similarity
        if best is None:
            break
        remaining.remove(best)
        selected.append({
            **best,
            "selected_rank": len(selected) + 1,
            "normalized_relevance": relevance[str(best["chunk_id"])],
            "maximum_normalized_similarity_to_selected": best_similarity,
            "selection_score": best_score,
        })
    return selected


def _calculate_strategy_metrics(
    ranked: Sequence[Mapping[str, Any]],
    expected_pages: Sequence[int],
) -> dict[str, Any]:
    metrics = calculate_page_metrics(
        ranked[:TOP_K],
        expected_pages,
        k=TOP_K,
    )
    duplicate_stats = duplicate_page_concentration(ranked, TOP_K)
    return {
        **{key: metrics[key] for key in METRIC_KEYS},
        "duplicate_page_slots": duplicate_stats["duplicate_page_slots"],
        "has_duplicate_pages": duplicate_stats["duplicate_page_slots"] > 0,
        "unique_pages_top_5": duplicate_stats["unique_pages"],
        "page_frequencies_top_5": duplicate_stats["page_frequencies"],
    }


def _strategy_rankings(
    candidates: Sequence[Mapping[str, Any]],
    embeddings_by_id: Mapping[str, Sequence[float]],
) -> dict[str, list[dict[str, Any]]]:
    rankings = {
        "standard_rrf": standard_rrf_selection(candidates),
        "page_diversity_max_1_per_page": page_diversity_selection(
            candidates,
            max_per_page=1,
        ),
        "page_diversity_max_2_per_page": page_diversity_selection(
            candidates,
            max_per_page=2,
        ),
    }
    for lambda_value in MMR_LAMBDA_VALUES:
        key = f"mmr_lambda_{lambda_value:.1f}"
        rankings[key] = maximal_marginal_relevance_selection(
            candidates,
            embeddings_by_id,
            lambda_value,
        )
    return rankings


def _summarize_config(
    question_results: Sequence[Mapping[str, Any]],
    strategy_keys: Sequence[str],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    denominator = len(question_results)
    for strategy in strategy_keys:
        metrics = [
            result["strategies"][strategy]["metrics"]
            for result in question_results
        ]
        summary[strategy] = {
            metric: round(
                sum(item[metric] for item in metrics) / denominator,
                4,
            )
            for metric in METRIC_KEYS
        }
        duplicate_slots = sum(
            item["duplicate_page_slots"] for item in metrics
        )
        summary[strategy].update({
            "duplicate_page_slots": duplicate_slots,
            "top_5_slots_total": denominator * TOP_K,
            "duplicate_slot_rate": round(
                duplicate_slots / (denominator * TOP_K),
                4,
            ),
            "questions_with_duplicate_pages": sum(
                item["has_duplicate_pages"] for item in metrics
            ),
            "mean_unique_pages_top_5": round(
                sum(item["unique_pages_top_5"] for item in metrics)
                / denominator,
                4,
            ),
        })
    return summary


def evaluate_chunk_configuration(
    question_pools: Sequence[Mapping[str, Any]],
    embeddings_by_id: Mapping[str, Sequence[float]],
    chunk_configuration: str,
) -> dict[str, Any]:
    strategy_keys = (
        "standard_rrf",
        "page_diversity_max_1_per_page",
        "page_diversity_max_2_per_page",
        *(f"mmr_lambda_{value:.1f}" for value in MMR_LAMBDA_VALUES),
    )
    question_results: list[dict[str, Any]] = []
    for question in question_pools:
        candidates = question["candidates"]
        rankings = _strategy_rankings(candidates, embeddings_by_id)
        strategies = {}
        for strategy in strategy_keys:
            ranked = rankings[strategy]
            strategies[strategy] = {
                "metrics": _calculate_strategy_metrics(
                    ranked,
                    question["expected_pages"],
                ),
                "top_5": ranked,
            }
        question_results.append({
            "question_id": question["question_id"],
            "topic": question["topic"],
            "question": question["question"],
            "query": question["query"],
            "expected_pages": question["expected_pages"],
            "candidate_pool_size": len(candidates),
            "candidate_pool": [
                {
                    key: value
                    for key, value in candidate.items()
                    if key != "text"
                }
                for candidate in candidates
            ],
            "strategies": strategies,
        })

    return {
        "chunk_configuration": chunk_configuration,
        "candidate_pool_size_per_question": CANDIDATE_POOL_SIZE,
        "strategy_metrics": _summarize_config(
            question_results,
            strategy_keys,
        ),
        "question_results": question_results,
    }


def _embed_candidate_pools(
    question_pools: Sequence[Mapping[str, Any]],
    embedding_function: Callable[[Sequence[str]], Sequence[Sequence[float]]],
) -> dict[str, list[float]]:
    text_by_id: dict[str, str] = {}
    for question in question_pools:
        for candidate in question["candidates"]:
            chunk_id = str(candidate["chunk_id"])
            text = str(candidate["text"])
            previous = text_by_id.setdefault(chunk_id, text)
            if previous != text:
                raise ValueError(f"Chunk ID {chunk_id} has conflicting text")

    sorted_ids = sorted(text_by_id)
    vectors = embedding_function([text_by_id[chunk_id] for chunk_id in sorted_ids])
    if len(vectors) != len(sorted_ids):
        raise ValueError("Embedding function returned the wrong vector count")
    embeddings_by_id: dict[str, list[float]] = {}
    for chunk_id, vector in zip(sorted_ids, vectors):
        normalized_vector = [float(value) for value in vector]
        if len(normalized_vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSIONS}-dimension embeddings; "
                f"got {len(normalized_vector)} for {chunk_id}"
            )
        if any(not math.isfinite(value) for value in normalized_vector):
            raise ValueError(f"Non-finite embedding value for {chunk_id}")
        embeddings_by_id[chunk_id] = normalized_vector
    return embeddings_by_id


def run_diversity_retrieval_experiment(
    source_results: Mapping[str, Any],
    test_cases: Sequence[Mapping[str, Any]],
    embedding_function: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    source_results_sha256: str,
    dataset_sha256: str,
) -> dict[str, Any]:
    validate_experiment_source(source_results, test_cases)
    configurations = {}
    for chunk_configuration in (
        EXISTING_CHUNK_CONFIG,
        SMALL_CHUNK_CONFIG,
    ):
        candidate_pools = extract_candidate_pools(
            source_results,
            chunk_configuration,
        )
        embeddings = _embed_candidate_pools(
            candidate_pools,
            embedding_function,
        )
        configurations[chunk_configuration] = evaluate_chunk_configuration(
            candidate_pools,
            embeddings,
            chunk_configuration,
        )

    return {
        "document_id": source_results["document_id"],
        "source_filename": SOURCE_FILENAME,
        "evaluation_question_count": len(test_cases),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "semantic_similarity": {
            "metric": "cosine",
            "normalization": "clip(cosine_similarity, 0, 1); negative similarity contributes zero redundancy",
        },
        "rrf_constant": RRF_CONSTANT,
        "candidate_generation": (
            "Existing Experiment C query-expanded RRF top 10 for each "
            "question and chunk configuration; all strategies rerank the same "
            "candidate pool."
        ),
        "mmr_formula": (
            "MMR(c) = lambda * relevance_norm(c) - (1 - lambda) * "
            "max_{s in selected} cosine_similarity_norm(c, s); the "
            "redundancy term is 0 for the first selection."
        ),
        "relevance_normalization": (
            "Per question, min-max normalize candidate RRF scores to [0, 1]; "
            "if all scores are equal, assign relevance 1 to all."
        ),
        "mmr_lambda_values": list(MMR_LAMBDA_VALUES),
        "page_diversity_policy": (
            "Greedily choose the highest-RRF candidate whose page is below "
            "the configured cap. Deferred candidates remain in the pool and "
            "are selected if no eligible page remains before top five fills."
        ),
        "metric_unit": "unique expected/retrieved pages among top-five chunks",
        "source_results_sha256": source_results_sha256,
        "dataset_sha256": dataset_sha256,
        "chunk_configurations": configurations,
    }


def recommend_configuration(results: Mapping[str, Any]) -> dict[str, Any]:
    recommendations = []
    for chunk_configuration, config_results in results[
        "chunk_configurations"
    ].items():
        metrics = config_results["strategy_metrics"]
        baseline = metrics["standard_rrf"]
        baseline_recall = baseline["recall_at_5"]
        baseline_duplicates = baseline["duplicate_page_slots"]
        eligible = []
        for strategy, values in metrics.items():
            if strategy == "standard_rrf":
                continue
            if (
                values["recall_at_5"] >= baseline_recall
                and values["duplicate_page_slots"] < baseline_duplicates
            ):
                eligible.append((strategy, values))
        if eligible:
            strategy, values = max(
                eligible,
                key=lambda item: (
                    -item[1]["duplicate_page_slots"],
                    item[1]["recall_at_5"],
                    item[1]["mrr"],
                    item[1]["precision_at_5"],
                ),
            )
            recommendations.append({
                "chunk_configuration": chunk_configuration,
                "strategy": strategy,
                "recall_at_5": values["recall_at_5"],
                "baseline_recall_at_5": baseline_recall,
                "duplicate_page_slots": values["duplicate_page_slots"],
                "baseline_duplicate_page_slots": baseline_duplicates,
                "duplicate_slots_reduced": (
                    baseline_duplicates - values["duplicate_page_slots"]
                ),
                "mrr": values["mrr"],
                "precision_at_5": values["precision_at_5"],
            })
    if not recommendations:
        return {
            "status": "no_strategy_meets_both_conditions",
            "conditions": (
                "Lower aggregate duplicate-page slots than standard RRF "
                "without lowering Recall@5 within the same chunk configuration."
            ),
            "recommendations": [],
        }
    best = max(
        recommendations,
        key=lambda item: (
            item["duplicate_slots_reduced"],
            item["recall_at_5"],
            item["mrr"],
            item["precision_at_5"],
        ),
    )
    return {
        "status": "measured_tradeoff_candidate_found",
        "selection_priority": (
            "Maximize duplicate-slot reduction while preserving baseline "
            "Recall@5; use Recall@5, MRR, then Precision@5 as tie-breakers."
        ),
        "best_configuration": best,
        "per_chunk_configuration_candidates": recommendations,
    }
