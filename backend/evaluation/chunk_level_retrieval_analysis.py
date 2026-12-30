import math
import statistics
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, Mapping, Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from evaluation.query_expansion_ablation import (
    EXPANDED_QUERY_MODE,
    ORIGINAL_QUERY_MODE,
    retrieve_for_mode,
)
from evaluation.retrieval_evaluation import (
    METRIC_KEYS,
    SOURCE_FILENAME,
    TOP_K,
    calculate_page_metrics,
    validate_indexed_document,
)
from services import retrieval_service


SMALL_CHUNK_SIZE = 1000
SMALL_CHUNK_OVERLAP = 200
RRF_CONSTANT = 60
ANALYSIS_RANK_CUTOFF = 10
TEXT_EXCERPT_LENGTH = 360
CHUNK_SEPARATORS = ["\n\n", "\n", " ", ""]


def chunk_length_statistics(
    chunks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    lengths = sorted(len(str(chunk["text"])) for chunk in chunks)
    if not lengths:
        raise ValueError("Cannot calculate chunk statistics for empty input")
    p90_index = max(0, math.ceil(len(lengths) * 0.9) - 1)
    return {
        "chunk_count": len(lengths),
        "total_characters": sum(lengths),
        "minimum_characters": lengths[0],
        "median_characters": statistics.median(lengths),
        "mean_characters": round(statistics.mean(lengths), 2),
        "p90_characters": lengths[p90_index],
        "maximum_characters": lengths[-1],
        "length_buckets": {
            "0_1000": sum(length <= 1000 for length in lengths),
            "1001_2000": sum(1000 < length <= 2000 for length in lengths),
            "2001_3000": sum(2000 < length <= 3000 for length in lengths),
            "3001_plus": sum(length > 3000 for length in lengths),
        },
    }


def longest_suffix_prefix_overlap(
    left: str,
    right: str,
    maximum_overlap: int = 4000,
) -> int:
    limit = min(len(left), len(right), maximum_overlap)
    for overlap in range(limit, 0, -1):
        if left[-overlap:] == right[:overlap]:
            return overlap
    return 0


def duplicate_page_concentration(
    retrieved_chunks: Sequence[Mapping[str, Any]],
    cutoff: int = TOP_K,
) -> dict[str, Any]:
    pages = [
        chunk.get("page")
        for chunk in retrieved_chunks[:cutoff]
        if isinstance(chunk.get("page"), int)
        and not isinstance(chunk.get("page"), bool)
    ]
    counts = Counter(pages)
    duplicate_slots = len(pages) - len(counts)
    return {
        "cutoff": cutoff,
        "retrieved_chunk_slots": len(pages),
        "unique_pages": len(counts),
        "duplicate_page_slots": duplicate_slots,
        "duplicate_slot_rate": round(
            duplicate_slots / cutoff,
            4,
        ),
        "page_frequencies": {
            str(page): count
            for page, count in sorted(counts.items())
        },
    }


def _text_excerpt(text: str, limit: int = TEXT_EXCERPT_LENGTH) -> str:
    normalized = " ".join(text.split())
    return normalized[:limit] + ("..." if len(normalized) > limit else "")


def _expected_answer_term_coverage(
    expected_answer: str,
    text: str,
) -> dict[str, Any]:
    terms = {
        token
        for token in retrieval_service.tokenize(expected_answer)
        if len(token) >= 3
    }
    text_terms = set(retrieval_service.tokenize(text))
    matched = sorted(terms & text_terms)
    return {
        "matched_terms": matched,
        "matched_term_count": len(matched),
        "expected_term_count": len(terms),
        "coverage": round(len(matched) / len(terms), 4) if terms else 0.0,
    }


def reconstruct_page_texts(
    indexed_chunks: Sequence[Mapping[str, Any]],
    maximum_overlap: int = 4000,
) -> tuple[dict[int, str], dict[int, list[str]], dict[str, int]]:
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for chunk in indexed_chunks:
        grouped[int(chunk["page"])].append(chunk)

    page_texts: dict[int, str] = {}
    source_ids: dict[int, list[str]] = {}
    overlaps: dict[str, int] = {}
    for page, page_chunks in grouped.items():
        ordered = sorted(page_chunks, key=lambda chunk: chunk["chunk_index"])
        text = str(ordered[0]["text"])
        source_ids[page] = [str(ordered[0]["chunk_id"])]
        for previous, current in zip(ordered, ordered[1:]):
            current_text = str(current["text"])
            overlap = longest_suffix_prefix_overlap(
                text,
                current_text,
                maximum_overlap=maximum_overlap,
            )
            overlaps[f"{page}:{current['chunk_index']}"] = overlap
            text += current_text[overlap:]
            source_ids[page].append(str(current["chunk_id"]))
        page_texts[page] = text
    return page_texts, source_ids, overlaps


def build_smaller_chunks(
    page_texts: Mapping[int, str],
    source_chunk_ids_by_page: Mapping[int, Sequence[str]],
    chunk_size: int = SMALL_CHUNK_SIZE,
    chunk_overlap: int = SMALL_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Require chunk_size > chunk_overlap >= 0")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=CHUNK_SEPARATORS,
    )
    smaller_chunks: list[dict[str, Any]] = []
    for page in sorted(page_texts):
        for index, text in enumerate(splitter.split_text(page_texts[page])):
            smaller_chunks.append({
                "chunk_id": f"small:{page}:{index}",
                "page": page,
                "chunk_index": index,
                "text": text,
                "character_count": len(text),
                "source_chunk_ids": list(source_chunk_ids_by_page[page]),
            })
    return smaller_chunks


def cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) == 0:
        raise ValueError("Embedding vectors must have equal non-zero lengths")
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(value) ** 2 for value in left))
    right_norm = math.sqrt(sum(float(value) ** 2 for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Embedding vectors must not have zero norm")
    return 1.0 - dot / (left_norm * right_norm)


def retrieve_smaller_chunks(
    query: str,
    chunks: Sequence[Mapping[str, Any]],
    chunk_embeddings: Sequence[Sequence[float]],
    query_embedding: Sequence[float],
    return_count: int = ANALYSIS_RANK_CUTOFF,
) -> list[dict[str, Any]]:
    if len(chunks) != len(chunk_embeddings):
        raise ValueError("Each smaller chunk must have one embedding")
    if not chunks:
        return []

    corpus = [
        retrieval_service.tokenize(str(chunk["text"]))
        for chunk in chunks
    ]
    query_tokens = retrieval_service.tokenize(query)
    bm25_scores = BM25Okapi(corpus).get_scores(query_tokens)
    bm25_ranked = sorted(
        (
            (index, float(score))
            for index, score in enumerate(bm25_scores)
            if score > 0
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    bm25_score_map: dict[int, float] = {}
    rrf_scores: dict[int, float] = {}
    for rank, (index, score) in enumerate(bm25_ranked, start=1):
        bm25_score_map[index] = score
        rrf_scores[index] = 1.0 / (RRF_CONSTANT + rank)

    semantic_ranked = sorted(
        (
            (
                index,
                cosine_distance(query_embedding, chunk_embedding),
            )
            for index, chunk_embedding in enumerate(chunk_embeddings)
        ),
        key=lambda item: item[1],
    )
    semantic_candidate_count = min(
        len(chunks),
        max(TOP_K * 4, 10),
    )
    distance_map: dict[int, float] = {}
    for rank, (index, distance) in enumerate(
        semantic_ranked[:semantic_candidate_count],
        start=1,
    ):
        distance_map[index] = distance
        rrf_scores[index] = (
            rrf_scores.get(index, 0.0)
            + 1.0 / (RRF_CONSTANT + rank)
        )

    ranked_indices = sorted(
        rrf_scores,
        key=lambda index: rrf_scores[index],
        reverse=True,
    )
    return [
        {
            **dict(chunks[index]),
            "rank": rank,
            "bm25_score": bm25_score_map.get(index, 0.0),
            "semantic_distance": distance_map.get(index),
            "rrf_score": rrf_scores[index],
        }
        for rank, index in enumerate(
            ranked_indices[:return_count],
            start=1,
        )
    ]


def _component_ranks(
    query: str,
    indexed_chunks: Sequence[Mapping[str, Any]],
    collection: Any,
    document_id: str,
) -> tuple[dict[str, int], dict[str, int]]:
    tokenized_corpus = [
        retrieval_service.tokenize(str(chunk["text"]))
        for chunk in indexed_chunks
    ]
    bm25_scores = BM25Okapi(tokenized_corpus).get_scores(
        retrieval_service.tokenize(query)
    )
    bm25_ranked = sorted(
        (
            (str(chunk["chunk_id"]), float(score))
            for chunk, score in zip(indexed_chunks, bm25_scores)
            if score > 0
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    bm25_ranks = {
        chunk_id: rank
        for rank, (chunk_id, _) in enumerate(bm25_ranked, start=1)
    }

    semantic_result = collection.query(
        query_texts=[query],
        n_results=len(indexed_chunks),
        where={"document_id": document_id},
        include=["distances"],
    )
    semantic_ids = (semantic_result.get("ids") or [[]])[0]
    semantic_ranks = {
        chunk_id: rank
        for rank, chunk_id in enumerate(semantic_ids, start=1)
    }
    return bm25_ranks, semantic_ranks


def _ranked_chunk_details(
    retrieved: Sequence[Mapping[str, Any]],
    indexed_by_location: Mapping[tuple[int, int], Mapping[str, Any]],
    expected_pages: Sequence[int],
    expected_answer: str,
    bm25_ranks: Mapping[str, int],
    semantic_ranks: Mapping[str, int],
) -> list[dict[str, Any]]:
    details = []
    for rank, chunk in enumerate(retrieved, start=1):
        location = (chunk.get("page"), chunk.get("chunk_index"))
        indexed = indexed_by_location.get(location)
        if indexed is None:
            raise ValueError(
                f"Retrieved page/chunk location {location} not in verified index"
            )
        chunk_id = str(indexed["chunk_id"])
        text = str(indexed["text"])
        details.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "character_count": len(text),
            "bm25_rank": bm25_ranks.get(chunk_id),
            "semantic_rank": semantic_ranks.get(chunk_id),
            "bm25_score": chunk.get("bm25_score"),
            "semantic_distance": chunk.get("distance"),
            "rrf_score": chunk.get("rrf_score"),
            "expected_page_label": chunk["page"] in expected_pages,
            "expected_answer_term_coverage": _expected_answer_term_coverage(
                expected_answer,
                text,
            ),
            "text_excerpt": _text_excerpt(text),
        })
    return details


def _mode_metrics(
    ranked_chunks: Sequence[Mapping[str, Any]],
    expected_pages: Sequence[int],
) -> dict[str, float]:
    metrics = calculate_page_metrics(
        ranked_chunks[:TOP_K],
        expected_pages,
        k=TOP_K,
    )
    return {key: metrics[key] for key in METRIC_KEYS}


def _average_metrics(
    per_question: Sequence[Mapping[str, Any]],
    section: str,
) -> dict[str, float]:
    return {
        metric: round(
            sum(item[section]["metrics"][metric] for item in per_question)
            / len(per_question),
            4,
        )
        for metric in METRIC_KEYS
    }


def _evaluate_smaller_chunks(
    test_cases: Sequence[Mapping[str, Any]],
    smaller_chunks: Sequence[Mapping[str, Any]],
    embedding_function: Callable[[Sequence[str]], Sequence[Sequence[float]]],
) -> dict[str, Any]:
    chunk_embeddings = embedding_function([
        str(chunk["text"])
        for chunk in smaller_chunks
    ])
    query_inputs: list[tuple[int, str, str]] = []
    for test_case in test_cases:
        question = str(test_case["question"])
        expanded = retrieval_service.expand_query(question)
        query_inputs.append((int(test_case["id"]), ORIGINAL_QUERY_MODE, question))
        query_inputs.append((int(test_case["id"]), EXPANDED_QUERY_MODE, expanded))
    query_embeddings = embedding_function([
        query for _, _, query in query_inputs
    ])
    query_vectors = {
        (question_id, mode): vector
        for (question_id, mode, _), vector in zip(
            query_inputs,
            query_embeddings,
        )
    }

    results: list[dict[str, Any]] = []
    mode_metric_totals = {
        mode: {metric: 0.0 for metric in METRIC_KEYS}
        for mode in (ORIGINAL_QUERY_MODE, EXPANDED_QUERY_MODE)
    }
    for test_case in test_cases:
        question_id = int(test_case["id"])
        question = str(test_case["question"])
        expected_pages = test_case["expected_pages"]
        mode_results: dict[str, Any] = {}
        for mode, query in (
            (ORIGINAL_QUERY_MODE, question),
            (
                EXPANDED_QUERY_MODE,
                retrieval_service.expand_query(question),
            ),
        ):
            ranked = retrieve_smaller_chunks(
                query,
                smaller_chunks,
                chunk_embeddings,
                query_vectors[(question_id, mode)],
            )
            metrics = _mode_metrics(ranked, expected_pages)
            for metric in METRIC_KEYS:
                mode_metric_totals[mode][metric] += metrics[metric]
            mode_results[mode] = {
                "query": query,
                "metrics": metrics,
                "duplicate_page_concentration_top_5":
                    duplicate_page_concentration(ranked, TOP_K),
                "top_10": ranked,
                "expected_page_chunks": [
                    {
                        "chunk_id": chunk["chunk_id"],
                        "page": chunk["page"],
                        "chunk_index": chunk["chunk_index"],
                        "character_count": chunk["character_count"],
                        "expected_answer_term_coverage":
                            _expected_answer_term_coverage(
                                str(test_case["expected_answer"]),
                                str(chunk["text"]),
                            ),
                        "text_excerpt": _text_excerpt(str(chunk["text"])),
                    }
                    for chunk in smaller_chunks
                    if chunk["page"] in expected_pages
                ],
            }
        results.append({
            "question_id": question_id,
            "original_query": mode_results[ORIGINAL_QUERY_MODE],
            "expanded_query": mode_results[EXPANDED_QUERY_MODE],
        })

    overall_metrics = {
        mode: {
            metric: round(mode_metric_totals[mode][metric] / len(results), 4)
            for metric in METRIC_KEYS
        }
        for mode in mode_metric_totals
    }
    return {
        "chunk_size": SMALL_CHUNK_SIZE,
        "chunk_overlap": SMALL_CHUNK_OVERLAP,
        "small_chunk_count": len(smaller_chunks),
        "chunk_length_statistics": chunk_length_statistics(smaller_chunks),
        "semantic_distance": "cosine",
        "embedding_model": "all-MiniLM-L6-v2",
        "rrf_constant": RRF_CONSTANT,
        "semantic_candidate_count": min(
            len(smaller_chunks),
            max(TOP_K * 4, 10),
        ),
        "overall_metrics": overall_metrics,
        "question_results": results,
    }


def run_chunk_level_analysis(
    document_id: str,
    test_cases: Sequence[Mapping[str, Any]],
    collection: Any,
    embedding_function: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    search_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("A document ID is required")
    if not test_cases:
        raise ValueError("The evaluation dataset must not be empty")

    indexed = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"],
    )
    ids = indexed.get("ids") or []
    documents = indexed.get("documents") or []
    metadatas = indexed.get("metadatas") or []
    validate_indexed_document(document_id, ids, metadatas)
    if not (len(ids) == len(documents) == len(metadatas)):
        raise ValueError("Indexed IDs, documents, and metadata lengths differ")

    indexed_chunks: list[dict[str, Any]] = []
    indexed_by_location: dict[tuple[int, int], dict[str, Any]] = {}
    for chunk_id, text, metadata in zip(ids, documents, metadatas):
        if metadata is None:
            raise ValueError(f"Indexed chunk {chunk_id} has no metadata")
        page = metadata.get("page")
        chunk_index = metadata.get("chunk_index")
        if not isinstance(page, int) or not isinstance(chunk_index, int):
            raise ValueError("Indexed chunks require integer page metadata")
        chunk = {
            "chunk_id": str(chunk_id),
            "page": page,
            "chunk_index": chunk_index,
            "filename": metadata.get("filename"),
            "text": str(text),
        }
        location = (page, chunk_index)
        if location in indexed_by_location:
            raise ValueError(f"Duplicate indexed page/chunk location {location}")
        indexed_chunks.append(chunk)
        indexed_by_location[location] = chunk

    sorted_chunks = sorted(
        indexed_chunks,
        key=lambda chunk: (chunk["page"], chunk["chunk_index"]),
    )
    splitter_probe = RecursiveCharacterTextSplitter(
        chunk_overlap=200,
        separators=CHUNK_SEPARATORS,
    )
    page_texts, source_ids_by_page, overlaps = reconstruct_page_texts(
        sorted_chunks
    )
    page_counts = Counter(chunk["page"] for chunk in sorted_chunks)
    current_summary = {
        "configured_by_chunk_service": {
            "chunk_size": None,
            "chunk_size_note": (
                "Not passed explicitly by chunk_service.py; runtime splitter "
                "default is measured below."
            ),
            "chunk_overlap": 200,
            "separators": CHUNK_SEPARATORS,
            "splitting_scope": "each PDF page independently",
        },
        "runtime_splitter_defaults": {
            "chunk_size": splitter_probe._chunk_size,
            "chunk_overlap": splitter_probe._chunk_overlap,
        },
        "chunk_count": len(sorted_chunks),
        "page_count": len(page_counts),
        "pages_with_multiple_chunks": {
            str(page): count for page, count in sorted(page_counts.items())
            if count > 1
        },
        "page_chunk_counts": {
            str(page): count for page, count in sorted(page_counts.items())
        },
        "length_statistics": chunk_length_statistics(sorted_chunks),
        "within_page_overlap_characters": overlaps,
        "page_boundary_crossing_chunks": 0,
    }

    large_question_results: list[dict[str, Any]] = []
    large_mode_totals = {
        mode: {metric: 0.0 for metric in METRIC_KEYS}
        for mode in (ORIGINAL_QUERY_MODE, EXPANDED_QUERY_MODE)
    }
    large_duplicate_totals = {
        mode: {"duplicate_slots": 0, "questions_with_duplicates": 0}
        for mode in large_mode_totals
    }
    for test_case in test_cases:
        question = str(test_case["question"])
        expected_answer = str(test_case["expected_answer"])
        expected_pages = test_case["expected_pages"]
        expanded_query = retrieval_service.expand_query(question)
        modes: dict[str, Any] = {}
        for mode, query in (
            (ORIGINAL_QUERY_MODE, question),
            (EXPANDED_QUERY_MODE, expanded_query),
        ):
            with redirect_stdout(StringIO()):
                retrieved = retrieve_for_mode(
                    mode,
                    question,
                    document_id,
                    ANALYSIS_RANK_CUTOFF,
                    search_fn=search_fn,
                )
            if not isinstance(retrieved, list):
                raise TypeError("Retriever must return a list of chunks")
            bm25_ranks, semantic_ranks = _component_ranks(
                query,
                indexed_chunks,
                collection,
                document_id,
            )
            details = _ranked_chunk_details(
                retrieved,
                indexed_by_location,
                expected_pages,
                expected_answer,
                bm25_ranks,
                semantic_ranks,
            )
            metrics = _mode_metrics(details, expected_pages)
            duplicate_stats = duplicate_page_concentration(details, TOP_K)
            for metric in METRIC_KEYS:
                large_mode_totals[mode][metric] += metrics[metric]
            large_duplicate_totals[mode]["duplicate_slots"] += (
                duplicate_stats["duplicate_page_slots"]
            )
            large_duplicate_totals[mode]["questions_with_duplicates"] += int(
                duplicate_stats["duplicate_page_slots"] > 0
            )
            expected_chunks = [
                {
                    "chunk_id": chunk["chunk_id"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "character_count": len(chunk["text"]),
                    "expected_answer_term_coverage":
                        _expected_answer_term_coverage(
                            expected_answer,
                            chunk["text"],
                        ),
                    "full_text": (
                        chunk["text"]
                        if int(test_case["id"]) in (24, 28)
                        else None
                    ),
                    "text_excerpt": _text_excerpt(chunk["text"]),
                }
                for chunk in sorted_chunks
                if chunk["page"] in expected_pages
            ]
            modes[mode] = {
                "query": query,
                "metrics_top_5": metrics,
                "duplicate_page_concentration_top_5": duplicate_stats,
                "ranked_top_10_chunks": details,
                "expected_page_chunks": expected_chunks,
                "relevant_chunks_in_top_10": [
                    chunk for chunk in details
                    if chunk["expected_page_label"]
                ],
            }
        large_question_results.append({
            "question_id": int(test_case["id"]),
            "topic": test_case.get("topic"),
            "question": question,
            "expected_answer": expected_answer,
            "expected_pages": sorted(set(expected_pages)),
            "expanded_query_differs": expanded_query != question,
            "original_query": modes[ORIGINAL_QUERY_MODE],
            "expanded_query": modes[EXPANDED_QUERY_MODE],
        })

    large_overall = {
        mode: {
            metric: round(large_mode_totals[mode][metric] / len(test_cases), 4)
            for metric in METRIC_KEYS
        }
        for mode in large_mode_totals
    }
    large_duplicate_summary = {
        mode: {
            **large_duplicate_totals[mode],
            "top_5_slots_total": len(test_cases) * TOP_K,
            "duplicate_slot_rate": round(
                large_duplicate_totals[mode]["duplicate_slots"]
                / (len(test_cases) * TOP_K),
                4,
            ),
        }
        for mode in large_duplicate_totals
    }

    page_texts, source_ids_by_page, overlaps = reconstruct_page_texts(
        sorted_chunks
    )
    smaller_chunks = build_smaller_chunks(
        page_texts,
        source_ids_by_page,
    )
    smaller_results = _evaluate_smaller_chunks(
        test_cases,
        smaller_chunks,
        embedding_function,
    )
    smaller_by_id = {
        result["question_id"]: result
        for result in smaller_results["question_results"]
    }
    for question in large_question_results:
        question["smaller_chunks"] = smaller_by_id[question["question_id"]]

    small_duplicate_summary = {}
    for mode_name, mode_key in (
        ("original_query", "original_query"),
        ("expanded_query", "expanded_query"),
    ):
        stats = [
            item[mode_key]["duplicate_page_concentration_top_5"]
            for item in smaller_results["question_results"]
        ]
        duplicate_slots = sum(item["duplicate_page_slots"] for item in stats)
        small_duplicate_summary[mode_name] = {
            "questions_with_duplicates": sum(
                item["duplicate_page_slots"] > 0 for item in stats
            ),
            "duplicate_slots": duplicate_slots,
            "top_5_slots_total": len(test_cases) * TOP_K,
            "duplicate_slot_rate": round(
                duplicate_slots / (len(test_cases) * TOP_K),
                4,
            ),
        }

    return {
        "document_id": document_id,
        "source_filename": SOURCE_FILENAME,
        "evaluation_question_count": len(test_cases),
        "embedding_model": "all-MiniLM-L6-v2",
        "semantic_distance_metric": "cosine distance",
        "rrf_constant": RRF_CONSTANT,
        "retrieval_top_k": TOP_K,
        "analysis_rank_cutoff": ANALYSIS_RANK_CUTOFF,
        "page_level_labels_only": True,
        "current_index": {
            **current_summary,
            "chunk_records": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "character_count": len(chunk["text"]),
                    "full_text": chunk["text"],
                }
                for chunk in sorted_chunks
            ],
        },
        "current_retrieval_overall_metrics": large_overall,
        "current_duplicate_page_summary_top_5": large_duplicate_summary,
        "smaller_chunk_experiment": {
            **smaller_results,
            "duplicate_page_summary_top_5": small_duplicate_summary,
        },
        "question_results": large_question_results,
        "page_reconstruction_overlap_characters": overlaps,
    }
