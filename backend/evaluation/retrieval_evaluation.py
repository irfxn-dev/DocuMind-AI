from typing import Any, Callable, Mapping, Sequence


TOP_K = 5
SOURCE_FILENAME = "1706.03762v7.pdf"
METRIC_KEYS = (
    "precision_at_5",
    "recall_at_5",
    "mrr",
    "hit_rate_at_5",
)


class MissingIndexedDocumentError(ValueError):
    """Raised when the requested document ID has no indexed chunks."""


class SourceDocumentMismatchError(ValueError):
    """Raised when a document ID does not identify the expected paper."""


def calculate_page_metrics(
    retrieved_chunks: Sequence[Mapping[str, Any]],
    expected_pages: Sequence[int],
    k: int = TOP_K,
) -> dict[str, Any]:
    if k <= 0:
        raise ValueError("k must be greater than zero")

    if any(
        not isinstance(page, int) or isinstance(page, bool) or page <= 0
        for page in expected_pages
    ):
        raise ValueError("expected_pages must contain positive integers")

    expected_page_set = set(expected_pages)
    retrieved_page_numbers: list[int] = []
    unique_retrieved_pages: list[int] = []
    seen_pages: set[int] = set()

    for chunk in retrieved_chunks[:k]:
        page = chunk.get("page")
        if not isinstance(page, int) or isinstance(page, bool):
            continue

        retrieved_page_numbers.append(page)
        if page not in seen_pages:
            seen_pages.add(page)
            unique_retrieved_pages.append(page)

    relevant_pages_retrieved = [
        page for page in unique_retrieved_pages
        if page in expected_page_set
    ]

    reciprocal_rank = 0.0
    for rank, page in enumerate(unique_retrieved_pages, start=1):
        if page in expected_page_set:
            reciprocal_rank = 1.0 / rank
            break

    precision = len(relevant_pages_retrieved) / k
    recall = (
        len(relevant_pages_retrieved) / len(expected_page_set)
        if expected_page_set
        else 0.0
    )
    hit_rate = 1.0 if relevant_pages_retrieved else 0.0

    return {
        "retrieved_page_numbers": retrieved_page_numbers,
        "unique_retrieved_pages": unique_retrieved_pages,
        "relevant_pages_retrieved": relevant_pages_retrieved,
        "precision_at_5": round(precision, 4),
        "recall_at_5": round(recall, 4),
        "mrr": round(reciprocal_rank, 4),
        "hit_rate_at_5": hit_rate,
    }


def validate_indexed_document(
    document_id: str,
    indexed_ids: Sequence[str],
    metadatas: Sequence[Mapping[str, Any] | None],
    expected_filename: str = SOURCE_FILENAME,
) -> int:
    if not document_id or not document_id.strip():
        raise ValueError("document_id is required")

    if not indexed_ids:
        raise MissingIndexedDocumentError(
            f"No indexed chunks found for document_id {document_id}"
        )

    indexed_document_ids = {
        metadata.get("document_id")
        for metadata in metadatas
        if metadata is not None
    }
    indexed_filenames = {
        metadata.get("filename")
        for metadata in metadatas
        if metadata is not None
    }

    if indexed_document_ids != {document_id}:
        raise SourceDocumentMismatchError(
            "Indexed chunk metadata does not match the requested document ID"
        )

    if indexed_filenames != {expected_filename}:
        raise SourceDocumentMismatchError(
            f"Document ID does not identify the expected source file "
            f"{expected_filename}"
        )

    return len(indexed_ids)


def evaluate_retrieval_dataset(
    document_id: str,
    test_cases: Sequence[Mapping[str, Any]],
    collection: Any,
    retrieve_fn: Callable[..., list[dict[str, Any]]],
    k: int = TOP_K,
) -> dict[str, Any]:
    if not test_cases:
        raise ValueError("The evaluation dataset must not be empty")
    if k != TOP_K:
        raise ValueError("This evaluation is configured for top 5 retrieval")

    indexed = collection.get(
        where={"document_id": document_id},
        include=["metadatas"],
    )
    indexed_chunk_count = validate_indexed_document(
        document_id,
        indexed.get("ids") or [],
        indexed.get("metadatas") or [],
    )

    question_results: list[dict[str, Any]] = []
    for test_case in test_cases:
        question = test_case["question"]
        expected_pages = test_case["expected_pages"]
        retrieved_chunks = retrieve_fn(
            question=question,
            document_id=document_id,
            top_k=TOP_K,
        )
        if not isinstance(retrieved_chunks, list):
            raise TypeError("Retrieval service must return a list of chunks")

        top_chunks = retrieved_chunks[:TOP_K]
        metrics = calculate_page_metrics(
            top_chunks,
            expected_pages,
            k=TOP_K,
        )
        chunk_details = [
            {
                "rank": rank,
                "page": chunk.get("page"),
                "chunk_index": chunk.get("chunk_index"),
                "bm25_score": chunk.get("bm25_score"),
                "semantic_distance": chunk.get("distance"),
                "rrf_score": chunk.get("rrf_score"),
            }
            for rank, chunk in enumerate(top_chunks, start=1)
        ]

        question_results.append({
            "question_id": test_case["id"],
            "topic": test_case.get("topic"),
            "question": question,
            "expected_pages": sorted(set(expected_pages)),
            "retrieved_page_numbers": metrics["retrieved_page_numbers"],
            "unique_retrieved_pages": metrics["unique_retrieved_pages"],
            "relevant_pages_retrieved": metrics[
                "relevant_pages_retrieved"
            ],
            "retrieved_chunk_count": len(top_chunks),
            "retrieved_chunks": chunk_details,
            "metrics": {
                key: metrics[key]
                for key in METRIC_KEYS
            },
        })

    overall_metrics = {
        key: round(
            sum(result["metrics"][key] for result in question_results)
            / len(question_results),
            4,
        )
        for key in METRIC_KEYS
    }

    return {
        "document_id": document_id,
        "source_filename": SOURCE_FILENAME,
        "indexed_chunk_count": indexed_chunk_count,
        "retrieval_top_k": TOP_K,
        "metric_unit": "unique source pages from the retrieved top-five chunks",
        "evaluation_question_count": len(question_results),
        "overall_metrics": overall_metrics,
        "question_results": question_results,
    }
