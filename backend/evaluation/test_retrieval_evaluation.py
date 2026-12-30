import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from evaluation.retrieval_evaluation import (
    MissingIndexedDocumentError,
    SourceDocumentMismatchError,
    SOURCE_FILENAME,
    calculate_page_metrics,
    evaluate_retrieval_dataset,
)


DOCUMENT_ID = "test-document"


class FakeCollection:
    def __init__(self, ids=None, metadatas=None):
        self.ids = ids or []
        self.metadatas = metadatas or []
        self.calls = []

    def get(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "ids": self.ids,
            "metadatas": self.metadatas,
        }


def valid_metadata():
    return [{
        "document_id": DOCUMENT_ID,
        "filename": SOURCE_FILENAME,
    }]


class TestRetrievalEvaluation(unittest.TestCase):
    def test_metrics_deduplicate_repeated_pages(self):
        chunks = [
            {"page": 3},
            {"page": 3},
            {"page": 4},
            {"page": 4},
            {"page": 9},
        ]

        metrics = calculate_page_metrics(chunks, [3, 4])

        self.assertEqual(metrics["retrieved_page_numbers"], [3, 3, 4, 4, 9])
        self.assertEqual(metrics["unique_retrieved_pages"], [3, 4, 9])
        self.assertEqual(metrics["relevant_pages_retrieved"], [3, 4])
        self.assertEqual(metrics["precision_at_5"], 0.4)
        self.assertEqual(metrics["recall_at_5"], 1.0)
        self.assertEqual(metrics["mrr"], 1.0)
        self.assertEqual(metrics["hit_rate_at_5"], 1.0)

    def test_empty_retrieval_returns_zero_metrics(self):
        metrics = calculate_page_metrics([], [1, 2])

        self.assertEqual(metrics["retrieved_page_numbers"], [])
        self.assertEqual(metrics["unique_retrieved_pages"], [])
        self.assertEqual(metrics["precision_at_5"], 0.0)
        self.assertEqual(metrics["recall_at_5"], 0.0)
        self.assertEqual(metrics["mrr"], 0.0)
        self.assertEqual(metrics["hit_rate_at_5"], 0.0)

    def test_missing_document_stops_before_retrieval(self):
        collection = FakeCollection()
        retrieval_calls = []

        def retrieve(**kwargs):
            retrieval_calls.append(kwargs)
            return []

        with self.assertRaises(MissingIndexedDocumentError):
            evaluate_retrieval_dataset(
                document_id=DOCUMENT_ID,
                test_cases=[{
                    "id": 1,
                    "question": "Question",
                    "expected_pages": [1],
                }],
                collection=collection,
                retrieve_fn=retrieve,
            )

        self.assertEqual(
            collection.calls[0]["where"],
            {"document_id": DOCUMENT_ID},
        )
        self.assertEqual(retrieval_calls, [])

    def test_unrelated_document_stops_before_retrieval(self):
        collection = FakeCollection(
            ids=["chunk-1"],
            metadatas=[{
                "document_id": DOCUMENT_ID,
                "filename": "unrelated.pdf",
            }],
        )
        retrieval_calls = []

        with self.assertRaises(SourceDocumentMismatchError):
            evaluate_retrieval_dataset(
                document_id=DOCUMENT_ID,
                test_cases=[{
                    "id": 1,
                    "question": "Question",
                    "expected_pages": [1],
                }],
                collection=collection,
                retrieve_fn=lambda **kwargs: retrieval_calls.append(kwargs),
            )

        self.assertEqual(retrieval_calls, [])

    def test_evaluation_uses_document_filter_and_records_ranked_scores(self):
        collection = FakeCollection(
            ids=["chunk-1"],
            metadatas=valid_metadata(),
        )
        retrieval_calls = []

        def retrieve(**kwargs):
            retrieval_calls.append(kwargs)
            return [{
                "page": 2,
                "chunk_index": 4,
                "bm25_score": 1.25,
                "distance": 0.18,
                "rrf_score": 0.032,
            }]

        result = evaluate_retrieval_dataset(
            document_id=DOCUMENT_ID,
            test_cases=[{
                "id": 7,
                "topic": "Test",
                "question": "Question",
                "expected_pages": [2],
            }],
            collection=collection,
            retrieve_fn=retrieve,
        )

        self.assertEqual(
            collection.calls[0]["where"],
            {"document_id": DOCUMENT_ID},
        )
        self.assertEqual(retrieval_calls[0]["document_id"], DOCUMENT_ID)
        self.assertEqual(retrieval_calls[0]["top_k"], 5)
        chunk = result["question_results"][0]["retrieved_chunks"][0]
        self.assertEqual(chunk["chunk_index"], 4)
        self.assertEqual(chunk["bm25_score"], 1.25)
        self.assertEqual(chunk["semantic_distance"], 0.18)
        self.assertEqual(chunk["rrf_score"], 0.032)


if __name__ == "__main__":
    unittest.main()
