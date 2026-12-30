import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from evaluation.query_expansion_ablation import (  # noqa: E402
    EXPANDED_QUERY_MODE,
    ORIGINAL_QUERY_MODE,
    retrieve_for_mode,
    run_query_expansion_ablation,
)
from evaluation.retrieval_evaluation import SOURCE_FILENAME  # noqa: E402
from services import retrieval_service  # noqa: E402


DOCUMENT_ID = "test-document"
TEST_CASE = {
    "id": 28,
    "topic": "Attention heads",
    "question": "What did the authors observe when they varied the number of attention heads?",
    "expected_pages": [9],
}


class FakeCollection:
    def get(self, **kwargs):
        return {
            "ids": ["chunk"],
            "metadatas": [{
                "document_id": DOCUMENT_ID,
                "filename": SOURCE_FILENAME,
            }],
        }


class TestQueryExpansionAblation(unittest.TestCase):
    def test_original_mode_passes_unexpanded_query_to_search(self):
        observed_queries = []

        def fake_search(question, document_id, top_k):
            observed_queries.append(retrieval_service.expand_query(question))
            return []

        retrieve_for_mode(
            ORIGINAL_QUERY_MODE,
            TEST_CASE["question"],
            DOCUMENT_ID,
            5,
            search_fn=fake_search,
        )

        self.assertEqual(observed_queries, [TEST_CASE["question"]])

    def test_expanded_mode_uses_existing_query_expansion(self):
        observed_queries = []
        expected_expanded = retrieval_service.expand_query(
            TEST_CASE["question"]
        )

        def fake_search(question, document_id, top_k):
            observed_queries.append(retrieval_service.expand_query(question))
            return []

        retrieve_for_mode(
            EXPANDED_QUERY_MODE,
            TEST_CASE["question"],
            DOCUMENT_ID,
            5,
            search_fn=fake_search,
        )

        self.assertEqual(observed_queries, [expected_expanded])
        self.assertNotEqual(observed_queries[0], TEST_CASE["question"])

    def test_both_modes_use_same_evaluation_and_report_metric_deltas(self):
        observed_queries = []

        def fake_search(question, document_id, top_k):
            actual_query = retrieval_service.expand_query(question)
            observed_queries.append((actual_query, document_id, top_k))
            page = 9 if actual_query == question else 4
            return [{
                "page": page,
                "chunk_index": 0,
                "bm25_score": 1.0,
                "distance": 0.2,
                "rrf_score": 0.03,
            }]

        result = run_query_expansion_ablation(
            document_id=DOCUMENT_ID,
            test_cases=[TEST_CASE],
            collection=FakeCollection(),
            search_fn=fake_search,
        )

        self.assertEqual(len(observed_queries), 2)
        self.assertEqual(observed_queries[0][0], TEST_CASE["question"])
        self.assertNotEqual(observed_queries[1][0], TEST_CASE["question"])
        self.assertTrue(all(item[1] == DOCUMENT_ID for item in observed_queries))
        self.assertTrue(all(item[2] == 5 for item in observed_queries))
        self.assertEqual(
            result["mode_results"][ORIGINAL_QUERY_MODE]["overall_metrics"][
                "hit_rate_at_5"
            ],
            1.0,
        )
        self.assertEqual(
            result["mode_results"][EXPANDED_QUERY_MODE]["overall_metrics"][
                "hit_rate_at_5"
            ],
            0.0,
        )
        self.assertEqual(
            result["metric_comparison"]["hit_rate_at_5"][
                "expanded_minus_original"
            ],
            -1.0,
        )
        question_comparison = result["question_comparisons"][0]
        self.assertEqual(
            question_comparison["original_query_text"],
            TEST_CASE["question"],
        )
        self.assertNotEqual(
            question_comparison["expanded_query_text"],
            TEST_CASE["question"],
        )

    def test_original_query_patch_is_restored_after_retrieval(self):
        original_expand = retrieval_service.expand_query

        with patch.object(
            retrieval_service,
            "search_documents",
            side_effect=lambda question, document_id, top_k: [
                retrieval_service.expand_query(question)
            ],
        ):
            retrieved = retrieve_for_mode(
                ORIGINAL_QUERY_MODE,
                TEST_CASE["question"],
                DOCUMENT_ID,
                5,
            )

        self.assertEqual(retrieved, [TEST_CASE["question"]])
        self.assertIs(retrieval_service.expand_query, original_expand)


if __name__ == "__main__":
    unittest.main()
