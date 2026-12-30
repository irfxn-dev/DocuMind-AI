import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from evaluation.candidate_preserving_ablation import (  # noqa: E402
    MAX_RRF_STRATEGY,
    ORIGINAL_PRIMARY_STRATEGY,
    SUM_RRF_STRATEGY,
    build_chunk_id_lookup,
    merge_candidates,
    rank_candidates,
    run_candidate_preserving_ablation,
)
from evaluation.retrieval_evaluation import SOURCE_FILENAME  # noqa: E402


DOCUMENT_ID = "test-document"
QUESTION = {
    "id": 1,
    "topic": "Test",
    "question": "Which attention page is relevant?",
    "expected_pages": [2],
}
INDEXED_IDS = ["id-a", "id-b", "id-c"]
INDEXED_METADATA = [
    {"document_id": DOCUMENT_ID, "filename": SOURCE_FILENAME, "page": 1, "chunk_index": 0},
    {"document_id": DOCUMENT_ID, "filename": SOURCE_FILENAME, "page": 2, "chunk_index": 0},
    {"document_id": DOCUMENT_ID, "filename": SOURCE_FILENAME, "page": 3, "chunk_index": 0},
]


class FakeCollection:
    def get(self, **kwargs):
        return {"ids": INDEXED_IDS, "metadatas": INDEXED_METADATA}


def candidate(page, rrf, bm25=1.0, distance=0.2):
    return {
        "page": page,
        "chunk_index": 0,
        "rrf_score": rrf,
        "bm25_score": bm25,
        "distance": distance,
    }


class TestCandidatePreservingAblation(unittest.TestCase):
    def test_chunk_id_lookup_rejects_ambiguous_metadata(self):
        with self.assertRaisesRegex(ValueError, "duplicate page/chunk_index"):
            build_chunk_id_lookup(
                ["id-a", "id-b"],
                [
                    {"page": 1, "chunk_index": 0},
                    {"page": 1, "chunk_index": 0},
                ],
            )

    def test_merge_deduplicates_by_chroma_id_and_keeps_both_scores(self):
        lookup = build_chunk_id_lookup(INDEXED_IDS, INDEXED_METADATA)
        merged = merge_candidates(
            [candidate(1, 0.03), candidate(2, 0.02)],
            [candidate(1, 0.04), candidate(3, 0.05)],
            lookup,
        )

        self.assertEqual(len(merged), 3)
        by_id = {item["chunk_id"]: item for item in merged}
        self.assertEqual(by_id["id-a"]["original_query"]["rrf_score"], 0.03)
        self.assertEqual(by_id["id-a"]["expanded_query"]["rrf_score"], 0.04)
        self.assertIsNone(by_id["id-b"]["expanded_query"])
        self.assertIsNone(by_id["id-c"]["original_query"])

    def test_ranking_strategies_use_the_requested_score_order(self):
        candidates = [
            {
                "chunk_id": "id-a",
                "page": 1,
                "chunk_index": 0,
                "original_query": {"rrf_score": 0.03},
                "expanded_query": {"rrf_score": 0.04},
            },
            {
                "chunk_id": "id-b",
                "page": 2,
                "chunk_index": 0,
                "original_query": {"rrf_score": 0.035},
                "expanded_query": None,
            },
            {
                "chunk_id": "id-c",
                "page": 3,
                "chunk_index": 0,
                "original_query": None,
                "expanded_query": {"rrf_score": 0.05},
            },
        ]

        self.assertEqual(
            [item["chunk_id"] for item in rank_candidates(candidates, MAX_RRF_STRATEGY)],
            ["id-c", "id-a", "id-b"],
        )
        self.assertEqual(
            [item["chunk_id"] for item in rank_candidates(candidates, SUM_RRF_STRATEGY)],
            ["id-a", "id-c", "id-b"],
        )
        self.assertEqual(
            [item["chunk_id"] for item in rank_candidates(candidates, ORIGINAL_PRIMARY_STRATEGY)],
            ["id-b", "id-a", "id-c"],
        )

    def test_evaluation_metrics_use_ranked_merged_top_five(self):
        lookup = build_chunk_id_lookup(INDEXED_IDS, INDEXED_METADATA)

        def fake_search(question, document_id, top_k):
            if question == QUESTION["question"]:
                # The original candidate for relevant page 2 has weaker RRF.
                from services import retrieval_service

                if retrieval_service.expand_query(question) == question:
                    return [candidate(1, 0.04), candidate(2, 0.03)]
                return [candidate(3, 0.05), candidate(2, 0.04)]
            self.fail("Unexpected question")

        result = run_candidate_preserving_ablation(
            document_id=DOCUMENT_ID,
            test_cases=[QUESTION],
            collection=FakeCollection(),
            search_fn=fake_search,
        )

        per_question = result["question_results"][0]
        self.assertEqual(per_question["merged_candidate_count"], 3)
        self.assertEqual(
            per_question["strategy_results"][MAX_RRF_STRATEGY]["metrics"][
                "recall_at_5"
            ],
            1.0,
        )
        self.assertEqual(
            per_question["strategy_results"][SUM_RRF_STRATEGY]["metrics"][
                "hit_rate_at_5"
            ],
            1.0,
        )
        self.assertEqual(
            per_question["strategy_results"][ORIGINAL_PRIMARY_STRATEGY][
                "top_5"
            ][0]["page"],
            1,
        )
        self.assertEqual(
            per_question["strategy_results"][MAX_RRF_STRATEGY]["metrics"][
                "precision_at_5"
            ],
            0.2,
        )


if __name__ == "__main__":
    unittest.main()
