import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from evaluation.chunk_level_retrieval_analysis import (  # noqa: E402
    build_smaller_chunks,
    chunk_length_statistics,
    cosine_distance,
    duplicate_page_concentration,
    reconstruct_page_texts,
    retrieve_smaller_chunks,
)
from evaluation.retrieval_evaluation import calculate_page_metrics  # noqa: E402


class TestChunkLevelRetrievalAnalysis(unittest.TestCase):
    def test_chunk_length_statistics_reports_distribution(self):
        stats = chunk_length_statistics([
            {"text": "a" * 10},
            {"text": "b" * 20},
            {"text": "c" * 30},
        ])

        self.assertEqual(stats["chunk_count"], 3)
        self.assertEqual(stats["total_characters"], 60)
        self.assertEqual(stats["minimum_characters"], 10)
        self.assertEqual(stats["median_characters"], 20)
        self.assertEqual(stats["maximum_characters"], 30)

    def test_page_reconstruction_removes_exact_overlap(self):
        pages, source_ids, overlaps = reconstruct_page_texts([
            {
                "chunk_id": "first",
                "page": 2,
                "chunk_index": 0,
                "text": "abcdefghij",
            },
            {
                "chunk_id": "second",
                "page": 2,
                "chunk_index": 1,
                "text": "hij klm",
            },
        ])

        self.assertEqual(pages[2], "abcdefghij klm")
        self.assertEqual(source_ids[2], ["first", "second"])
        self.assertEqual(overlaps["2:1"], 3)

    def test_duplicate_page_concentration_counts_consumed_slots(self):
        result = duplicate_page_concentration([
            {"page": 1},
            {"page": 1},
            {"page": 2},
            {"page": 2},
            {"page": 3},
        ])

        self.assertEqual(result["unique_pages"], 3)
        self.assertEqual(result["duplicate_page_slots"], 2)
        self.assertEqual(result["duplicate_slot_rate"], 0.4)

    def test_smaller_chunks_keep_page_scope_and_length_limit(self):
        chunks = build_smaller_chunks(
            {1: "one " * 600, 2: "two " * 10},
            {1: ["source-1"], 2: ["source-2"]},
            chunk_size=1000,
            chunk_overlap=200,
        )

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(chunk["text"]) <= 1000 for chunk in chunks))
        self.assertEqual({chunk["page"] for chunk in chunks}, {1, 2})
        self.assertTrue(all(
            chunk["source_chunk_ids"] == [f"source-{chunk['page']}"]
            for chunk in chunks
        ))

    def test_cosine_distance_and_small_retrieval_metrics(self):
        self.assertAlmostEqual(cosine_distance([1.0, 0.0], [1.0, 0.0]), 0.0)
        self.assertAlmostEqual(cosine_distance([1.0, 0.0], [0.0, 1.0]), 1.0)

        chunks = [
            {
                "chunk_id": "small-1",
                "page": 1,
                "chunk_index": 0,
                "text": "alpha beta relevant evidence",
            },
            {
                "chunk_id": "small-2",
                "page": 2,
                "chunk_index": 0,
                "text": "gamma delta unrelated material",
            },
        ]
        ranked = retrieve_smaller_chunks(
            "alpha beta",
            chunks,
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 0.0],
        )
        metrics = calculate_page_metrics(ranked[:5], [1])

        self.assertEqual(ranked[0]["page"], 1)
        self.assertEqual(metrics["recall_at_5"], 1.0)
        self.assertEqual(metrics["mrr"], 1.0)

    def test_small_retrieval_rejects_mismatched_embeddings(self):
        with self.assertRaisesRegex(ValueError, "one embedding"):
            retrieve_smaller_chunks(
                "query",
                [{"text": "chunk", "page": 1, "chunk_index": 0}],
                [],
                [1.0],
            )


if __name__ == "__main__":
    unittest.main()
