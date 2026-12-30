import sys
import unittest
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from evaluation.diversity_retrieval_experiment import (  # noqa: E402
    EXISTING_CHUNK_CONFIG,
    MMR_LAMBDA_VALUES,
    SMALL_CHUNK_CONFIG,
    cosine_similarity,
    evaluate_chunk_configuration,
    maximal_marginal_relevance_selection,
    mmr_score,
    normalize_cosine_similarity,
    normalize_relevance_scores,
    page_diversity_selection,
    run_diversity_retrieval_experiment,
    standard_rrf_selection,
)
from evaluation.retrieval_evaluation import SOURCE_FILENAME  # noqa: E402


DOCUMENT_ID = "test-document"


def candidate(chunk_id, page, score, rank):
    return {
        "chunk_id": chunk_id,
        "page": page,
        "chunk_index": rank - 1,
        "rrf_rank": rank,
        "rrf_score": score,
        "bm25_score": score * 10,
        "semantic_distance": 0.2,
        "bm25_rank": rank,
        "semantic_rank": rank,
        "character_count": 10,
        "text": f"text-{chunk_id}",
    }


def five_candidate_pools():
    return [
        candidate("a", 1, 0.9, 1),
        candidate("b", 1, 0.8, 2),
        candidate("c", 2, 0.7, 3),
        candidate("d", 3, 0.6, 4),
        candidate("e", 4, 0.5, 5),
        candidate("f", 5, 0.4, 6),
    ]


def source_fixture():
    candidates = [
        {
            "rank": 1,
            "chunk_id": "id-1",
            "page": 1,
            "chunk_index": 0,
            "character_count": 12,
            "bm25_rank": 1,
            "semantic_rank": 1,
            "bm25_score": 1.0,
            "semantic_distance": 0.1,
            "rrf_score": 0.032,
        },
        {
            "rank": 2,
            "chunk_id": "id-2",
            "page": 2,
            "chunk_index": 0,
            "character_count": 12,
            "bm25_rank": 2,
            "semantic_rank": 2,
            "bm25_score": 0.8,
            "semantic_distance": 0.2,
            "rrf_score": 0.031,
        },
    ]
    small_candidates = [
        {
            "chunk_id": "small:1:0",
            "page": 1,
            "chunk_index": 0,
            "text": "small text 1",
            "character_count": 12,
            "rank": 1,
            "bm25_score": 1.0,
            "semantic_distance": 0.1,
            "rrf_score": 0.032,
        },
        {
            "chunk_id": "small:2:0",
            "page": 2,
            "chunk_index": 0,
            "text": "small text 2",
            "character_count": 12,
            "rank": 2,
            "bm25_score": 0.8,
            "semantic_distance": 0.2,
            "rrf_score": 0.031,
        },
    ]
    return {
        "document_id": DOCUMENT_ID,
        "source_filename": SOURCE_FILENAME,
        "evaluation_question_count": 1,
        "embedding_model": "all-MiniLM-L6-v2",
        "rrf_constant": 60,
        "current_index": {
            "runtime_splitter_defaults": {
                "chunk_size": 4000,
                "chunk_overlap": 200,
            },
            "chunk_records": [
                {
                    "chunk_id": "id-1",
                    "page": 1,
                    "chunk_index": 0,
                    "character_count": 12,
                    "full_text": "current txt1",
                },
                {
                    "chunk_id": "id-2",
                    "page": 2,
                    "chunk_index": 0,
                    "character_count": 12,
                    "full_text": "current txt2",
                },
            ],
        },
        "smaller_chunk_experiment": {
            "chunk_size": 1000,
            "chunk_overlap": 200,
        },
        "question_results": [{
            "question_id": 1,
            "topic": "Test",
            "question": "Question",
            "expected_pages": [2],
            "expanded_query": {
                "query": "Question expanded",
                "ranked_top_10_chunks": candidates,
            },
            "smaller_chunks": {
                "expanded_query": {
                    "query": "Question expanded",
                    "top_10": small_candidates,
                },
            },
        }],
    }


class TestDiversityRetrievalExperiment(unittest.TestCase):
    def test_page_diversity_cap_one_and_two(self):
        candidates = [
            candidate("a", 1, 0.9, 1),
            candidate("b", 1, 0.8, 2),
            candidate("c", 2, 0.7, 3),
            candidate("d", 2, 0.65, 4),
            candidate("e", 3, 0.6, 5),
            candidate("f", 4, 0.5, 6),
            candidate("g", 5, 0.4, 7),
        ]
        max_one = page_diversity_selection(candidates, max_per_page=1)
        max_two = page_diversity_selection(candidates, max_per_page=2)

        self.assertEqual([item["page"] for item in max_one], [1, 2, 3, 4, 5])
        self.assertEqual([item["page"] for item in max_two], [1, 1, 2, 2, 3])
        self.assertTrue(all(
            count <= 1 for count in Counter(item["page"] for item in max_one).values()
        ))
        self.assertTrue(all(
            count <= 2 for count in Counter(item["page"] for item in max_two).values()
        ))
        self.assertEqual(
            [item["rrf_score"] for item in max_one],
            [0.9, 0.7, 0.6, 0.5, 0.4],
        )

    def test_page_diversity_defers_and_later_uses_over_cap_candidates(self):
        candidates = [
            candidate("a", 1, 0.9, 1),
            candidate("b", 1, 0.8, 2),
            candidate("c", 2, 0.7, 3),
            candidate("d", 2, 0.6, 4),
            candidate("e", 1, 0.5, 5),
        ]

        ranked = page_diversity_selection(candidates, max_per_page=1)

        self.assertEqual(len(ranked), 5)
        self.assertEqual(
            [item["chunk_id"] for item in ranked],
            ["a", "c", "b", "d", "e"],
        )
        self.assertTrue(any(item["quota_relaxed"] for item in ranked))

    def test_rrf_relevance_and_cosine_normalization(self):
        candidates = [
            candidate("a", 1, 0.9, 1),
            candidate("b", 2, 0.6, 2),
            candidate("c", 3, 0.3, 3),
        ]

        normalized = normalize_relevance_scores(candidates)

        self.assertEqual(normalized["a"], 1.0)
        self.assertAlmostEqual(normalized["b"], 0.5)
        self.assertEqual(normalized["c"], 0.0)
        self.assertEqual(normalize_cosine_similarity(-0.3), 0.0)
        self.assertEqual(normalize_cosine_similarity(0.0), 0.0)
        self.assertEqual(normalize_cosine_similarity(0.8), 0.8)
        self.assertEqual(normalize_cosine_similarity(1.3), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertAlmostEqual(mmr_score(0.75, 0.4, 0.5), 0.175)

    def test_mmr_uses_relevance_redundancy_and_supported_lambdas(self):
        candidates = [
            candidate("a", 1, 1.0, 1),
            candidate("b", 1, 0.8, 2),
            candidate("c", 2, 0.7, 3),
        ]
        embeddings = {
            "a": [1.0, 0.0],
            "b": [1.0, 0.01],
            "c": [0.0, 1.0],
        }

        diverse = maximal_marginal_relevance_selection(
            candidates,
            embeddings,
            lambda_value=0.5,
            top_k=2,
        )
        relevance_focused = maximal_marginal_relevance_selection(
            candidates,
            embeddings,
            lambda_value=0.9,
            top_k=2,
        )

        self.assertEqual([item["chunk_id"] for item in diverse], ["a", "c"])
        self.assertEqual(
            [item["chunk_id"] for item in relevance_focused],
            ["a", "b"],
        )
        self.assertEqual(MMR_LAMBDA_VALUES, (0.5, 0.7, 0.9))
        with self.assertRaises(ValueError):
            mmr_score(0.5, 0.5, 1.1)

    def test_ranking_is_deterministic_and_empty_pools_are_safe(self):
        candidates = five_candidate_pools()
        embeddings = {
            item["chunk_id"]: [1.0, 0.0]
            for item in candidates
        }

        first = maximal_marginal_relevance_selection(
            candidates,
            embeddings,
            0.7,
        )
        second = maximal_marginal_relevance_selection(
            candidates,
            embeddings,
            0.7,
        )

        self.assertEqual(
            [item["chunk_id"] for item in first],
            [item["chunk_id"] for item in second],
        )
        self.assertEqual(standard_rrf_selection([]), [])
        self.assertEqual(page_diversity_selection([], 1), [])
        self.assertEqual(maximal_marginal_relevance_selection([], {}, 0.7), [])

    def test_metric_calculation_deduplicates_pages(self):
        pools = [{
            "question_id": 1,
            "topic": "Test",
            "question": "Question",
            "query": "Question",
            "expected_pages": [2],
            "candidates": five_candidate_pools()[:5],
        }]
        embeddings = {
            item["chunk_id"]: [1.0, 0.0]
            for item in pools[0]["candidates"]
        }

        result = evaluate_chunk_configuration(
            pools,
            embeddings,
            EXISTING_CHUNK_CONFIG,
        )
        metrics = result["question_results"][0]["strategies"][
            "standard_rrf"
        ]["metrics"]

        self.assertEqual(metrics["precision_at_5"], 0.2)
        self.assertEqual(metrics["recall_at_5"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["hit_rate_at_5"], 1.0)
        self.assertEqual(metrics["duplicate_page_slots"], 1)
        self.assertEqual(metrics["unique_pages_top_5"], 4)

    def test_experiment_validates_and_evaluates_both_chunk_configurations(self):
        source = source_fixture()
        test_cases = [{
            "id": 1,
            "question": "Question",
            "expected_pages": [2],
        }]

        result = run_diversity_retrieval_experiment(
            source_results=source,
            test_cases=test_cases,
            embedding_function=lambda texts: [
                [1.0] + [0.0] * 383 for _ in texts
            ],
            source_results_sha256="source-hash",
            dataset_sha256="dataset-hash",
        )

        self.assertEqual(
            set(result["chunk_configurations"]),
            {EXISTING_CHUNK_CONFIG, SMALL_CHUNK_CONFIG},
        )
        for config in result["chunk_configurations"].values():
            strategies = config["question_results"][0]["strategies"]
            self.assertEqual(len(strategies), 6)
            self.assertIn("mmr_lambda_0.5", strategies)
            self.assertIn("mmr_lambda_0.7", strategies)
            self.assertIn("mmr_lambda_0.9", strategies)
        self.assertEqual(result["embedding_dimensions"], 384)
        self.assertEqual(result["document_id"], DOCUMENT_ID)

    def test_experiment_rejects_missing_source_document_id(self):
        source = source_fixture()
        del source["document_id"]
        with self.assertRaisesRegex(ValueError, "document ID"):
            run_diversity_retrieval_experiment(
                source_results=source,
                test_cases=[{
                    "id": 1,
                    "question": "Question",
                    "expected_pages": [2],
                }],
                embedding_function=lambda texts: [
                    [1.0] + [0.0] * 383 for _ in texts
                ],
                source_results_sha256="source-hash",
                dataset_sha256="dataset-hash",
            )


if __name__ == "__main__":
    unittest.main()
