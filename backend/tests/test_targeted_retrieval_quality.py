import sys
import unittest
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services import retrieval_service  # noqa: E402


def make_candidate(page, chunk_index, text, *, distance=None, bm25_score=0.0):
    candidate = {
        "page": page,
        "chunk_index": chunk_index,
        "text": text,
        "bm25_score": bm25_score,
    }
    if distance is not None:
        candidate["distance"] = distance
    return candidate


def pages(candidates):
    return [(item["page"], item["chunk_index"]) for item in candidates]


class TestComparisonDetectionAndExpansion(unittest.TestCase):
    def test_detects_explicit_comparison_questions(self):
        for question in (
            "What are the three advantages of self-attention compared with "
            "recurrent layers?",
            "Why does self-attention have a shorter path length between "
            "distant positions than recurrent layers?",
            "What is the difference between self-attention and "
            "encoder-decoder attention?",
            "Compare dot-product attention and additive attention.",
            "Contrast the encoder stack with the decoder stack.",
            "What distinguishes approach A from approach B?",
        ):
            with self.subTest(question=question):
                self.assertTrue(
                    retrieval_service.is_comparison_question(question)
                )

    def test_does_not_misclassify_non_comparison_questions(self):
        for question in (
            "What is scaled dot-product attention? Explain with its formula.",
            "Why is the dot product scaled by the square root of the key "
            "dimension?",
            "How many attention heads are used in the base Transformer?",
            "Explain multi-head attention.",
            "What does this PDF say? Summarize its main contributions.",
        ):
            with self.subTest(question=question):
                self.assertFalse(
                    retrieval_service.is_comparison_question(question)
                )

    def test_comparison_question_suppresses_attention_subtopic_expansion(self):
        question = (
            "What is the difference between self-attention and "
            "encoder-decoder attention?"
        )
        self.assertEqual(retrieval_service.expand_query(question), question)

    def test_plain_attention_question_keeps_generic_attention_expansion(self):
        question = "What is scaled dot-product attention?"
        expanded = retrieval_service.expand_query(question)
        self.assertNotEqual(expanded, question)
        self.assertIn("multi-head attention", expanded)
        self.assertIn("scaled dot-product attention", expanded)

    def test_efficiency_comparison_gets_table_terms_not_attention_subtopics(self):
        question = (
            "What are the three advantages of self-attention compared with "
            "recurrent layers?"
        )
        expanded = retrieval_service.expand_query(question)
        self.assertIn("complexity per layer", expanded)
        self.assertIn("sequential operations", expanded)
        self.assertIn("table", expanded)
        self.assertNotIn("multi-head attention", expanded)
        self.assertNotIn("attention heads", expanded)


class TestTargetedCandidateFiltering(unittest.TestCase):
    def test_filters_front_matter_footnotes_and_reference_chunks(self):
        question = "What is scaled dot-product attention?"
        candidates = [
            make_candidate(
                1,
                2,
                "We show the model generalizes. *Equal contribution. "
                "Listing order is random. Noam proposed scaled dot-product "
                "attention.",
                distance=0.20,
                bm25_score=30.0,
            ),
            make_candidate(
                15,
                0,
                "References [1] A. Author, B. Author. A paper. 2017.",
                distance=0.25,
            ),
            make_candidate(
                4,
                0,
                "Scaled dot-product attention computes softmax(QKT/sqrt(dk))V.",
                distance=0.40,
            ),
        ]
        filtered = retrieval_service._filter_targeted_candidates(
            question,
            candidates,
        )
        self.assertEqual(pages(filtered), [(4, 0)])

    def test_reference_list_detection_does_not_flag_citation_table(self):
        table_rows = " ".join(
            f"Parser {index} (2014) [{30 + index}] WSJ only 90.{index}"
            for index in range(18)
        )
        table_text = (
            "Table 4: The Transformer generalizes well to English constituency "
            "parsing. " + table_rows
        )
        reference_entries = " ".join(
            f"[{index}] Author{index} Smith and Jane Doe. A study of widgets. "
            f"arXiv preprint arXiv:1706.0000{index}, 2017."
            for index in range(1, 10)
        )
        self.assertTrue(
            retrieval_service._is_reference_heavy(table_text),
            "fixture must contain enough citation markers to exercise the guard",
        )
        self.assertFalse(
            retrieval_service._is_front_or_back_matter(table_text)
        )
        self.assertTrue(
            retrieval_service._is_front_or_back_matter(reference_entries)
        )

        question = (
            "How did the four-layer Transformer perform on English "
            "constituency parsing?"
        )
        candidates = [
            make_candidate(
                10,
                0,
                table_text + " Transformer (4 layers) 91.3.",
                distance=0.30,
                bm25_score=12.0,
            ),
            make_candidate(
                9,
                2,
                "We trained a 4-layer transformer for English constituency "
                "parsing experiments.",
                distance=0.40,
                bm25_score=10.0,
            ),
        ]
        self.assertEqual(
            pages(
                retrieval_service._filter_targeted_candidates(
                    question,
                    candidates,
                )
            ),
            [(10, 0), (9, 2)],
        )

    def test_metadata_questions_bypass_boilerplate_and_distractor_filtering(self):
        candidates = [
            make_candidate(
                1,
                2,
                "*Equal contribution. Noam proposed scaled dot-product "
                "attention.",
                distance=0.20,
            ),
            make_candidate(
                15,
                0,
                "References [1] A. Author. A paper. 2017.",
                distance=0.25,
            ),
            make_candidate(
                4,
                0,
                "Scaled dot-product attention is defined on page 4.",
                distance=0.60,
            ),
        ]
        for question in (
            "What does the abstract say about the Transformer architecture?",
            "Who proposed scaled dot-product attention?",
            "What is in the references?",
            "What are the author contributions?",
            "Who are the authors of this paper?",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    retrieval_service._filter_targeted_candidates(
                        question,
                        candidates,
                    ),
                    candidates,
                )

    def test_generic_use_of_authors_is_not_metadata_question(self):
        question = (
            "What did the authors observe when they varied the number of "
            "attention heads?"
        )
        candidates = [
            make_candidate(
                1,
                2,
                "*Equal contribution. The authors proposed attention heads.",
                distance=0.20,
                bm25_score=25.0,
            ),
            make_candidate(
                9,
                1,
                "We observed that varying the number of attention heads changed "
                "results.",
                distance=0.50,
            ),
        ]
        self.assertEqual(
            pages(
                retrieval_service._filter_targeted_candidates(
                    question,
                    candidates,
                )
            ),
            [(9, 1)],
        )

    def test_non_comparison_filter_drops_far_low_coverage_distractors(self):
        question = (
            "Why is the dot product scaled by the square root of the key "
            "dimension?"
        )
        candidates = [
            make_candidate(
                4,
                2,
                "We suspect that for large values of dk, the dot products grow "
                "large in magnitude, so we scale the dot products by "
                "1/sqrt(dk).",
                distance=0.57,
                bm25_score=8.45,
            ),
            make_candidate(
                4,
                0,
                "Scaled dot-product attention computes dot products of queries "
                "and keys of dimension dk divided by the square root of the "
                "key dimension.",
                distance=0.68,
                bm25_score=16.42,
            ),
            make_candidate(
                9,
                1,
                "We varied the number of attention heads and key size in "
                "Table 3 for the base models.",
                distance=0.85,
                bm25_score=6.53,
            ),
            make_candidate(
                1,
                2,
                "*Equal contribution. Noam proposed scaled dot-product "
                "attention and multi-head attention.",
                distance=0.30,
                bm25_score=20.0,
            ),
        ]
        self.assertEqual(
            pages(
                retrieval_service._filter_targeted_candidates(
                    question,
                    candidates,
                )
            ),
            [(4, 2), (4, 0)],
        )

    def test_strong_lexical_match_can_survive_slightly_wider_margin(self):
        question = (
            "What hardware and training schedule did the paper report for the "
            "base and big Transformer models?"
        )
        candidates = [
            make_candidate(
                8,
                1,
                "The base and big Transformer models report training results.",
                distance=0.53,
                bm25_score=7.8,
            ),
            make_candidate(
                8,
                0,
                "The base Transformer model training summary.",
                distance=0.55,
                bm25_score=5.2,
            ),
            make_candidate(
                7,
                2,
                "Hardware and training schedule: the base and big Transformer "
                "models were trained on one machine with 8 GPUs.",
                distance=0.69,
                bm25_score=13.5,
            ),
            make_candidate(
                9,
                1,
                "The base model and big model report training schedule details.",
                distance=0.69,
                bm25_score=1.0,
            ),
        ]
        self.assertEqual(
            pages(
                retrieval_service._filter_targeted_candidates(
                    question,
                    candidates,
                )
            ),
            [(8, 1), (8, 0), (7, 2)],
        )

    def test_comparison_filter_requires_both_sides_and_phrase_support(self):
        question = (
            "What are the three advantages of self-attention compared with "
            "recurrent layers?"
        )
        candidates = [
            make_candidate(
                6,
                2,
                "Self-attention layers connect all positions with a constant "
                "number of sequential operations, whereas recurrent layers "
                "require O(n) sequential operations.",
                distance=0.30,
                bm25_score=20.0,
            ),
            make_candidate(
                6,
                0,
                "Table 1: Self-Attention and Recurrent layer complexity per "
                "layer and maximum path length for self-attention versus "
                "recurrent layers.",
                distance=0.32,
                bm25_score=20.0,
            ),
            make_candidate(
                5,
                1,
                "In decoder self-attention layers we prevent leftward "
                "information flow.",
                distance=0.25,
                bm25_score=20.0,
            ),
            make_candidate(
                8,
                1,
                "The encoder-decoder attention layers use queries from the "
                "decoder and keys from the encoder.",
                distance=0.28,
                bm25_score=20.0,
            ),
            make_candidate(
                9,
                0,
                "Attention and self ideas recur in recurrence across each "
                "layer.",
                distance=0.26,
                bm25_score=20.0,
            ),
        ]
        self.assertEqual(
            pages(
                retrieval_service._filter_targeted_candidates(
                    question,
                    candidates,
                )
            ),
            [(6, 2), (6, 0)],
        )

    def test_missing_distance_metadata_preserves_legacy_candidate_order(self):
        candidates = [
            make_candidate(2, 0, "Background on widget networks."),
            make_candidate(4, 0, "Scaled dot-product attention details."),
        ]
        self.assertEqual(
            retrieval_service._filter_targeted_candidates(
                "Explain scaled dot-product attention.",
                candidates,
            ),
            candidates,
        )


class TestRepresentativeSectionAnchors(unittest.TestCase):
    def test_representative_result_exposes_later_major_section_on_same_page(self):
        document_data = {
            "p1c0": {
                "page": 1,
                "chunk_index": 0,
                "text": (
                    "Survey on Widget Networks Abstract This survey reviews "
                    "widget networks. 1 Introduction Widgets are connected."
                ),
            },
            "p2c0": {
                "page": 2,
                "chunk_index": 0,
                "text": "2 Background Earlier widget models used simple rules.",
            },
            "p2c1": {
                "page": 2,
                "chunk_index": 1,
                "text": "More background details continue here.",
            },
            "p2c2": {
                "page": 2,
                "chunk_index": 2,
                "text": "3 Method We propose a new widget method.",
            },
            "p2c3": {
                "page": 2,
                "chunk_index": 3,
                "text": "Method details continue across the page.",
            },
        }
        ordered_ids = retrieval_service._ordered_chunk_ids(document_data)
        anchors = retrieval_service._top_level_anchor_indexes_by_page(
            document_data,
            ordered_ids,
        )
        self.assertEqual(anchors.get(2), [0, 2])

        results = retrieval_service.select_representative_chunks(
            document_data,
            2,
        )
        self.assertEqual([item["page"] for item in results], [1, 2])
        self.assertNotIn("representative_section_indexes", results[0])
        self.assertEqual(
            results[1].get("representative_section_indexes"),
            [0, 2],
        )


if __name__ == "__main__":
    unittest.main()
