import inspect
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from evaluation.answer_evaluation_v2 import (  # noqa: E402
    calculate_overlap,
    calculate_overlap_components,
    evaluate_answer,
    extract_cited_pages,
    extract_invalid_citations,
    tokenize,
    validate_citations,
)


SYNTHETIC_FIXTURE = {
    "synthetic": True,
    "question": "How does the encoder use attention?",
    "retrieved_chunks": [
        {
            "page": 3,
            "text": "The encoder uses self-attention for every position.",
        },
        {
            "page": 4,
            "text": "The encoder combines attention with a feed-forward network.",
        },
    ],
    "generated_answer": (
        "The encoder uses self-attention for every position (Page 3). "
        "The encoder uses self-attention and has twelve layers (Page 3). "
        "The encoder uses convolutional filters (Page 4). "
        "The encoder does not use self-attention (Page 3)."
    ),
    "expected_pages": [3, 4],
    "expected_evidence": [
        {
            "claim": "The encoder uses self-attention for every position.",
            "page": 3,
            "status": "supported",
        },
        {
            "claim": "The encoder uses self-attention and has twelve layers.",
            "page": 3,
            "status": "partially_supported",
        },
        {
            "claim": "The encoder uses convolutional filters.",
            "page": 4,
            "status": "unsupported",
        },
        {
            "claim": "The encoder does not use self-attention.",
            "page": 3,
            "status": "contradictory",
        },
    ],
}


class TestAnswerEvaluationV2(unittest.TestCase):
    def test_exact_overlap_components(self):
        components = calculate_overlap_components(
            "self attention attention",
            "self attention encoder encoder",
        )

        self.assertEqual(components["true_positives"], ["attention", "self"])
        self.assertEqual(components["false_positives"], ["encoder"])
        self.assertEqual(components["false_negatives"], [])
        self.assertEqual(components["precision"], 0.667)
        self.assertEqual(components["recall"], 1.0)
        self.assertEqual(components["f1"], 0.8)

    def test_empty_reference_and_candidate(self):
        empty_reference = calculate_overlap_components("", "answer")
        empty_candidate = calculate_overlap_components("reference", "")

        self.assertEqual(empty_reference["false_positives"], ["answer"])
        self.assertEqual(empty_reference["false_negatives"], [])
        self.assertEqual(empty_reference["precision"], 0.0)
        self.assertEqual(empty_reference["recall"], 0.0)
        self.assertEqual(empty_reference["f1"], 0.0)
        self.assertEqual(empty_candidate["false_positives"], [])
        self.assertEqual(empty_candidate["false_negatives"], ["reference"])
        self.assertEqual(empty_candidate["precision"], 0.0)
        self.assertEqual(empty_candidate["recall"], 0.0)
        self.assertEqual(empty_candidate["f1"], 0.0)

    def test_duplicate_tokens_do_not_change_overlap(self):
        result = calculate_overlap(
            "attention attention attention",
            "attention attention",
        )

        self.assertEqual(result, {"precision": 1.0, "recall": 1.0, "f1": 1.0})

    def test_stopwords_are_removed(self):
        self.assertEqual(
            tokenize("What is the encoder?"),
            ["encoder"],
        )
        self.assertEqual(
            tokenize("The encoder is available."),
            ["encoder", "available"],
        )

    def test_duplicate_citations_are_deduplicated(self):
        validation = validate_citations(
            "Supported (Page 3; Page 3).",
            [{"page": 3, "text": "Supporting evidence."}],
            [3],
        )

        self.assertEqual(validation["cited_pages"], [3])
        self.assertTrue(validation["all_citations_have_evidence"])

    def test_missing_citations_have_no_evidence(self):
        validation = validate_citations(
            "No source citation.",
            [{"page": 3, "text": "Supporting evidence."}],
            [3],
        )

        self.assertEqual(validation["cited_pages"], [])
        self.assertFalse(validation["has_citations"])
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_unexpected_citation_page_is_reported(self):
        validation = validate_citations(
            "Claim (Page 4).",
            [{"page": 3, "text": "Different evidence."}],
            [3],
        )

        self.assertEqual(validation["missing_from_context"], [4])
        self.assertEqual(validation["unexpected_pages"], [4])
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_invalid_or_unavailable_cited_pages(self):
        validation = validate_citations(
            "Claim (Page unavailable). Another claim (Page 99).",
            [{"page": 3, "text": "Supporting evidence."}],
            [3],
        )

        self.assertEqual(
            extract_invalid_citations("Claim (Page unavailable)."),
            ["unavailable"],
        )
        self.assertEqual(validation["invalid_citations"], ["unavailable"])
        self.assertEqual(validation["cited_pages"], [99])
        self.assertEqual(validation["missing_from_context"], [99])
        self.assertEqual(validation["available_pages"], [3])
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_empty_and_whitespace_only_chunk_text_are_not_evidence(self):
        for text in ("", " \t\n "):
            with self.subTest(text=text):
                validation = validate_citations(
                    "Claim (Page 3).",
                    [{"page": 3, "text": text}],
                    [3],
                )

                self.assertEqual(validation["available_pages"], [])
                self.assertEqual(validation["missing_from_context"], [3])
                self.assertFalse(validation["all_citations_have_evidence"])

    def test_missing_and_non_integer_page_metadata_are_ignored(self):
        validation = validate_citations(
            "Claim (Page 3).",
            [
                {"text": "Missing page metadata."},
                {"page": "3", "text": "Non-integer page metadata."},
            ],
            [3],
        )

        self.assertEqual(validation["available_pages"], [])
        self.assertEqual(validation["missing_from_context"], [3])
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_duplicate_chunks_on_one_page_are_aggregated(self):
        validation = validate_citations(
            "Claim (Page 3).",
            [
                {"page": 3, "text": "First evidence."},
                {"page": 3, "text": "Second evidence."},
            ],
            [3],
        )

        self.assertEqual(
            validation["evidence_by_page"],
            {3: ["First evidence.", "Second evidence."]},
        )
        self.assertTrue(validation["all_citations_have_evidence"])

    def test_duplicate_chunks_with_conflicting_text_are_preserved(self):
        validation = validate_citations(
            "Claim (Page 3).",
            [
                {"page": 3, "text": "The encoder uses attention."},
                {"page": 3, "text": "The encoder does not use attention."},
            ],
            [3],
        )

        self.assertEqual(
            validation["evidence_by_page"][3],
            [
                "The encoder uses attention.",
                "The encoder does not use attention.",
            ],
        )
        self.assertTrue(validation["all_citations_have_evidence"])

    def test_multiple_malformed_citation_forms_are_rejected(self):
        answer = (
            "A (Page unavailable). B (Page 3.5). C (Page -1). "
            "D (Page #). E (Page 3abc). F (P. 3)."
        )
        validation = validate_citations(
            answer,
            [{"page": 3, "text": "Supporting evidence."}],
            [3],
        )

        self.assertEqual(validation["cited_pages"], [3])
        self.assertEqual(
            validation["invalid_citations"],
            ["#", "-1", "3.5", "3abc", "unavailable"],
        )
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_mixed_valid_and_lowercase_malformed_citations_are_rejected(self):
        validation = validate_citations(
            "A (Page 3). B (page unavailable).",
            [{"page": 3, "text": "Supporting evidence."}],
            [3],
        )

        self.assertEqual(validation["cited_pages"], [3])
        self.assertEqual(validation["invalid_citations"], ["unavailable"])
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_malformed_citation_case_punctuation_and_whitespace(self):
        cases = (
            ("A [page unavailable].", ["unavailable"]),
            ("A (PAGE unavailable).", ["unavailable"]),
            ("A Page\t3.5.", ["3.5"]),
            ("A (page -1).", ["-1"]),
            ("A [PAGE #].", ["#"]),
            ("A page 3abc.", ["3abc"]),
            ("A (PAGE 0).", ["0"]),
            ("A (page).", ["missing"]),
        )

        for answer, expected_invalid in cases:
            with self.subTest(answer=answer):
                validation = validate_citations(
                    answer,
                    [{"page": 3, "text": "Supporting evidence."}],
                    [3],
                )

                self.assertEqual(validation["cited_pages"], [])
                self.assertEqual(
                    validation["invalid_citations"],
                    expected_invalid,
                )
                self.assertFalse(validation["all_citations_have_evidence"])

    def test_lowercase_malformed_citations_after_ordinary_text(self):
        cases = (
            ("A page unavailable", ["unavailable"]),
            ("A (page unavailable)", ["unavailable"]),
            ("Answer: page unavailable", ["unavailable"]),
            (
                "The answer cites page 3, but page unavailable is also present.",
                ["unavailable"],
            ),
        )

        for answer, expected_invalid in cases:
            with self.subTest(answer=answer):
                validation = validate_citations(
                    answer,
                    [{"page": 3, "text": "Supporting evidence."}],
                    [3],
                )

                self.assertEqual(
                    validation["cited_pages"],
                    [3] if "page 3" in answer else [],
                )
                self.assertEqual(
                    validation["invalid_citations"],
                    expected_invalid,
                )
                self.assertFalse(validation["all_citations_have_evidence"])

    def test_explicit_missing_page_statement_is_malformed(self):
        cases = (
            (
                "The answer says page unavailable without giving a page number.",
                ["unavailable"],
            ),
            (
                "The Answer Says Page Unavailable Without Giving A Page Number!",
                ["unavailable"],
            ),
            (
                "The answer says page\tunavailable without giving page number.",
                ["unavailable"],
            ),
        )

        for answer, expected_invalid in cases:
            with self.subTest(answer=answer):
                validation = validate_citations(
                    answer,
                    [{"page": 3, "text": "Supporting evidence."}],
                    [3],
                )

                self.assertEqual(validation["cited_pages"], [])
                self.assertEqual(
                    validation["invalid_citations"],
                    expected_invalid,
                )
                self.assertFalse(validation["all_citations_have_evidence"])

    def test_page_zero_and_negative_page_numbers_are_malformed(self):
        answer = "A (Page 0). B (Page -1)."
        validation = validate_citations(
            answer,
            [{"page": 0, "text": "Evidence."}, {"page": 1, "text": "Evidence."}],
            [0, 1],
        )

        self.assertEqual(validation["cited_pages"], [])
        self.assertEqual(validation["invalid_citations"], ["-1", "0"])
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_decimal_and_alphanumeric_page_numbers_are_malformed(self):
        answer = "A (Page 3.5). B (Page 3abc)."
        validation = validate_citations(
            answer,
            [{"page": 3, "text": "Evidence."}],
            [3],
        )

        self.assertEqual(validation["cited_pages"], [])
        self.assertEqual(validation["invalid_citations"], ["3.5", "3abc"])
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_existing_valid_citation_formats(self):
        answer = "A (Page 3). B [Page 4]. C Page: 5. D Page #6. E P. 7."
        validation = validate_citations(
            answer,
            [
                {"page": page, "text": f"Evidence for page {page}."}
                for page in range(3, 8)
            ],
            list(range(3, 8)),
        )

        self.assertEqual(validation["cited_pages"], [3, 4, 5, 6, 7])
        self.assertEqual(validation["invalid_citations"], [])
        self.assertTrue(validation["all_citations_have_evidence"])

    def test_exact_citation_parser_outputs(self):
        cases = (
            ("Page 3", {3}, []),
            ("(Page 3)", {3}, []),
            ("[Page 3]", {3}, []),
            ("Page: 3", {3}, []),
            ("Page #3", {3}, []),
            ("P. 3", {3}, []),
            ("Page 3.5", set(), ["3.5"]),
            ("Page -1", set(), ["-1"]),
            ("Page #", set(), ["#"]),
            ("Page 3abc", set(), ["3abc"]),
            ("Page 0", set(), ["0"]),
            ("Page", set(), ["missing"]),
            ("Page 3; Page 4", {3, 4}, []),
        )

        for answer, expected_pages, expected_invalid in cases:
            with self.subTest(answer=answer):
                self.assertEqual(
                    extract_cited_pages(answer),
                    expected_pages,
                )
                self.assertEqual(
                    extract_invalid_citations(answer),
                    expected_invalid,
                )

    def test_expected_pages_none_and_empty_list(self):
        chunks = [{"page": 3, "text": "Evidence."}]
        for expected_pages in (None, []):
            with self.subTest(expected_pages=expected_pages):
                validation = validate_citations(
                    "Claim (Page 3).",
                    chunks,
                    expected_pages,
                )

                self.assertEqual(validation["expected_pages"], [])
                self.assertEqual(
                    validation["unexpected_pages"],
                    [] if expected_pages is None else [3],
                )
                self.assertTrue(validation["all_citations_have_evidence"])

    def test_ordinary_page_prose_is_not_a_citation(self):
        prose_examples = (
            "This page discusses the encoder.",
            "The page number is shown above.",
            "A page is unavailable in this document.",
            "The page contains useful information.",
            "The answer says page information is unavailable.",
            "The answer says page content is unavailable.",
            "The answer says page information is missing.",
            "The page discusses unavailable documents.",
            "The Answer Says Page Information Is Unavailable.",
            "THE ANSWER SAYS PAGE CONTENT IS UNAVAILABLE!",
            "The Answer Says Page Information Is Missing?",
            "The Page Discusses Unavailable Documents.",
            "The answer says page information is unavailable!",
            "The answer says page content is unavailable?",
        )

        for answer in prose_examples:
            with self.subTest(answer=answer):
                validation = validate_citations(
                    answer,
                    [{"page": 3, "text": "Evidence."}],
                    [3],
                )

                self.assertEqual(validation["cited_pages"], [])
                self.assertEqual(validation["invalid_citations"], [])
                self.assertFalse(validation["has_citations"])
                self.assertFalse(validation["all_citations_have_evidence"])

    def test_standalone_page_label_is_malformed(self):
        validation = validate_citations(
            "Claim (Page).",
            [{"page": 3, "text": "Evidence."}],
            [3],
        )

        self.assertEqual(validation["cited_pages"], [])
        self.assertEqual(validation["invalid_citations"], ["missing"])
        self.assertFalse(validation["all_citations_have_evidence"])

    def test_page_existence_does_not_assert_semantic_support(self):
        validation = validate_citations(
            "The encoder uses self-attention (Page 3).",
            [{"page": 3, "text": "The encoder uses convolutional filters."}],
            [3],
        )

        self.assertTrue(validation["all_citations_have_evidence"])
        self.assertEqual(
            validation["evidence_by_page"][3],
            ["The encoder uses convolutional filters."],
        )

    def test_synthetic_fixture_covers_claim_statuses(self):
        statuses = {
            item["status"] for item in SYNTHETIC_FIXTURE["expected_evidence"]
        }
        validation = validate_citations(
            SYNTHETIC_FIXTURE["generated_answer"],
            SYNTHETIC_FIXTURE["retrieved_chunks"],
            SYNTHETIC_FIXTURE["expected_pages"],
        )

        self.assertTrue(SYNTHETIC_FIXTURE["synthetic"])
        self.assertEqual(
            statuses,
            {"supported", "partially_supported", "unsupported", "contradictory"},
        )
        self.assertEqual(validation["cited_pages"], [3, 4])
        self.assertEqual(validation["missing_from_context"], [])
        self.assertEqual(validation["unexpected_pages"], [])
        self.assertTrue(validation["all_citations_have_evidence"])

    def test_evaluate_answer_signature_and_return_keys_are_unchanged(self):
        parameters = list(inspect.signature(evaluate_answer).parameters)
        result = evaluate_answer(
            "question",
            "answer",
            "reference",
            "context",
            [3],
        )

        self.assertEqual(
            parameters,
            [
                "question",
                "generated_answer",
                "expected_answer",
                "context",
                "expected_pages",
            ],
        )
        self.assertEqual(
            set(result),
            {"correctness", "relevance", "faithfulness", "citation_accuracy"},
        )

    def test_existing_fixture_metrics_are_unchanged(self):
        result = evaluate_answer(
            "What is self-attention?",
            (
                "Self-attention allows each position in a sequence "
                "to attend to other positions in the same sequence. "
                "It is used in the Transformer encoder. (Page 5)"
            ),
            (
                "Self-attention allows each position in a sequence "
                "to attend to other positions in the same sequence."
            ),
            (
                "The encoder contains self-attention layers. "
                "In a self-attention layer, all keys, values and queries "
                "come from the same place, the output of the previous "
                "layer in the encoder."
            ),
            [5],
        )

        self.assertEqual(
            result["relevance"],
            {"precision": 0.133, "recall": 1.0, "f1": 0.235},
        )
        self.assertEqual(
            result["faithfulness"],
            {"precision": 0.267, "recall": 0.267, "f1": 0.267},
        )
        self.assertEqual(
            result["citation_accuracy"],
            {"precision": 1.0, "recall": 1.0, "f1": 1.0},
        )


if __name__ == "__main__":
    unittest.main()
