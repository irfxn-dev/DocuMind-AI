import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from services.answer_validation import validate_answer  # noqa: E402
from services.settings import INSUFFICIENT_EVIDENCE_MESSAGE  # noqa: E402


EXACT_ABSTENTION = "The provided context is insufficient to answer this."


class TestNumericAndCitationPrecision(unittest.TestCase):
    def test_numeric_claim_not_present_on_cited_page_is_reported(self) -> None:
        result = validate_answer(
            "The English-French BLEU score is 41.0 (Page 8).",
            [8],
            "Page 8:\nThe English-French BLEU score is 41.8.",
        )

        self.assertTrue(result["numeric_warnings"])
        self.assertIn("41.0", result["numeric_warnings"][0])
        self.assertTrue(result["has_warnings"])

    def test_uncited_unsupported_numeric_claim_is_reported(self) -> None:
        result = validate_answer(
            "The model has 12 layers.",
            [4],
            "Page 4:\nThe model has 8 layers.",
        )

        self.assertTrue(result["numeric_warnings"])
        self.assertIn("12", result["numeric_warnings"][0])
        self.assertIn("uncited claim", result["numeric_warnings"][0])
        self.assertIn("relevant Page(s) 4", result["numeric_warnings"][0])
        self.assertTrue(result["has_warnings"])

    def test_uncited_numeric_claim_uses_relevant_evidence_only(self) -> None:
        result = validate_answer(
            "The model has 12 layers.",
            [4, 8],
            (
                "Page 4:\nThe model has 8 layers.\n\n"
                "Page 8:\nThe model has 12 attention heads."
            ),
        )

        self.assertTrue(result["numeric_warnings"])
        self.assertIn("12", result["numeric_warnings"][0])
        self.assertIn("relevant Page(s) 4", result["numeric_warnings"][0])
        self.assertNotIn("Page(s) 8", result["numeric_warnings"][0])

    def test_cited_unsupported_numeric_claim_is_reported(self) -> None:
        result = validate_answer(
            "The model has 12 layers (Page 4).",
            [4],
            "Page 4:\nThe model has 8 layers.",
        )

        self.assertTrue(result["numeric_warnings"])
        self.assertIn("12", result["numeric_warnings"][0])
        self.assertIn("cited claim", result["numeric_warnings"][0])
        self.assertIn("cited Page(s) 4", result["numeric_warnings"][0])

    def test_supported_cited_and_uncited_numeric_claims_are_not_flagged(self) -> None:
        cited = validate_answer(
            "The encoder has 8 layers (Page 4).",
            [4],
            "Page 4:\nThe encoder has 8 layers.",
        )
        self.assertEqual(cited["numeric_warnings"], [])
        self.assertFalse(cited["has_warnings"])

        uncited = validate_answer(
            "The encoder uses attention (Page 4). The encoder has 8 layers.",
            [4],
            "Page 4:\nThe encoder uses attention. The encoder has 8 layers.",
        )
        self.assertEqual(uncited["numeric_warnings"], [])
        self.assertEqual(uncited["uncited_claim_warnings"], [])
        self.assertFalse(uncited["has_warnings"])

    def test_unsupported_percentages_dates_and_measurements_are_reported(self) -> None:
        cases = [
            (
                "Page 4:\nAccuracy is 90%.",
                "Accuracy is 95%.",
                "95%",
            ),
            (
                "Page 4:\nThe model was published in 2017.",
                "The model was published in 2018.",
                "2018",
            ),
            (
                "Page 4:\nThe width is 2.5 mm.",
                "The width is 3.5 mm.",
                "3.5",
            ),
        ]
        for context, uncited_answer, number in cases:
            with self.subTest(number=number, mode="uncited"):
                result = validate_answer(uncited_answer, [4], context)
                self.assertTrue(result["numeric_warnings"])
                self.assertIn(number, result["numeric_warnings"][0])
                self.assertIn("uncited claim", result["numeric_warnings"][0])

            with self.subTest(number=number, mode="cited"):
                cited_answer = f"{uncited_answer[:-1]} (Page 4)."
                result = validate_answer(cited_answer, [4], context)
                self.assertTrue(result["numeric_warnings"])
                self.assertIn(number, result["numeric_warnings"][0])
                self.assertIn("cited claim", result["numeric_warnings"][0])

    def test_valid_latex_and_unicode_math_expressions_are_not_numeric_claims(self) -> None:
        context = (
            "Page 6:\n"
            "The complexity is O(n2 \u00b7 d). "
            "The model uses 2^10 tokens. "
            "The variable x_2 is used. "
            "The value is 10^{-3}. "
            "The ratio is \\frac{1}{2}. "
            "The root is \\sqrt{2}."
        )
        answers = [
            "The complexity is O(n\u00b2 \u00b7 d) (Page 6).",
            "The complexity is O(n^2 \\cdot d) (Page 6).",
            "The complexity is $O(n^2 \\cdot d)$ (Page 6).",
            "The model uses 2^10 tokens (Page 6).",
            "The variable x_2 is used (Page 6).",
            "The value is 10^{-3} (Page 6).",
            "The ratio is $\\frac{1}{2}$ (Page 6).",
            "The root is $\\sqrt{2}$ (Page 6).",
        ]
        for answer in answers:
            with self.subTest(answer=answer, mode="cited"):
                result = validate_answer(answer, [6], context)
                self.assertEqual(result["numeric_warnings"], [])
                self.assertFalse(result["has_warnings"])

            with self.subTest(answer=answer, mode="uncited"):
                uncited_answer = answer.replace(" (Page 6).", ".")
                result = validate_answer(uncited_answer, [6], context)
                self.assertEqual(result["numeric_warnings"], [])

    def test_response_sources_are_limited_to_cited_pages(self) -> None:
        retrieved = [
            {"page": 1, "chunk_index": 0, "text": "Author information."},
            {"page": 4, "chunk_index": 0, "text": "Attention formula."},
            {"page": 8, "chunk_index": 0, "text": "Table 2 BLEU scores."},
        ]
        context_pages = [
            {"page": 1, "text": "Author information."},
            {"page": 4, "text": "Attention formula."},
            {"page": 8, "text": "Table 2 BLEU scores."},
        ]
        with (
            patch("main.search_documents", return_value=retrieved),
            patch(
                "main.build_grounded_context",
                return_value=(
                    "Page 1:\nAuthor information.\n\n"
                    "Page 4:\nAttention formula.\n\n"
                    "Page 8:\nTable 2 BLEU scores.",
                    context_pages,
                ),
            ),
            patch(
                "main.generate_answer",
                return_value="Table 2 BLEU scores are reported here (Page 8).",
            ),
        ):
            response = TestClient(app).get(
                "/ask",
                params={"question": "What are the Table 2 scores?", "document_id": "doc-1"},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["source_pages"], [8])
        self.assertEqual([source["page"] for source in body["sources"]], [8])


class TestExactAbstentionAcrossPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_abstention_constant_matches_required_message(self) -> None:
        self.assertEqual(INSUFFICIENT_EVIDENCE_MESSAGE, EXACT_ABSTENTION)

    def test_no_retrieval_results_returns_exact_abstention(self) -> None:
        with (
            patch("main.search_documents", return_value=[]),
            patch("main.document_exists", return_value=True),
            patch("main.generate_answer") as mock_generate,
        ):
            response = self.client.get(
                "/ask",
                params={"question": "What does the document say?", "document_id": "doc-1"},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], EXACT_ABSTENTION)
        self.assertTrue(body["insufficient_evidence"])
        self.assertEqual(body["sources"], [])
        self.assertEqual(body["source_pages"], [])
        mock_generate.assert_not_called()

    def test_insufficient_retrieval_evidence_returns_exact_abstention(self) -> None:
        retrieved = [
            {"page": 2, "chunk_index": 0, "text": "Recurrent networks use GPU hardware."}
        ]
        with (
            patch("main.search_documents", return_value=retrieved),
            patch("main.has_sufficient_evidence", return_value=False),
            patch("main.build_grounded_context") as mock_context,
            patch("main.generate_answer") as mock_generate,
        ):
            response = self.client.get(
                "/ask",
                params={"question": "What is the capital of Mars?", "document_id": "doc-1"},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], EXACT_ABSTENTION)
        self.assertTrue(body["insufficient_evidence"])
        self.assertEqual(body["sources"], [])
        self.assertEqual(body["source_pages"], [])
        mock_context.assert_not_called()
        mock_generate.assert_not_called()

    def test_rejected_generations_return_exact_abstention(self) -> None:
        context = (
            "Page 4:\n"
            "Scaled dot-product attention uses softmax. The encoder has 8 layers.\n\n"
            "Page 2:\nThe Transformer architecture uses self-attention."
        )
        pages = [
            {
                "page": 4,
                "text": "Scaled dot-product attention uses softmax. The encoder has 8 layers.",
            },
            {
                "page": 2,
                "text": "The Transformer architecture uses self-attention.",
            },
        ]
        retrieved = [
            {"page": 4, "chunk_index": 0, "text": pages[0]["text"]},
            {"page": 2, "chunk_index": 0, "text": pages[1]["text"]},
        ]
        cases = [
            (
                "invalid_citation",
                "Scaled dot-product attention uses softmax (Page 9).",
                "invalid_citations",
            ),
            (
                "missing_citation",
                "Scaled dot-product attention uses softmax.",
                "missing_citations",
            ),
            (
                "cited_unsupported_numeric",
                "The encoder has 12 layers (Page 4).",
                "numeric_warnings",
            ),
            (
                "uncited_unsupported_numeric",
                "Scaled dot-product attention uses softmax (Page 4). "
                "The model has 12 layers.",
                "numeric_warnings",
            ),
            (
                "attribution_warning",
                "The Transformer architecture uses self-attention (Page 2). "
                "The architecture is based on the transformer model introduced "
                "by V. S. Vapnik and others.",
                "attribution_warnings",
            ),
        ]
        for label, generated, warning_key in cases:
            with self.subTest(label=label):
                with (
                    patch("main.search_documents", return_value=retrieved),
                    patch("main.has_sufficient_evidence", return_value=True),
                    patch(
                        "main.build_grounded_context",
                        return_value=(context, pages),
                    ),
                    patch("main.generate_answer", return_value=generated),
                ):
                    response = self.client.get(
                        "/ask",
                        params={
                            "question": "Explain the attention mechanism and layers.",
                            "document_id": "doc-1",
                        },
                    )

                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["answer"], EXACT_ABSTENTION)
                self.assertTrue(body["insufficient_evidence"])
                self.assertEqual(body["sources"], [])
                self.assertEqual(body["source_pages"], [])
                self.assertTrue(body["answer_validation"]["rejected_generation"])
                self.assertTrue(body["answer_validation"][warning_key])

    def test_generated_abstention_is_normalized_to_exact_message(self) -> None:
        context = "Page 2:\nThe Transformer architecture uses self-attention."
        pages = [{"page": 2, "text": "The Transformer architecture uses self-attention."}]
        retrieved = [
            {"page": 2, "chunk_index": 0, "text": pages[0]["text"]},
        ]
        with (
            patch("main.search_documents", return_value=retrieved),
            patch("main.has_sufficient_evidence", return_value=True),
            patch("main.build_grounded_context", return_value=(context, pages)),
            patch(
                "main.generate_answer",
                return_value="The document does not specify who introduced the Transformer.",
            ),
        ):
            response = self.client.get(
                "/ask",
                params={
                    "question": "Who introduced the Transformer?",
                    "document_id": "doc-1",
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], EXACT_ABSTENTION)
        self.assertTrue(body["insufficient_evidence"])
        self.assertEqual(body["sources"], [])
        self.assertEqual(body["source_pages"], [])


if __name__ == "__main__":
    unittest.main()
