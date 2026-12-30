import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services import answer_context, answer_validation  # noqa: E402


DOCUMENT_ID = "doc-1"


class FakeCollection:
    def __init__(self, documents_by_page):
        self.documents = []
        self.metadatas = []
        for page, texts in documents_by_page.items():
            for index, text in enumerate(texts):
                self.documents.append(text)
                self.metadatas.append(
                    {
                        "document_id": DOCUMENT_ID,
                        "page": page,
                        "chunk_index": index,
                    }
                )

    def get(self, where, include):  # noqa: ARG002
        return {
            "documents": list(self.documents),
            "metadatas": list(self.metadatas),
        }


class FailingCollection:
    def get(self, where, include):  # noqa: ARG002
        raise RuntimeError("collection unavailable")


def make_chunk(page, chunk_index, text):
    return {"page": page, "chunk_index": chunk_index, "text": text}


class TestMergePageChunks(unittest.TestCase):
    def test_merges_in_chunk_order_and_removes_overlap(self):
        overlap = "shared overlap content block"
        chunks = [
            make_chunk(4, 1, f"{overlap} two continues here."),
            make_chunk(4, 0, f"First part {overlap}"),
        ]
        merged = answer_context.merge_page_chunks(chunks)
        self.assertEqual(
            merged,
            f"First part {overlap} two continues here.",
        )

    def test_ignores_empty_or_invalid_chunks(self):
        chunks = [
            make_chunk(2, 0, "Valid text."),
            {"page": 2, "chunk_index": 1, "text": "   "},
            {"page": 2, "chunk_index": 2},
            "not-a-chunk",
        ]
        self.assertEqual(answer_context.merge_page_chunks(chunks), "Valid text.")


class TestBuildGroundedContext(unittest.TestCase):
    def test_expands_top_page_and_next_page_prefix(self):
        collection = FakeCollection(
            {
                6: [
                    "Table one complexity rows.",
                    "Positional encoding details.",
                    "Section four three desiderata start.",
                    "Desiderata continuation and path length.",
                    "Page six final sentence when the sequence",
                ],
                7: [
                    "length is smaller than dimension d.",
                    "Retrieved chunk on page seven.",
                    "Later unrelated training text.",
                ],
                5: ["Page five unrelated retrieved chunk."],
            }
        )
        retrieved = [
            make_chunk(6, 2, "Section four three desiderata start."),
            make_chunk(5, 0, "Page five unrelated retrieved chunk."),
            make_chunk(7, 1, "Retrieved chunk on page seven."),
        ]
        context, pages = answer_context.build_grounded_context(
            DOCUMENT_ID,
            retrieved,
            collection=collection,
        )

        self.assertEqual([page["page"] for page in pages], [6, 5, 7])
        self.assertIn("Table one complexity rows.", context)
        self.assertIn("Page six final sentence when the sequence", context)
        self.assertIn("length is smaller than dimension d.", context)
        self.assertIn("Retrieved chunk on page seven.", context)
        self.assertNotIn("Later unrelated training text.", context)
        self.assertIn("Page five unrelated retrieved chunk.", context)
        # Generation sees the highest-ranked evidence first, with explicit
        # labels retained for exact citation assignment.
        self.assertLess(context.index("Page 6:"), context.index("Page 5:"))
        self.assertLess(context.index("Page 5:"), context.index("Page 7:"))

    def test_other_pages_contribute_only_retrieved_chunks(self):
        collection = FakeCollection(
            {
                4: ["Top page full text.", "Top page second chunk."],
                2: ["Neighbor before retrieved.", "Retrieved chunk text.", "Neighbor after."],
            }
        )
        retrieved = [
            make_chunk(4, 0, "Top page full text."),
            make_chunk(2, 1, "Retrieved chunk text."),
        ]
        context, pages = answer_context.build_grounded_context(
            DOCUMENT_ID,
            retrieved,
            collection=collection,
        )
        self.assertEqual([page["page"] for page in pages], [4, 2])
        self.assertIn("Top page second chunk.", context)
        self.assertIn("Retrieved chunk text.", context)
        self.assertNotIn("Neighbor before retrieved.", context)
        self.assertNotIn("Neighbor after.", context)

    def test_falls_back_to_retrieved_chunks_when_collection_fails(self):
        retrieved = [
            make_chunk(4, 0, "Retrieved text."),
            make_chunk(2, 1, "Another chunk."),
        ]
        context, pages = answer_context.build_grounded_context(
            DOCUMENT_ID,
            retrieved,
            collection=FailingCollection(),
        )
        self.assertIn("Retrieved text.", context)
        self.assertIn("Another chunk.", context)
        self.assertEqual([page["page"] for page in pages], [4, 2])

    def test_respects_character_budget(self):
        collection = FakeCollection(
            {
                1: ["A" * 200],
                2: ["B" * 200],
            }
        )
        retrieved = [
            make_chunk(1, 0, "A" * 200),
            make_chunk(2, 0, "B" * 200),
        ]
        context, pages = answer_context.build_grounded_context(
            DOCUMENT_ID,
            retrieved,
            collection=collection,
            max_chars=230,
        )
        self.assertEqual([page["page"] for page in pages], [1])
        self.assertEqual(pages[0]["text"], "A" * 200)
        self.assertEqual(len(context), len("Page 1:\n") + 200)
        self.assertLessEqual(len(context), 230)

    def test_returns_empty_for_missing_inputs(self):
        self.assertEqual(answer_context.build_grounded_context("", []), ("", []))
        self.assertEqual(answer_context.build_grounded_context(DOCUMENT_ID, []), ("", []))
        with self.assertRaises(ValueError):
            answer_context.build_grounded_context(DOCUMENT_ID, [], max_chars=0)

    def test_representative_summary_page_one_drops_author_legal_and_footnotes(self):
        collection = FakeCollection(
            {
                1: [
                    "Provided proper attribution is provided, Example Publisher "
                    "hereby grants permission to reproduce the tables and "
                    "figures in this paper solely for use in journalistic or "
                    "scholarly works. Widgets at Scale Alice Smith∗ Bob Jones∗ "
                    "Example Labs alice@example.org bob@example.org Abstract "
                    "This paper studies widget networks and their performance.",
                    "We propose a compact widget architecture and report strong "
                    "results on two benchmarks. ∗Equal contribution. Listing "
                    "order is random. Alice proposed the widget idea and Bob "
                    "implemented it.",
                    "∗Equal contribution. Bob designed evaluation. Work "
                    "performed while at Example Labs. 31st Conference on "
                    "Widget Systems.",
                ]
            }
        )
        retrieved = [
            {
                **make_chunk(
                    1,
                    0,
                    "Provided proper attribution is provided, Example Publisher "
                    "hereby grants permission to reproduce the tables and "
                    "figures in this paper solely for use in journalistic or "
                    "scholarly works. Widgets at Scale Alice Smith∗ Bob Jones∗ "
                    "Example Labs alice@example.org bob@example.org Abstract "
                    "This paper studies widget networks and their performance.",
                ),
                "representative": True,
                "retrieval_mode": "representative_summary",
            }
        ]
        context, pages = answer_context.build_grounded_context(
            DOCUMENT_ID,
            retrieved,
            collection=collection,
        )

        self.assertEqual([page["page"] for page in pages], [1])
        self.assertIn("Widgets at Scale", context)
        self.assertIn("Abstract This paper studies widget networks", context)
        self.assertIn("report strong results on two benchmarks", context)
        for noise in (
            "grants permission",
            "alice@example.org",
            "bob@example.org",
            "Equal contribution",
            "Listing order is random",
            "Alice proposed the widget idea",
            "Work performed while at",
            "31st Conference on Widget Systems",
            "Example Labs",
        ):
            self.assertNotIn(noise, context)

    def test_representative_summary_includes_continuations_and_excludes_backmatter(self):
        collection = FakeCollection(
            {
                1: [
                    "Survey on Widget Networks\nAbstract This survey reviews "
                    "widget networks and their applications."
                ],
                2: [
                    "2 Background Earlier widget models used simple rules.",
                    "Background continuation with more detail.",
                    "Unincluded middle chunk tail.",
                    "tail of previous section that should not leak. "
                    "3 Method We propose a new widget method.",
                    "Method continuation describes the encoder-decoder.",
                ],
                10: [
                    "10 Results Widget networks achieve strong scores.",
                    "Results continuation reports 91.3 on the benchmark. "
                    "11 Conclusion We presented the widget network. Future "
                    "work includes audio. Acknowledgements We thank reviewers. "
                    "References [1] A. Author. Paper. 2020.",
                ],
            }
        )
        retrieved = [
            {
                **make_chunk(
                    1,
                    0,
                    "Survey on Widget Networks\nAbstract This survey reviews "
                    "widget networks and their applications.",
                ),
                "representative": True,
                "retrieval_mode": "representative_summary",
            },
            {
                **make_chunk(
                    2,
                    0,
                    "2 Background Earlier widget models used simple rules.",
                ),
                "representative": True,
                "retrieval_mode": "representative_summary",
                "representative_section_indexes": [0, 3],
            },
            {
                **make_chunk(
                    10,
                    0,
                    "10 Results Widget networks achieve strong scores.",
                ),
                "representative": True,
                "retrieval_mode": "representative_summary",
            },
        ]
        context, pages = answer_context.build_grounded_context(
            DOCUMENT_ID,
            retrieved,
            collection=collection,
        )

        self.assertEqual([page["page"] for page in pages], [1, 2, 10])
        self.assertIn("Survey on Widget Networks", context)
        self.assertIn("Background continuation with more detail.", context)
        self.assertIn("3 Method We propose a new widget method.", context)
        self.assertIn("Method continuation describes the encoder-decoder.", context)
        self.assertIn("Results continuation reports 91.3", context)
        self.assertIn("Future work includes audio.", context)
        self.assertNotIn("tail of previous section that should not leak", context)
        self.assertNotIn("Unincluded middle chunk tail.", context)
        self.assertNotIn("We thank reviewers", context)
        self.assertNotIn("References", context)
        self.assertNotIn("[1] A. Author", context)


class TestAnswerValidation(unittest.TestCase):
    def test_extracts_various_citation_formats(self):
        answer = (
            "First claim (Page 4). Second claim (Pages 5, 7). "
            "Third claim (p. 6). See Page 3 as well."
        )
        self.assertEqual(
            answer_validation.extract_cited_pages(answer),
            [3, 4, 5, 6, 7],
        )

    def test_flags_invalid_and_missing_citations(self):
        available = [4, 6]
        context = "Page 4: Attention. Page 6: Complexity O(n2 · d)."
        invalid = answer_validation.validate_answer(
            "A claim (Page 9).",
            available,
            context,
        )
        self.assertEqual(invalid["invalid_citations"], [9])
        self.assertTrue(invalid["has_warnings"])

        missing = answer_validation.validate_answer(
            "A claim without citation.",
            available,
            context,
        )
        self.assertTrue(missing["missing_citations"])

        insufficient = answer_validation.validate_answer(
            "The provided context is insufficient to answer this.",
            available,
            context,
        )
        self.assertTrue(insufficient["is_insufficient_context"])
        self.assertFalse(insufficient["missing_citations"])

        valid = answer_validation.validate_answer(
            "Attention uses softmax (Page 4). Complexity is O(n² · d) (Page 6).",
            available,
            context,
        )
        self.assertTrue(valid["all_citations_available"])
        self.assertFalse(valid["missing_citations"])
        self.assertEqual(valid["unsupported_expressions"], [])
        self.assertFalse(valid["has_warnings"])
        self.assertFalse(valid["semantic_validation_performed"])

        latex = answer_validation.validate_answer(
            "Complexity is $O(n^2 \\cdot d)$ (Page 6).",
            available,
            context,
        )
        self.assertEqual(latex["unsupported_expressions"], [])
        self.assertFalse(latex["has_warnings"])

    def test_flags_big_o_expressions_not_present_in_context(self):
        context = (
            "Page 7: Self-attention is faster when n < d. "
            "Table: Self-Attention O(n2 · d), Recurrent O(n · d2)."
        )
        answer = (
            "Self-attention is O(n^2 · d) and recurrence is O(n · d^2) (Page 7). "
            "A recurrent layer is O(n · k) here (Page 7)."
        )
        result = answer_validation.validate_answer(answer, [7], context)
        self.assertEqual(result["unsupported_expressions"], ["O(n · k)"])
        self.assertTrue(result["has_warnings"])


ATTRIBUTION_CONTEXT = (
    "Page 1:\n"
    "Attention Is All You Need\n"
    "Ashish Vaswani, Noam Shazeer, and colleagues\n"
    "Abstract\n"
    "We propose a new simple network architecture, the Transformer. "
    "The Transformer was introduced by Ashish Vaswani and colleagues in 2017.\n\n"
    "Page 2:\n"
    "The Transformer architecture replaces recurrence with self-attention. "
    "The architecture is based on attention mechanisms.\n\n"
    "Page 8:\n"
    "References\n"
    "[64] A. Vaswani, N. Shazeer, et al. Attention is all you need. 2017.\n"
    "[99] V. S. Vapnik, Statistical Learning Theory. 1995."
)


class TestAttributionGrounding(unittest.TestCase):
    def test_exact_vapnik_transformer_hallucination_is_flagged(self):
        answer = (
            "The architecture is based on the transformer model introduced by "
            "V. S. Vapnik and others."
        )
        result = answer_validation.validate_answer(
            answer, [1, 2, 8], ATTRIBUTION_CONTEXT
        )
        joined = " ".join(result["attribution_warnings"])
        self.assertIn("V. S. Vapnik", joined)
        self.assertIn("reference/bibliography", joined)
        self.assertTrue(result["has_warnings"])
        self.assertFalse(result["semantic_validation_performed"])
        self.assertIn(
            "attribution_and_invention_support",
            result["deterministic_checks_performed"],
        )

    def test_reference_list_name_is_not_evidence_of_invention(self):
        answer = "The Transformer was introduced by V. S. Vapnik (Page 8)."
        result = answer_validation.validate_answer(
            answer, [1, 2, 8], ATTRIBUTION_CONTEXT
        )
        joined = " ".join(result["attribution_warnings"])
        self.assertIn("V. S. Vapnik", joined)
        self.assertIn("reference/bibliography", joined)

    def test_absent_author_or_inventor_name_is_flagged(self):
        context = "Page 2:\nThe Transformer architecture uses self-attention."
        answer = "The Transformer was invented by Jane Doe (Page 2)."
        result = answer_validation.validate_answer(answer, [2], context)
        self.assertEqual(len(result["attribution_warnings"]), 1)
        self.assertIn("Jane Doe", result["attribution_warnings"][0])
        self.assertIn("does not appear", result["attribution_warnings"][0])

    def test_active_voice_author_claim_without_explicit_support_is_flagged(self):
        context = (
            "Page 2:\n"
            "Alice Smith thanked the reviewers in the acknowledgements."
        )
        answer = "Alice Smith wrote the Transformer paper (Page 2)."
        result = answer_validation.validate_answer(answer, [2], context)
        joined = " ".join(result["attribution_warnings"])
        self.assertIn("Alice Smith", joined)
        self.assertIn("not explicitly supported", joined)

    def test_explicit_vaswani_transformer_attribution_is_not_flagged(self):
        answer = (
            "The Transformer was introduced by Ashish Vaswani and colleagues "
            "in 2017 (Page 1)."
        )
        result = answer_validation.validate_answer(
            answer, [1, 2, 8], ATTRIBUTION_CONTEXT
        )
        self.assertEqual(result["attribution_warnings"], [])
        self.assertFalse(result["has_warnings"])

    def test_active_voice_vaswani_attribution_is_not_flagged(self):
        answer = (
            "Ashish Vaswani and colleagues introduced the Transformer in 2017 "
            "(Page 1)."
        )
        result = answer_validation.validate_answer(
            answer, [1, 2, 8], ATTRIBUTION_CONTEXT
        )
        self.assertEqual(result["attribution_warnings"], [])
        self.assertFalse(result["has_warnings"])

    def test_front_matter_authors_with_proposal_statement_are_supported(self):
        context = (
            "Page 1:\n"
            "Attention Is All You Need\n"
            "Ashish Vaswani and colleagues\n"
            "Abstract\n"
            "We propose the Transformer, a new network architecture."
        )
        answer = (
            "The Transformer was proposed by Ashish Vaswani and colleagues "
            "(Page 1)."
        )
        result = answer_validation.validate_answer(answer, [1], context)
        self.assertEqual(result["attribution_warnings"], [])

    def test_unsupported_year_in_attribution_claim_is_flagged(self):
        context = (
            "Page 1:\n"
            "Ashish Vaswani and colleagues introduced the Transformer."
        )
        answer = (
            "Ashish Vaswani and colleagues introduced the Transformer in 2017 "
            "(Page 1)."
        )
        result = answer_validation.validate_answer(answer, [1], context)
        joined = " ".join(result["attribution_warnings"])
        self.assertIn("2017", joined)
        self.assertIn("not present", joined)

    def test_abstention_on_unknown_attribution_is_not_flagged(self):
        answer = "The document does not specify who introduced the Transformer."
        result = answer_validation.validate_answer(
            answer, [1, 2, 8], ATTRIBUTION_CONTEXT
        )
        self.assertTrue(result["is_insufficient_context"])
        self.assertFalse(result["missing_citations"])
        self.assertEqual(result["attribution_warnings"], [])
        self.assertFalse(result["has_warnings"])

    def test_negated_vapnik_attribution_is_not_flagged(self):
        answer = (
            "The Transformer was not introduced by V. S. Vapnik (Page 1)."
        )
        result = answer_validation.validate_answer(
            answer, [1, 2, 8], ATTRIBUTION_CONTEXT
        )
        self.assertEqual(result["attribution_warnings"], [])

    def test_grounded_attribution_and_comparison_are_preserved(self):
        context = (
            ATTRIBUTION_CONTEXT
            + "\n\nPage 6:\n"
            "Self-attention layers are faster than recurrent layers when "
            "n is smaller than d."
        )
        answer = (
            "The Transformer was introduced by Ashish Vaswani and colleagues "
            "(Page 1). Self-attention layers are faster than recurrent layers "
            "when n is smaller than d (Page 6)."
        )
        result = answer_validation.validate_answer(
            answer, [1, 2, 6, 8], context
        )
        self.assertEqual(result["attribution_warnings"], [])
        self.assertEqual(result["comparison_warnings"], [])
        self.assertFalse(result["has_warnings"])


class TestAskEndpointEvidenceFlow(unittest.TestCase):
    def test_ask_sends_expanded_context_and_returns_validation(self):
        from main import app

        retrieved = [
            make_chunk(4, 0, "Scaled dot-product attention formula."),
            make_chunk(6, 2, "Three desiderata intro."),
        ]
        expanded_context = (
            "Page 4:\nScaled dot-product attention formula and scaling rationale.\n\n"
            "Page 6:\nThree desiderata intro and table O(n2 · d)."
        )
        expanded_pages = [
            {"page": 4, "text": "Scaled dot-product attention formula and scaling rationale."},
            {"page": 6, "text": "Three desiderata intro and table O(n2 · d)."},
        ]
        captured = {}

        def fake_generate(question, context):
            captured["question"] = question
            captured["context"] = context
            return "Self-attention costs O(n² · d) (Page 6)."

        with (
            patch("main.search_documents", return_value=retrieved),
            patch(
                "main.build_grounded_context",
                return_value=(expanded_context, expanded_pages),
            ) as mock_context,
            patch("main.generate_answer", side_effect=fake_generate),
        ):
            client = TestClient(app)
            response = client.get(
                "/ask",
                params={"question": "What is the complexity?", "document_id": DOCUMENT_ID},
            )

        self.assertEqual(response.status_code, 200)
        mock_context.assert_called_once_with(
            document_id=DOCUMENT_ID,
            retrieved_chunks=retrieved,
        )
        self.assertEqual(captured["context"], expanded_context)
        body = response.json()
        self.assertEqual(body["retrieved_chunks"], 2)
        self.assertEqual(body["source_pages"], [4, 6])
        self.assertEqual(len(body["sources"]), 2)
        self.assertEqual(
            body["sources"][1]["excerpt"],
            "Three desiderata intro and table O(n2 · d).",
        )
        self.assertTrue(body["answer_validation"]["all_citations_available"])
        self.assertEqual(body["answer_validation"]["cited_pages"], [6])
        self.assertFalse(body["answer_validation"]["has_warnings"])

        # The retrieval search API keeps returning its existing chunk shape.
        with patch("main.search_documents", return_value=retrieved):
            search_response = client.get(
                "/search",
                params={"question": "What is the complexity?", "document_id": DOCUMENT_ID},
            )
        self.assertEqual(search_response.status_code, 200)
        self.assertEqual(search_response.json()["results"], retrieved)

    def test_ask_short_circuits_unrelated_retrieval_without_calling_llm(self):
        from main import app

        retrieved = [
            {
                **make_chunk(2, 0, "Recurrent networks are trained on GPU hardware."),
                "distance": 0.92,
            }
        ]
        with (
            patch("main.search_documents", return_value=retrieved),
            patch("main.build_grounded_context") as mock_context,
            patch("main.generate_answer") as mock_generate,
        ):
            client = TestClient(app)
            response = client.get(
                "/ask",
                params={
                    "question": "What is the capital of Mars?",
                    "document_id": DOCUMENT_ID,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["insufficient_evidence"])
        self.assertEqual(body["sources"], [])
        self.assertEqual(body["source_pages"], [])
        self.assertEqual(body["retrieved_chunks"], 1)
        self.assertEqual(
            body["answer"],
            "The provided context is insufficient to answer this.",
        )
        self.assertFalse(body["answer_validation"]["missing_citations"])
        self.assertFalse(body["answer_validation"]["has_warnings"])
        mock_context.assert_not_called()
        mock_generate.assert_not_called()

    def test_ask_exposes_unsupported_attribution_warning(self):
        from main import app

        text = "The Transformer architecture uses self-attention."
        retrieved = [make_chunk(2, 0, text)]
        context = f"Page 2:\n{text}"
        pages = [{"page": 2, "text": text}]
        with (
            patch("main.search_documents", return_value=retrieved),
            patch(
                "main.build_grounded_context",
                return_value=(context, pages),
            ),
            patch(
                "main.generate_answer",
                return_value=(
                    "The architecture is based on the transformer model "
                    "introduced by V. S. Vapnik and others."
                ),
            ),
        ):
            client = TestClient(app)
            response = client.get(
                "/ask",
                params={
                    "question": "Explain the Transformer architecture.",
                    "document_id": DOCUMENT_ID,
                },
            )

        self.assertEqual(response.status_code, 200)
        validation = response.json()["answer_validation"]
        joined = " ".join(validation["attribution_warnings"])
        self.assertIn("V. S. Vapnik", joined)
        self.assertIn("does not appear", joined)
        self.assertTrue(validation["has_warnings"])
        self.assertFalse(validation["semantic_validation_performed"])

    def test_ask_allows_relevant_retrieval_with_distance_metadata(self):
        from main import app

        retrieved = [
            {
                **make_chunk(4, 0, "Scaled dot-product attention uses softmax."),
                "distance": 0.25,
            }
        ]
        context = "Page 4:\nScaled dot-product attention uses softmax."
        pages = [{"page": 4, "text": "Scaled dot-product attention uses softmax."}]
        with (
            patch("main.search_documents", return_value=retrieved),
            patch(
                "main.build_grounded_context",
                return_value=(context, pages),
            ),
            patch(
                "main.generate_answer",
                return_value="Scaled dot-product attention uses softmax (Page 4).",
            ) as mock_generate,
        ):
            client = TestClient(app)
            response = client.get(
                "/ask",
                params={
                    "question": "What is scaled dot-product attention?",
                    "document_id": DOCUMENT_ID,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertFalse(body["insufficient_evidence"])
        self.assertEqual(body["source_pages"], [4])
        mock_generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
