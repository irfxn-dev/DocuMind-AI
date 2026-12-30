import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services import answer_context, answer_validation, chunk_service  # noqa: E402
from services import ollama_service, pdf_service, vector_service  # noqa: E402
from services.settings import SHARED_SYSTEM_INSTRUCTION  # noqa: E402


DOCUMENT_ID = "doc-notes-test"


def make_span(text, x0, baseline, width, size=11.0):
    return {
        "text": text,
        "bbox": (x0, baseline - size, x0 + width, baseline + 2.0),
        "origin": (x0, baseline),
        "size": size,
        "font": "Helvetica",
    }


def make_text_block(lines):
    return {
        "type": 0,
        "lines": [{"spans": spans} for spans in lines],
    }


class FakePage:
    def __init__(self, blocks, number=0):
        self.number = number
        self._blocks = blocks

    def get_text(self, kind, sort=False):
        self.last_call = (kind, sort)
        return {"blocks": self._blocks}


class TestPdfExtractionGeometry(unittest.TestCase):
    def test_annotates_superscripts_and_subscripts_from_span_geometry(self):
        page = FakePage(
            [
                make_text_block(
                    [
                        [
                            make_span("The dimension d", 72, 100, 81),
                            make_span("model", 153.5, 99.0, 20, size=7),
                        ],
                        [
                            make_span("values of dimension d", 72, 200, 123),
                            make_span("k", 195.2, 202.2, 4, size=7),
                        ],
                        [
                            make_span("√", 72, 300, 6, size=7),
                            make_span("d", 78, 300, 6),
                            make_span("k", 84.2, 302.0, 4, size=7),
                        ],
                    ]
                )
            ]
        )

        result = pdf_service._extract_page(page)

        self.assertEqual(page.last_call, ("dict", False))
        self.assertIn("The dimension d^{model}", result["text"])
        self.assertIn("values of dimension d_{k}", result["text"])
        self.assertIn("√d_{k}", result["text"])
        self.assertEqual(result["layout_notes"], [])

    def test_preserves_block_order_and_flags_isolated_math_fragment(self):
        page = FakePage(
            [
                make_text_block(
                    [
                        [
                            make_span(
                                "Attention(Q, K, V ) = softmax(QK",
                                72,
                                100,
                                180,
                            ),
                            make_span("T", 252.5, 98.5, 5, size=7),
                        ]
                    ]
                ),
                make_text_block([[make_span("√d", 260, 100, 9, size=7)]]),
                make_text_block([[make_span(")V (1)", 276, 100, 27)]]),
                make_text_block(
                    [
                        [
                            make_span(
                                "A normal body sentence used as the page reference size.",
                                72,
                                200,
                                360,
                            )
                        ]
                    ]
                ),
            ]
        )

        result = pdf_service._extract_page(page)

        self.assertEqual(
            result["text"].splitlines(),
            [
                "Attention(Q, K, V ) = softmax(QK^{T}",
                "√d",
                ")V (1)",
                "A normal body sentence used as the page reference size.",
            ],
        )
        self.assertEqual(len(result["layout_notes"]), 1)
        self.assertIn("1 isolated math fragment", result["layout_notes"][0])
        self.assertIn("source block order", result["layout_notes"][0])

    def test_ordinary_prose_page_produces_no_layout_note(self):
        page = FakePage(
            [
                make_text_block(
                    [
                        [
                            make_span(
                                "Ordinary prose with punctuation and numbers 123.",
                                72,
                                100,
                                300,
                            )
                        ]
                    ]
                ),
                make_text_block(
                    [
                        [
                            make_span(
                                "A second paragraph continues the body text.",
                                72,
                                130,
                                280,
                            )
                        ]
                    ]
                ),
            ]
        )

        result = pdf_service._extract_page(page)

        self.assertEqual(result["layout_notes"], [])
        self.assertEqual(
            result["text"],
            "Ordinary prose with punctuation and numbers 123.\n"
            "A second paragraph continues the body text.",
        )

    def test_inline_stacked_fraction_keeps_denominator_text_plain(self):
        page = FakePage(
            [
                make_text_block(
                    [
                        [
                            make_span(
                                "except for the scaling factor of",
                                72,
                                100,
                                160,
                                size=10,
                            )
                        ],
                        [make_span("1", 236, 98.5, 4, size=7)],
                        [
                            make_span("√", 232, 99.5, 6, size=7),
                            make_span("d", 238, 104.5, 6, size=7),
                            make_span("k", 244, 105.5, 4, size=5),
                            make_span(" Additive attention computes more.", 248, 100, 200, size=10),
                        ],
                    ]
                )
            ]
        )

        result = pdf_service._extract_page(page)

        self.assertIn("scaling factor of 1 √d_{k}", result["text"])
        self.assertNotIn("√_{", result["text"])

    def test_rejoins_hyphenated_words_inside_a_block(self):
        page = FakePage(
            [
                make_text_block(
                    [
                        [make_span("the computa-", 72, 100, 80)],
                        [make_span("tion is fast.", 72, 112, 70)],
                    ]
                )
            ]
        )

        result = pdf_service._extract_page(page)

        self.assertEqual(result["text"], "the computation is fast.")


class TestExtractionNotesPropagation(unittest.TestCase):
    def test_chunks_carry_page_layout_notes(self):
        note = (
            "Possible stacked fraction or multi-block equation detected "
            "(1 isolated math fragment block(s))."
        )
        pages = [
            {"page": 4, "text": "Attention formula text.", "layout_notes": [note]},
            {"page": 6, "text": "Plain table page.", "layout_notes": []},
        ]

        chunks = chunk_service.split_text_into_chunks(
            pages,
            chunk_size=1000,
            chunk_overlap=200,
        )

        page_four = [chunk for chunk in chunks if chunk["page"] == 4]
        page_six = [chunk for chunk in chunks if chunk["page"] == 6]
        self.assertTrue(page_four)
        self.assertTrue(all(chunk["extraction_notes"] == [note] for chunk in page_four))
        self.assertTrue(all(chunk["extraction_notes"] == [] for chunk in page_six))

    def test_vector_metadata_stores_only_non_empty_notes(self):
        class FakeCollection:
            def __init__(self):
                self.add_calls = []

            def add(self, **kwargs):
                self.add_calls.append(kwargs)

        collection = FakeCollection()
        chunks = [
            {
                "text": "page four chunk",
                "page": 4,
                "chunk_index": 0,
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "extraction_notes": ["Note A", "Note B"],
            },
            {
                "text": "page six chunk",
                "page": 6,
                "chunk_index": 0,
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "extraction_notes": [],
            },
        ]

        with patch.object(vector_service, "collection", collection):
            result = vector_service.store_chunks(chunks, "paper.pdf")

        self.assertEqual(result["stored_chunks"], 2)
        metadata = collection.add_calls[0]["metadatas"]
        self.assertEqual(metadata[0]["extraction_notes"], "Note A | Note B")
        self.assertNotIn("extraction_notes", metadata[1])

    def test_grounded_context_exposes_notes_without_adding_them_to_prompt(self):
        class FakeCollection:
            def get(self, where, include):  # noqa: ARG002
                return {
                    "documents": ["Body text on page four."],
                    "metadatas": [
                        {
                            "document_id": DOCUMENT_ID,
                            "page": 4,
                            "chunk_index": 0,
                            "extraction_notes": "Note A | Note B",
                        }
                    ],
                }

        retrieved = [
            {"page": 4, "chunk_index": 0, "text": "Body text on page four."}
        ]
        context, pages = answer_context.build_grounded_context(
            DOCUMENT_ID,
            retrieved,
            collection=FakeCollection(),
        )

        self.assertEqual(context, "Page 4:\nBody text on page four.")
        self.assertEqual(pages[0]["extraction_notes"], ["Note A", "Note B"])
        self.assertNotIn("Note A", context)

    def test_retrieval_results_keep_extraction_notes(self):
        from services import retrieval_service
        from services.settings import Settings

        class FakeRetrievalCollection:
            def get(self, **kwargs):  # noqa: ARG002
                return {
                    "ids": ["chunk-0"],
                    "documents": ["Attention formula text."],
                    "metadatas": [
                        {
                            "document_id": DOCUMENT_ID,
                            "filename": "paper.pdf",
                            "page": 4,
                            "chunk_index": 0,
                            "chunk_size": 1000,
                            "chunk_overlap": 200,
                            "extraction_notes": "Note A | Note B",
                        }
                    ],
                }

            def query(self, **kwargs):  # noqa: ARG002
                return {"ids": [["chunk-0"]], "distances": [[0.1]]}

        class FakeBM25:
            def __init__(self, corpus):
                self.corpus = corpus

            def get_scores(self, _query_tokens):
                return [1.0 for _ in self.corpus]

        with (
            patch.object(retrieval_service, "collection", FakeRetrievalCollection()),
            patch.object(retrieval_service, "settings", Settings()),
            patch.object(retrieval_service, "BM25Okapi", FakeBM25),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            results = retrieval_service.search_documents(
                "attention formula",
                DOCUMENT_ID,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["extraction_notes"],
            "Note A | Note B",
        )

    def test_upload_response_reports_pages_with_layout_notes(self):
        from main import app

        note = "Possible stacked fraction detected (1 isolated math fragment block(s))."
        pages = [
            {"page": 1, "text": "Title page.", "layout_notes": []},
            {"page": 4, "text": "Formula page.", "layout_notes": [note]},
        ]
        chunks = [{"text": "Title page.", "page": 1}]

        with (
            patch("main.extract_text_from_pdf", return_value=pages),
            patch("main.split_text_into_chunks", return_value=chunks),
            patch(
                "main.store_chunks",
                return_value={"document_id": DOCUMENT_ID, "stored_chunks": 1},
            ),
        ):
            client = TestClient(app)
            response = client.post(
                "/upload-pdf",
                files={"file": ("paper.pdf", b"%PDF-1.4 fake", "application/pdf")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["extraction_notes"], {"4": [note]})


VALIDATION_CONTEXT = (
    "Page 4:\n"
    "Attention(Q, K, V ) = softmax(QK^{T}\n"
    "√d_{k}\n"
    ")V (1)\n"
    "The scaling factor prevents large dot products.\n\n"
    "Page 6:\n"
    "One is the total computational complexity per layer. "
    "Another is the amount of computation that can be parallelized, as "
    "measured by the minimum number of sequential operations required. "
    "The third is the path length between long-range dependencies in the network. "
    "Self-attention layers are faster than recurrent layers when n is smaller than d. "
    "Table: Self-Attention O(n^{2} · d), Recurrent O(n · d^{2})."
)


class TestMathAndCitationVerification(unittest.TestCase):
    def test_matching_latex_equation_has_no_math_warning(self):
        answer = (
            "The formula is "
            r"$$ \text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V $$"
            " (Page 4)."
        )
        result = answer_validation.validate_answer(answer, [4, 6], VALIDATION_CONTEXT)

        self.assertEqual(result["math_warnings"], [])
        self.assertFalse(result["has_warnings"])

    def test_flags_substituted_exponent_in_answer_equation(self):
        answer = (
            "The formula is "
            r"$$ \text{Attention}(Q,K,V) = \text{softmax}\left(\frac{Q^K}{\sqrt{d_k}}\right)V $$"
            " (Page 4)."
        )
        result = answer_validation.validate_answer(answer, [4, 6], VALIDATION_CONTEXT)

        self.assertTrue(result["math_warnings"])
        joined = " ".join(result["math_warnings"])
        self.assertIn("superscript", joined)
        self.assertTrue(result["has_warnings"])

    def test_flags_citation_that_matches_a_different_page(self):
        answer = (
            "The total computational complexity per layer is O(n^{2} · d) (Page 4)."
        )
        result = answer_validation.validate_answer(answer, [4, 6], VALIDATION_CONTEXT)

        self.assertTrue(result["citation_warnings"])
        self.assertIn("Page 6", result["citation_warnings"][0])
        self.assertTrue(result["has_warnings"])

    def test_flags_claim_with_no_lexical_support_on_cited_page(self):
        answer = "Bananas grow on Mars (Page 4)."
        result = answer_validation.validate_answer(answer, [4, 6], VALIDATION_CONTEXT)

        self.assertTrue(result["citation_warnings"])
        self.assertIn("no lexical or formula overlap", result["citation_warnings"][0])

    def test_supported_citations_have_no_support_warning(self):
        answer = (
            "Attention uses softmax (Page 4). "
            "The table lists O(n^{2} · d) for self-attention (Page 6)."
        )
        result = answer_validation.validate_answer(answer, [4, 6], VALIDATION_CONTEXT)

        self.assertEqual(result["citation_warnings"], [])

    def test_qualifier_missing_from_cited_page_is_flagged(self):
        answer = "Attention uses only softmax (Page 4)."
        result = answer_validation.validate_answer(answer, [4, 6], VALIDATION_CONTEXT)

        self.assertTrue(result["qualifier_warnings"])
        self.assertIn("only", result["qualifier_warnings"][0])

        supported_context = "Page 1:\nThis method only uses linear layers."
        supported = answer_validation.validate_answer(
            "This method only uses linear layers (Page 1).",
            [1],
            supported_context,
        )
        self.assertEqual(supported["qualifier_warnings"], [])

    def test_flags_reversed_comparison_direction(self):
        reversed_answer = (
            "Recurrent layers are faster than self-attention layers (Page 6)."
        )
        result = answer_validation.validate_answer(
            reversed_answer,
            [4, 6],
            VALIDATION_CONTEXT,
        )
        self.assertTrue(result["comparison_warnings"])

        correct_answer = (
            "Self-attention layers are faster than recurrent layers when n < d (Page 6)."
        )
        correct = answer_validation.validate_answer(
            correct_answer,
            [4, 6],
            VALIDATION_CONTEXT,
        )
        self.assertEqual(correct["comparison_warnings"], [])

    def test_flags_reversed_symbolic_inequality(self):
        answer = (
            "Self-attention layers are faster than recurrent layers when n > d (Page 6)."
        )
        result = answer_validation.validate_answer(answer, [4, 6], VALIDATION_CONTEXT)

        self.assertTrue(result["comparison_warnings"])
        self.assertTrue(any("n > d" in warning for warning in result["comparison_warnings"]))


FLATTENED_ATTENTION_CONTEXT = (
    "Page 4:\n"
    "We call our particular attention \"Scaled Dot-Product Attention\". "
    "We compute the dot products of the query with all keys, divide each by "
    "\u221adk, and apply a softmax function to obtain the weights on the values. "
    "We compute the matrix of outputs as: "
    "Attention(Q, K, V ) = softmax(QKT )V (1) \u221adk "
    "The two most commonly used attention functions are additive attention."
)


class TestFlattenedFormulaVerification(unittest.TestCase):
    def test_keeps_radical_after_equation_number_in_flattened_source(self):
        equations = answer_validation.extract_equations(
            FLATTENED_ATTENTION_CONTEXT
        )
        self.assertIn("attention(q,k,v)", equations)
        self.assertIn("\u221adk", equations["attention(q,k,v)"])

    def test_valid_formula_with_radical_matches_flattened_source(self):
        answer = (
            "The formula is "
            r"$$ \text{Attention}(Q,K,V) = "
            r"\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V $$"
            " (Page 4)."
        )
        result = answer_validation.validate_answer(
            answer, [4], FLATTENED_ATTENTION_CONTEXT
        )

        self.assertEqual(result["math_warnings"], [])
        self.assertFalse(result["has_warnings"])

    def test_flags_missing_scaling_denominator_in_historical_q4_formula(self):
        answer = (
            "The output is computed as "
            r"$ \text{Attention}(Q, K, V) = \text{softmax}(Q^K T) V $"
            " (Page 4)."
        )
        result = answer_validation.validate_answer(
            answer, [4], FLATTENED_ATTENTION_CONTEXT
        )

        joined = " ".join(result["math_warnings"])
        self.assertIn("\u221adk", joined)
        self.assertIn("does not divide by the radical", joined)
        self.assertTrue(result["has_warnings"])

    def test_flags_transposed_symbol_order_in_historical_q5_formula(self):
        answer = (
            "The output is computed as "
            r"$$ \text{Attention}(Q, K, V) = \text{softmax}(Q^T K) V $$"
            " (Page 4)."
        )
        result = answer_validation.validate_answer(
            answer, [4], FLATTENED_ATTENTION_CONTEXT
        )

        joined = " ".join(result["math_warnings"])
        self.assertIn("symbol order", joined)
        self.assertIn("\u221adk", joined)
        self.assertTrue(result["has_warnings"])


class TestComparisonCitationAndQualifierRegressions(unittest.TestCase):
    COMPARISON_CONTEXT = (
        "Page 7:\n"
        "Convolutional layers are generally more expensive than recurrent "
        "layers, by a factor of k. Self-attention layers are faster than "
        "recurrent layers when n is smaller than d."
    )

    def test_gradable_more_expensive_comparison_is_supported(self):
        answer = (
            "Convolutional layers are generally more expensive than "
            "recurrent layers (Page 7)."
        )
        result = answer_validation.validate_answer(
            answer, [7], self.COMPARISON_CONTEXT
        )

        self.assertEqual(result["comparison_warnings"], [])
        self.assertFalse(result["has_warnings"])

    def test_reversed_more_expensive_comparison_is_flagged(self):
        answer = (
            "Convolutional layers are generally less expensive than "
            "recurrent layers (Page 7)."
        )
        result = answer_validation.validate_answer(
            answer, [7], self.COMPARISON_CONTEXT
        )

        joined = " ".join(result["comparison_warnings"])
        self.assertIn("conflict", joined)
        self.assertTrue(result["has_warnings"])

    def test_unstated_comparison_against_source_is_flagged(self):
        answer = (
            "Self-attention layers are more complex than recurrent layers "
            "(Page 7)."
        )
        result = answer_validation.validate_answer(
            answer, [7], self.COMPARISON_CONTEXT
        )

        joined = " ".join(result["comparison_warnings"])
        self.assertIn("could not be matched", joined)
        self.assertTrue(result["has_warnings"])

    def test_flags_fabricated_uncited_extra_claim(self):
        context = (
            "Page 15:\n"
            "The Law will never be perfect, but its application should be just. "
            "Figure 5: attention heads exhibit behaviour related to sentence "
            "structure."
        )
        answer = (
            "The excerpt states that the Law will never be perfect (Page 15). "
            "Additionally, the author suggests that artificial intelligence "
            "should be designed around ethical considerations."
        )
        result = answer_validation.validate_answer(
            answer, [15], context
        )

        self.assertTrue(result["uncited_claim_warnings"])
        self.assertIn(
            "Uncited factual claim",
            result["uncited_claim_warnings"][0],
        )
        self.assertTrue(result["has_warnings"])

    def test_flagged_weak_citation_overlap_for_long_unsupported_claim(self):
        context = (
            "Page 4:\nAttention uses softmax.\n\n"
            "Page 6:\nComplexity O(n2 \u00b7 d)."
        )
        answer = (
            "Attention mechanisms can solve unrelated agricultural problems "
            "across every modern farming region (Page 4)."
        )
        result = answer_validation.validate_answer(
            answer, [4, 6], context
        )

        joined = " ".join(result["citation_warnings"])
        self.assertIn("weak lexical overlap", joined)
        self.assertTrue(result["has_warnings"])


class TestRequestedEnumerationVerification(unittest.TestCase):
    def test_requested_item_count_parsing(self):
        self.assertEqual(
            answer_validation.extract_requested_item_count(
                "What are the three advantages of self-attention?"
            ),
            3,
        )
        self.assertEqual(
            answer_validation.extract_requested_item_count(
                "List two types of attention mechanisms."
            ),
            2,
        )
        self.assertEqual(
            answer_validation.extract_requested_item_count(
                "What are the 3 steps of the method?"
            ),
            3,
        )
        self.assertIsNone(
            answer_validation.extract_requested_item_count(
                "Explain scaled dot-product attention."
            )
        )
        self.assertIsNone(
            answer_validation.extract_requested_item_count(
                "What is the total computational complexity?"
            )
        )

    def test_exact_source_grounded_enumeration_is_warning_free(self):
        answer = (
            "1. Total computational complexity per layer (Page 6).\n"
            "2. Amount of computation that can be parallelized (Page 6).\n"
            "3. Path length between long-range dependencies (Page 6)."
        )
        result = answer_validation.validate_answer(
            answer,
            [4, 6],
            VALIDATION_CONTEXT,
            question="What are the three advantages of self-attention?",
        )

        self.assertEqual(result["requested_item_count"], 3)
        self.assertEqual(result["answer_item_count"], 3)
        self.assertEqual(result["enumeration_warnings"], [])
        self.assertFalse(result["has_warnings"])

    def test_flags_missing_requested_items(self):
        answer = (
            "1. Total computational complexity per layer (Page 6).\n"
            "2. Amount of computation that can be parallelized (Page 6)."
        )
        result = answer_validation.validate_answer(
            answer,
            [4, 6],
            VALIDATION_CONTEXT,
            question="What are the three advantages of self-attention?",
        )

        self.assertEqual(result["requested_item_count"], 3)
        self.assertEqual(result["answer_item_count"], 2)
        joined = " ".join(result["enumeration_warnings"])
        self.assertIn("Question requests 3 item(s), but only 2 were listed.", joined)
        self.assertIn("Source item 3", joined)
        self.assertTrue(result["has_warnings"])

    def test_flags_split_or_substituted_items(self):
        answer = (
            "1. Shorter path lengths via sequential operations (Page 6).\n"
            "2. Better parallelism of computations (Page 6).\n"
            "3. Improved learning of long-range dependencies (Page 6)."
        )
        result = answer_validation.validate_answer(
            answer,
            [4, 6],
            VALIDATION_CONTEXT,
            question="What are the three advantages of self-attention?",
        )

        self.assertTrue(result["enumeration_warnings"])
        joined = " ".join(result["enumeration_warnings"])
        self.assertIn("Source item 1", joined)
        self.assertIn("split idea", joined)

    def test_flags_unsupported_item(self):
        answer = (
            "1. Total computational complexity per layer (Page 6).\n"
            "2. Amount of computation that can be parallelized (Page 6).\n"
            "3. Quantum memory advantage of attention (Page 6)."
        )
        result = answer_validation.validate_answer(
            answer,
            [4, 6],
            VALIDATION_CONTEXT,
            question="What are the three advantages of self-attention?",
        )

        joined = " ".join(result["enumeration_warnings"])
        self.assertIn("little or no lexical support", joined)
        self.assertIn("Source item 3", joined)

    def test_no_enumeration_warning_when_question_does_not_request_items(self):
        answer = (
            "1. Attention uses softmax (Page 4).\n"
            "2. The scaling factor prevents large dot products (Page 4)."
        )
        result = answer_validation.validate_answer(
            answer,
            [4, 6],
            VALIDATION_CONTEXT,
            question="Explain scaled dot-product attention.",
        )

        self.assertIsNone(result["requested_item_count"])
        self.assertEqual(result["answer_item_count"], 2)
        self.assertEqual(result["enumeration_warnings"], [])


class TestPromptBuildingAndProfile(unittest.TestCase):
    def test_shared_instruction_keeps_required_guidance(self):
        self.assertEqual(
            ollama_service.SYSTEM_INSTRUCTION,
            SHARED_SYSTEM_INSTRUCTION,
        )
        self.assertIn("verbatim", SHARED_SYSTEM_INSTRUCTION)
        self.assertIn("insufficient", SHARED_SYSTEM_INSTRUCTION)
        self.assertIn(
            "keep the denominator attached to the expression",
            SHARED_SYSTEM_INSTRUCTION,
        )
        self.assertIn(
            "comparison table or enumerated criteria",
            SHARED_SYSTEM_INSTRUCTION,
        )
        self.assertIn(
            "match every value to its row or column label",
            SHARED_SYSTEM_INSTRUCTION,
        )
        self.assertIn("author names, affiliations", SHARED_SYSTEM_INSTRUCTION)
        self.assertIn("legal or permission notices", SHARED_SYSTEM_INSTRUCTION)
        self.assertIn("acknowledgements", SHARED_SYSTEM_INSTRUCTION)
        self.assertIn(
            "Distinguish facts explicitly stated in the excerpts from "
            "background knowledge",
            SHARED_SYSTEM_INSTRUCTION,
        )
        self.assertIn(
            "Do not attribute any invention, discovery, authorship",
            SHARED_SYSTEM_INSTRUCTION,
        )
        self.assertIn(
            "reference list, bibliography",
            SHARED_SYSTEM_INSTRUCTION,
        )
        self.assertIn(
            "document does not specify this instead of guessing",
            SHARED_SYSTEM_INSTRUCTION,
        )
        self.assertIn(
            "document does not specify the answer",
            SHARED_SYSTEM_INSTRUCTION,
        )

    def test_answer_prompt_includes_evidence_and_avoids_duplicate_rule_block(self):
        prompt = ollama_service.build_answer_prompt(
            "What is the complexity?",
            "Page 6:\nComplexity O(n2 · d).",
        )

        self.assertIn("Page 6:\nComplexity O(n2 · d).", prompt)
        self.assertIn("What is the complexity?", prompt)
        self.assertIn(
            "never fill gaps with outside knowledge",
            ollama_service.ANSWER_INSTRUCTIONS,
        )
        self.assertIn(
            "guess who introduced, invented, proposed, or wrote",
            ollama_service.ANSWER_INSTRUCTIONS,
        )
        self.assertTrue(prompt.endswith(ollama_service.ANSWER_INSTRUCTIONS))
        self.assertNotIn("Rules:\n", prompt)
        self.assertNotIn("Do not state bounds", prompt)
        self.assertLess(len(ollama_service.ANSWER_INSTRUCTIONS), 500)

    def test_profile_answer_prompt_reports_sizes(self):
        question = "Question?"
        context = "Page 1:\nEvidence text."
        profile = ollama_service.profile_answer_prompt(question, context)
        prompt = ollama_service.build_answer_prompt(question, context)

        self.assertEqual(profile["context_chars"], len(context))
        self.assertEqual(profile["question_chars"], len(question))
        self.assertEqual(
            profile["system_chars"],
            len(ollama_service.SYSTEM_INSTRUCTION),
        )
        self.assertEqual(profile["prompt_chars"], len(prompt))
        self.assertEqual(
            profile["total_prompt_chars"],
            len(ollama_service.SYSTEM_INSTRUCTION) + len(prompt),
        )
        self.assertGreater(profile["estimated_prompt_tokens"], 0)


class TestAskExposesExtractionNotes(unittest.TestCase):
    def test_ask_sources_include_page_extraction_notes(self):
        from main import app

        retrieved = [
            {"page": 4, "chunk_index": 0, "text": "Formula page text."},
        ]
        context = "Page 4:\nFormula page text."
        pages = [
            {
                "page": 4,
                "text": "Formula page text.",
                "extraction_notes": ["Possible stacked fraction detected."],
            }
        ]

        with (
            patch("main.search_documents", return_value=retrieved),
            patch("main.build_grounded_context", return_value=(context, pages)),
            patch(
                "main.generate_answer",
                return_value="Formula page text (Page 4).",
            ),
        ):
            client = TestClient(app)
            response = client.get(
                "/ask",
                params={"question": "What is on the page?", "document_id": DOCUMENT_ID},
            )

        self.assertEqual(response.status_code, 200)
        sources = response.json()["sources"]
        self.assertEqual(
            sources[0]["extraction_notes"],
            ["Possible stacked fraction detected."],
        )


if __name__ == "__main__":
    unittest.main()
