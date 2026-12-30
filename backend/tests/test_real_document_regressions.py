"""Offline structural regressions against the indexed Transformer paper.

These tests verify what retrieval and context construction put in front of the
LLM for Q1-Q6. They do not call an LLM and do not assert generated wording;
they guard the evidence layer (formula presence, comparison table and
desiderata, broad-summary coverage and noise removal, attention bullets, and
scaling rationale). If the indexed Transformer PDF is not present in Chroma,
the module skips instead of failing in a fresh environment.
"""

import contextlib
import io
import os
import sys
import unittest
from pathlib import Path


os.environ.setdefault("HF_HUB_OFFLINE", "1")

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services import (  # noqa: E402
    answer_context,
    answer_validation,
    retrieval_service,
    vector_service,
)


REQUIRED_PAGES = {1, 2, 4, 5, 6, 7, 8, 10}
REQUIRED_MARKERS = (
    "Attention Is All You Need",
    "Scaled Dot-Product Attention",
    "softmax(QKT",
    "Why Self-Attention",
    "three desiderata",
    "encoder-decoder attention",
)
QUESTIONS = {
    "q1": "What is scaled dot-product attention? Explain with its formula.",
    "q2": (
        "What are the three advantages of self-attention compared with "
        "recurrent layers?"
    ),
    "q3": (
        "Why does self-attention have a shorter path length between distant "
        "positions than recurrent layers?"
    ),
    "q4": "What does this PDF say? Summarize its main contributions.",
    "q5": (
        "What is the difference between self-attention and encoder-decoder "
        "attention?"
    ),
    "q6": (
        "Why is the dot product scaled by the square root of the key "
        "dimension?"
    ),
}


def _find_transformer_document(collection=None):
    collection = collection or vector_service.collection
    stored = collection.get(include=["metadatas"])
    metadatas = stored.get("metadatas") or []
    candidates = set()
    for metadata in metadatas:
        if not isinstance(metadata, dict):
            continue
        filename = str(metadata.get("filename") or "")
        document_id = metadata.get("document_id")
        if document_id and "1706.03762" in filename:
            candidates.add(str(document_id))

    for document_id in sorted(candidates):
        chunks = collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        documents = chunks.get("documents") or []
        chunk_metadatas = chunks.get("metadatas") or []
        pages = {
            metadata.get("page")
            for metadata in chunk_metadatas
            if isinstance(metadata, dict)
        }
        combined = "\n".join(
            document for document in documents if isinstance(document, str)
        )
        if REQUIRED_PAGES.issubset(pages) and all(
            marker in combined for marker in REQUIRED_MARKERS
        ):
            return document_id
    return None


class TestTransformerRealDocumentContexts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        document_id = _find_transformer_document()
        if document_id is None:
            raise unittest.SkipTest(
                "Indexed Transformer PDF with required sections is unavailable"
            )
        cls.document_id = document_id
        cls.contexts = {}
        cls.retrieved = {}
        for key, question in QUESTIONS.items():
            with contextlib.redirect_stdout(io.StringIO()):
                results = retrieval_service.search_documents(
                    question,
                    document_id,
                    top_k=5,
                )
                context, pages = answer_context.build_grounded_context(
                    document_id,
                    results,
                )
            cls.retrieved[key] = results
            cls.contexts[key] = (context, pages)

    def page_numbers(self, key):
        _context, pages = self.contexts[key]
        return [page["page"] for page in pages]

    def test_q1_scaled_dot_product_attention_context_has_formula_only(self):
        context, _pages = self.contexts["q1"]
        self.assertEqual(self.page_numbers("q1"), [4])
        self.assertLessEqual(len(context), answer_context.MAX_CONTEXT_CHARS)
        self.assertIn("Scaled Dot-Product Attention", context)
        self.assertIn("We compute the matrix of outputs as:", context)
        self.assertIn("divide each by", context)
        self.assertIn("\u221a", context)
        equations = answer_validation.extract_equations(context)
        attention_equations = {
            lhs: rhs for lhs, rhs in equations.items() if "attention" in lhs
        }
        self.assertTrue(
            attention_equations,
            f"attention formula missing from equations: {equations}",
        )
        self.assertIn("softmax", next(iter(attention_equations.values())))
        for distractor in (
            "We propose a new simple network",
            "encoder-decoder attention",
        ):
            self.assertNotIn(distractor, context)

    def test_q2_three_advantages_context_has_table_and_desiderata(self):
        context, _pages = self.contexts["q2"]
        self.assertEqual(self.page_numbers("q2"), [6, 7])
        self.assertLessEqual(len(context), answer_context.MAX_CONTEXT_CHARS)
        for snippet in (
            "Table 1: Maximum path lengths, per-layer complexity and minimum "
            "number of sequential operations",
            "Self-Attention",
            "Recurrent",
            "three desiderata",
            "One is the total computational complexity per layer.",
            "Another is the amount of computation that can be parallelized",
            "The third is the path length between long-range dependencies",
            "constant number of sequentially executed operations",
            "requires O(n) sequential operations",
        ):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, context)
        self.assertNotIn("leftward information flow", context)

    def test_q3_shorter_path_length_context_has_path_explanation(self):
        context, _pages = self.contexts["q3"]
        self.assertEqual(self.page_numbers("q3"), [6, 7])
        for snippet in (
            "Table 1:",
            "The shorter these paths between any combination of positions",
            "the easier it is to learn long-range dependencies",
            "constant number of sequentially executed operations",
            "requires O(n) sequential operations",
            "maximum path length",
        ):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, context)

    def test_q4_broad_summary_context_is_representative_and_clean(self):
        context, _pages = self.contexts["q4"]
        page_numbers = self.page_numbers("q4")
        self.assertEqual(page_numbers, sorted(page_numbers))
        self.assertTrue(
            {1, 2, 6, 8, 10}.issubset(set(page_numbers)),
            f"missing representative sections: {page_numbers}",
        )
        for reference_page in (11, 12, 13, 14, 15):
            self.assertNotIn(reference_page, page_numbers)
        self.assertLessEqual(len(context), answer_context.MAX_CONTEXT_CHARS)
        for snippet in (
            "Attention Is All You Need",
            "Abstract",
            "We propose a new simple network architecture, the Transformer",
            "28.4 BLEU",
            "3 Model Architecture",
            "4 Why Self-Attention",
            "three desiderata",
            "6 Results",
            "7 Conclusion",
            "We are excited about the future of attention-based models",
            "extend the Transformer to problems involving input and output "
            "modalities",
        ):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, context)
        for noise in (
            "grants permission",
            "alice@example.org",
            "@google.com",
            "Equal contribution",
            "Listing order is random",
            "Noam proposed scaled dot-product attention",
            "31st Conference on Neural Information Processing Systems",
            "Acknowledgements",
            "We are grateful to Nal Kalchbrenner",
            "References",
            "[1] Jimmy Lei Ba",
        ):
            with self.subTest(noise=noise):
                self.assertNotIn(noise, context)

    def test_q5_self_attention_vs_encoder_decoder_attention_bullets(self):
        context, _pages = self.contexts["q5"]
        self.assertEqual(self.page_numbers("q5"), [5])
        self.assertLessEqual(len(context), answer_context.MAX_CONTEXT_CHARS)
        for snippet in (
            'In "encoder-decoder attention" layers',
            "queries come from the previous decoder layer",
            "memory keys and values come from the output of the encoder",
            "The encoder contains self-attention layers.",
            "all of the keys, values and queries come from the same place",
            "self-attention layers in the decoder allow each position in the "
            "decoder to attend to all positions in the decoder up to and "
            "including that position",
            "prevent leftward information flow",
            "masking out",
        ):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, context)

    def test_q6_scaling_rationale_context_has_variance_argument(self):
        context, _pages = self.contexts["q6"]
        self.assertEqual(self.page_numbers("q6"), [4])
        self.assertLessEqual(len(context), answer_context.MAX_CONTEXT_CHARS)
        for snippet in (
            "We suspect that for large values of dk",
            "the dot products grow large in magnitude",
            "extremely small gradients",
            "To counteract this effect, we scale the dot products by",
            "has mean 0 and variance dk",
        ):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, context)


if __name__ == "__main__":
    unittest.main()
