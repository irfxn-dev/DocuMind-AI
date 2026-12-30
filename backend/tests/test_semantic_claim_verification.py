"""Semantic claim verification regression tests.

These tests exercise claim extraction, document-scoped evidence selection,
deterministic claim checks, validated judge fallback, and the /ask integration.
No live LLM provider or embedding model is called: provider calls and default
embeddings are always mocked or replaced with explicit fakes.
"""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from services import answer_validation as av  # noqa: E402
from services import claim_verification as cv  # noqa: E402
from services.answer_context import load_document_pages  # noqa: E402
from services.settings import INSUFFICIENT_EVIDENCE_MESSAGE  # noqa: E402

EXACT_ABSTENTION = "The provided context is insufficient to answer this."
PARAPHRASE_ANSWER = "Training requires labeled data (Page 1)."
PARAPHRASE_EVIDENCE = "Supervised learning depends on annotated examples."


def make_pages(*entries):
    return [{"page": page, "text": text} for page, text in entries]


def judge_json(*results):
    return json.dumps({"results": list(results)})


def judge_result(
    claim_id=1,
    status="SUPPORTED",
    *,
    page=1,
    quote="",
    reason="Verified against evidence.",
):
    return {
        "id": claim_id,
        "status": status,
        "evidence_page": page,
        "evidence_quote": quote,
        "reason": reason,
    }


def uniform_embed(texts):
    """Deterministic fake embedding with cosine similarity 1.0 for all texts."""
    return [[1.0, 0.0] for _ in texts]


def verify(answer, pages, **kwargs):
    kwargs.setdefault("allow_llm", False)
    kwargs.setdefault("embed_fn", False)
    return cv.verify_answer_claims(answer=answer, pages=pages, **kwargs)


class TestSemanticClaimVerificationCore(unittest.TestCase):
    def test_supported_direct_claim_and_synonym_paraphrase_resolve_locally(
        self,
    ) -> None:
        cases = [
            (
                "Supported direct claim",
                "Scaled dot-product attention uses softmax (Page 4).",
                make_pages(
                    (4, "Scaled dot-product attention uses softmax."),
                ),
            ),
            (
                "Supported local synonym paraphrase",
                "The proposed method is rapid (Page 1).",
                make_pages((1, "The introduced approach is fast.")),
            ),
        ]
        for label, answer, pages in cases:
            with self.subTest(label=label):
                with patch(
                    "services.claim_verification.generate_judge_response",
                    side_effect=AssertionError("judge must not be called"),
                ):
                    result = verify(answer, pages, allow_llm=False)
                self.assertTrue(result["all_claims_supported"])
                self.assertEqual(result["llm_calls"], 0)
                self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)
                self.assertEqual(result["claims"][0]["method"], "local")

    def test_unsupported_paraphrase_is_rejected_locally_without_llm(self) -> None:
        with (
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=AssertionError("judge must not be called"),
            ),
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("embeddings must not be called"),
            ),
        ):
            result = verify(
                "The proposed method is rapid (Page 1).",
                make_pages((1, "The training procedure uses labeled data.")),
                allow_llm=False,
            )
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.UNSUPPORTED)
        self.assertEqual(result["llm_calls"], 0)

    def test_contradictions_are_detected_deterministically(self) -> None:
        cases = [
            (
                "negation conflict",
                "The model does not use attention (Page 1).",
                "The model uses attention.",
            ),
            (
                "antonym conflict",
                "The approach is quick (Page 1).",
                "The method is slow.",
            ),
            (
                "verb substitution improves/reduces",
                "The method improves accuracy (Page 1).",
                "The method reduces accuracy.",
            ),
            (
                "comparison direction conflict",
                "Model A is faster than Model B (Page 1).",
                "Model A is slower than Model B.",
            ),
            (
                "symbolic inequality conflict",
                "The condition is n > d (Page 1).",
                "The condition is n < d.",
            ),
        ]
        for label, answer, evidence in cases:
            with self.subTest(label=label):
                with patch(
                    "services.claim_verification.generate_judge_response",
                    side_effect=AssertionError("judge must not be called"),
                ):
                    result = verify(
                        answer,
                        make_pages((1, evidence)),
                        allow_llm=True,
                        embed_fn=False,
                    )
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.CONTRADICTED
                )
                self.assertEqual(result["claims"][0]["method"], "deterministic")
                self.assertEqual(result["llm_calls"], 0)

    def test_adversarial_high_overlap_verb_substitutions_are_contradicted(
        self,
    ) -> None:
        pairs = [
            ("uses", "excludes"),
            ("uses", "avoids"),
            ("uses", "prevents"),
            ("uses", "removes"),
            ("uses", "rejects"),
        ]
        for claim_verb, evidence_verb in pairs:
            with self.subTest(evidence_verb=evidence_verb):
                answer = f"The model {claim_verb} regularization (Page 1)."
                evidence = f"The model {evidence_verb} regularization."
                with patch(
                    "services.claim_verification._default_embed",
                    side_effect=AssertionError("embeddings must not be called"),
                ):
                    result = verify(
                        answer,
                        make_pages((1, evidence)),
                        allow_llm=True,
                        embed_fn=uniform_embed,
                    )
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.CONTRADICTED
                )
                self.assertEqual(result["claims"][0]["method"], "deterministic")
                self.assertEqual(result["llm_calls"], 0)

    def test_qualitative_claims_require_evidence_support(self) -> None:
        unsupported = [
            (
                "best",
                "The model is the best available (Page 1).",
                "The model uses simple rules.",
            ),
            (
                "very",
                "The model is very efficient (Page 1).",
                "The model is efficient.",
            ),
            (
                "only",
                "The model uses only dropout (Page 1).",
                "The model uses dropout.",
            ),
            (
                "all",
                "All models use dropout (Page 1).",
                "Models use dropout.",
            ),
            (
                "state-of-the-art",
                "The method is state-of-the-art (Page 1).",
                "The method uses calibration.",
            ),
        ]
        for label, answer, evidence in unsupported:
            with self.subTest(label=label, mode="unsupported"):
                with patch(
                    "services.claim_verification.generate_judge_response",
                    side_effect=AssertionError("judge must not be called"),
                ):
                    result = verify(answer, make_pages((1, evidence)))
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(result["claims"][0]["status"], cv.UNSUPPORTED)
                self.assertEqual(result["claims"][0]["method"], "deterministic")
                self.assertEqual(result["llm_calls"], 0)

        supported = [
            (
                "very",
                "The model is very efficient (Page 1).",
                "The model is very efficient.",
            ),
            (
                "best",
                "The model is the best available (Page 1).",
                "The model is the best available.",
            ),
            (
                "state-of-the-art",
                "The method is state-of-the-art (Page 1).",
                "The method is state-of-the-art.",
            ),
        ]
        for label, answer, evidence in supported:
            with self.subTest(label=label, mode="supported"):
                result = verify(answer, make_pages((1, evidence)))
                self.assertTrue(result["all_claims_supported"])
                self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)

    def test_additive_not_only_construction_is_not_a_restrictive_qualifier(
        self,
    ) -> None:
        answer = "The model is not only fast but also accurate (Page 1)."
        evidence = "The model is fast and accurate."
        result = verify(answer, make_pages((1, evidence)))
        self.assertEqual(result["claim_count"], 2)
        self.assertTrue(result["all_claims_supported"])
        self.assertTrue(
            all(claim["status"] == cv.SUPPORTED for claim in result["claims"])
        )

    def test_multi_claim_sentences_are_verified_individually(self) -> None:
        context_entries = (
            "The model uses dropout. The model achieves 90% accuracy.",
        )
        supported = verify(
            "The model uses dropout (Page 1) and achieves 90% accuracy (Page 1).",
            make_pages((1, context_entries[0])),
        )
        self.assertEqual(supported["claim_count"], 2)
        self.assertEqual(
            [claim["status"] for claim in supported["claims"]],
            [cv.SUPPORTED, cv.SUPPORTED],
        )
        self.assertTrue(supported["all_claims_supported"])
        self.assertEqual(supported["llm_calls"], 0)

        mixed = verify(
            "The model uses dropout (Page 1) and achieves 95% accuracy (Page 1).",
            make_pages((1, context_entries[0])),
        )
        self.assertEqual(mixed["claim_count"], 2)
        self.assertEqual(
            [claim["status"] for claim in mixed["claims"]],
            [cv.SUPPORTED, cv.CONTRADICTED],
        )
        self.assertFalse(mixed["all_claims_supported"])
        self.assertEqual(mixed["llm_calls"], 0)

    def test_ambiguous_claim_skips_judge_when_another_claim_is_rejected(
        self,
    ) -> None:
        answer = (
            "The model uses dropout (Page 1) and achieves 95% accuracy (Page 1). "
            "The model processes images (Page 1)."
        )
        evidence = (
            "The model uses dropout. The model achieves 90% accuracy. "
            "The model processes audio and video."
        )
        with (
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=AssertionError("judge must not be called"),
            ),
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("embeddings must not be called"),
            ),
        ):
            result = verify(
                answer,
                make_pages((1, evidence)),
                allow_llm=True,
                embed_fn=uniform_embed,
            )
        statuses = [claim["status"] for claim in result["claims"]]
        self.assertEqual(
            statuses,
            [cv.SUPPORTED, cv.CONTRADICTED, cv.INSUFFICIENT_EVIDENCE],
        )
        self.assertIn(
            "another claim was already rejected deterministically",
            result["claims"][2]["reason"],
        )
        self.assertEqual(result["llm_calls"], 0)
        self.assertFalse(result["all_claims_supported"])

    def test_cited_and_uncited_numeric_claims(self) -> None:
        cases = [
            (
                "cited supported",
                "The encoder has 8 layers (Page 4).",
                make_pages((4, "The encoder has 8 layers.")),
                True,
                cv.SUPPORTED,
            ),
            (
                "cited contradicted",
                "The encoder has 12 layers (Page 4).",
                make_pages((4, "The encoder has 8 layers.")),
                False,
                cv.CONTRADICTED,
            ),
            (
                "cited wrong page",
                "Accuracy is 90% (Page 1).",
                make_pages((1, "Introduction."), (2, "Accuracy is 90%.")),
                False,
                cv.UNSUPPORTED,
            ),
            (
                "uncited supported",
                "Accuracy is 90%.",
                make_pages((1, "Introduction."), (2, "Accuracy is 90%.")),
                True,
                cv.SUPPORTED,
            ),
            (
                "uncited contradicted",
                "Accuracy is 95%.",
                make_pages((1, "Introduction."), (2, "Accuracy is 90%.")),
                False,
                cv.CONTRADICTED,
            ),
            (
                "uncited no relevant page",
                "Accuracy is 95%.",
                make_pages((1, "Widgets are fun.")),
                False,
                cv.UNSUPPORTED,
            ),
        ]
        for label, answer, pages, accepted, expected_status in cases:
            with self.subTest(label=label):
                with (
                    patch(
                        "services.claim_verification.generate_judge_response",
                        side_effect=AssertionError("judge must not be called"),
                    ),
                    patch(
                        "services.claim_verification._default_embed",
                        side_effect=AssertionError(
                            "embeddings must not be called"
                        ),
                    ),
                ):
                    result = verify(answer, pages)
                self.assertEqual(result["all_claims_supported"], accepted)
                self.assertEqual(
                    result["claims"][0]["status"], expected_status
                )
                self.assertEqual(result["llm_calls"], 0)

    def test_citation_failures_are_rejected_without_llm(self) -> None:
        cases = [
            (
                "cited page absent",
                "Widgets use calibration (Page 9).",
                make_pages((1, "Widgets use calibration.")),
                "absent from the supplied evidence",
            ),
            (
                "cited page lacks the claim",
                "Widgets use calibration (Page 1).",
                make_pages(
                    (1, "Introduction and background."),
                    (2, "Widgets use calibration."),
                ),
                "insufficient semantic or lexical support",
            ),
        ]
        for label, answer, pages, reason_fragment in cases:
            with self.subTest(label=label):
                with patch(
                    "services.claim_verification.generate_judge_response",
                    side_effect=AssertionError("judge must not be called"),
                ):
                    result = verify(answer, pages)
                self.assertFalse(result["all_claims_supported"])
                self.assertNotEqual(result["claims"][0]["status"], cv.SUPPORTED)
                self.assertIn(
                    reason_fragment, result["claims"][0]["reason"].lower()
                )
                self.assertEqual(result["llm_calls"], 0)

        # An uncited claim may use matching evidence elsewhere in the same
        # document scope, while a cited claim remains page-scoped.
        uncited = verify(
            "Widgets use calibration.",
            make_pages(
                (1, "Introduction and background."),
                (2, "Widgets use calibration."),
            ),
        )
        self.assertTrue(uncited["all_claims_supported"])

    def test_empty_pages_and_insufficient_evidence_fail_closed(self) -> None:
        empty = verify("The model uses dropout.", [])
        self.assertFalse(empty["all_claims_supported"])
        self.assertEqual(
            empty["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
        )
        self.assertIn("No same-document evidence pages", empty["claims"][0]["reason"])
        self.assertEqual(empty["llm_calls"], 0)

        blank = verify("", [])
        self.assertEqual(blank["claims"], [])
        self.assertFalse(blank["all_claims_supported"])
        self.assertEqual(blank["llm_calls"], 0)

        with (
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=AssertionError("judge must not be called"),
            ),
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("embeddings must not be called"),
            ),
        ):
            disabled = verify(
                "The model processes images (Page 1).",
                make_pages((1, "The model processes audio and video.")),
                allow_llm=False,
                embed_fn=uniform_embed,
            )
        self.assertFalse(disabled["all_claims_supported"])
        self.assertEqual(
            disabled["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
        )
        self.assertIn("disabled", disabled["claims"][0]["reason"])
        self.assertEqual(disabled["llm_calls"], 0)


class TestSemanticMathNotation(unittest.TestCase):
    def test_equivalent_math_notations_are_supported(self) -> None:
        cases = [
            (
                "unicode big-O vs LaTeX big-O",
                "Self-attention costs O(n² · d) (Page 1).",
                "Attention has complexity O(n^2 \\cdot d).",
            ),
            (
                "LaTeX big-O vs unicode big-O",
                "Self-attention costs $O(n^2 \\cdot d)$ (Page 1).",
                "Self-attention costs O(n² · d).",
            ),
            (
                "braced exponent",
                "The hidden size is 2^{10} (Page 1).",
                "The hidden size is 2^10.",
            ),
            (
                "plain exponent vs braced",
                "The hidden size is 2^10 (Page 1).",
                "The hidden size is 2^{10}.",
            ),
            (
                "LaTeX subscript vs unicode subscript",
                "The variable $x_2$ is used (Page 1).",
                "The variable x₂ appears.",
            ),
            (
                "unicode subscript vs LaTeX subscript",
                "The variable x₂ is used (Page 1).",
                "The variable $x_2$ appears.",
            ),
            (
                "negative exponent",
                "The step size is $10^{-3}$ (Page 1).",
                "The step size is $10^{-3}$.",
            ),
            (
                "negative exponent unicode",
                "The step size is $10^{-3}$ (Page 1).",
                "The step size is 10⁻³.",
            ),
            (
                "LaTeX fraction vs slash fraction",
                "The ratio is $\\frac{1}{2}$ (Page 1).",
                "The ratio is 1/2.",
            ),
            (
                "square root LaTeX vs radical",
                "The value is $\\sqrt{2}$ (Page 1).",
                "The value is √2.",
            ),
            (
                "indexed root LaTeX vs root symbol",
                "The value is $\\sqrt[3]{x}$ (Page 1).",
                "The value is ∛x.",
            ),
            (
                "Greek LaTeX vs Unicode math",
                "The ratio is $\\alpha = \\beta + \\gamma$ (Page 1).",
                "The ratio is α = β + γ.",
            ),
            (
                "Unicode Greek vs LaTeX math",
                "The ratio is α = β + γ (Page 1).",
                "The ratio is $\\alpha = \\beta + \\gamma$.",
            ),
            (
                "times vs cdot",
                "The product is $a \\times b$ (Page 1).",
                "The product is $a \\cdot b$.",
            ),
            (
                "plain equation",
                "The rule is y = mx + b (Page 1).",
                "The rule is y = mx + b.",
            ),
            (
                "plain short equation",
                "The relation is a = b (Page 1).",
                "The relation is a = b.",
            ),
            (
                "plain inequality",
                "The value is x > 5 (Page 1).",
                "The value is x > 5.",
            ),
        ]
        for label, answer, evidence in cases:
            with self.subTest(label=label):
                with patch(
                    "services.claim_verification.generate_judge_response",
                    side_effect=AssertionError("judge must not be called"),
                ):
                    result = verify(answer, make_pages((1, evidence)))
                self.assertTrue(
                    result["all_claims_supported"],
                    msg=result["claims"],
                )
                self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)
                self.assertEqual(result["llm_calls"], 0)

    def test_distorted_math_notations_are_rejected(self) -> None:
        cases = [
            (
                "wrong big-O exponent",
                "Self-attention costs O(n^3 \\cdot d) (Page 1).",
                "Attention has complexity O(n^2 \\cdot d).",
            ),
            (
                "wrong power of two",
                "The hidden size is 2^{10} (Page 1).",
                "The hidden size is 2^{11}.",
            ),
            (
                "wrong subscript",
                "The variable $x_2$ is used (Page 1).",
                "The variable $x_3$ appears.",
            ),
            (
                "unicode wrong subscript",
                "The variable x₃ is used (Page 1).",
                "The variable $x_2$ appears.",
            ),
            (
                "wrong negative exponent",
                "The step size is $10^{-3}$ (Page 1).",
                "The step size is $10^{-4}$.",
            ),
            (
                "wrong fraction",
                "The ratio is $\\frac{1}{2}$ (Page 1).",
                "The ratio is 2/3.",
            ),
            (
                "wrong indexed root",
                "The value is $\\sqrt[4]{x}$ (Page 1).",
                "The value is ∛x.",
            ),
            (
                "wrong Greek sign",
                "The ratio is $\\alpha = \\beta + \\gamma$ (Page 1).",
                "The ratio is α = β − γ.",
            ),
            (
                "wrong multiplication operator",
                "The product is $a \\times b$ (Page 1).",
                "The product is $a / b$.",
            ),
            (
                "wrong plain equation right side",
                "The rule is y = mx + b (Page 1).",
                "The rule is y = kx + b.",
            ),
            (
                "wrong plain short equation",
                "The relation is a = b (Page 1).",
                "The relation is a = c.",
            ),
            (
                "reversed numeric inequality",
                "The value is x > 5 (Page 1).",
                "The value is x < 5.",
            ),
        ]
        for label, answer, evidence in cases:
            with self.subTest(label=label):
                with patch(
                    "services.claim_verification.generate_judge_response",
                    side_effect=AssertionError("judge must not be called"),
                ):
                    result = verify(answer, make_pages((1, evidence)))
                self.assertFalse(
                    result["all_claims_supported"],
                    msg=result["claims"],
                )
                self.assertIn(
                    result["claims"][0]["status"],
                    {cv.UNSUPPORTED, cv.CONTRADICTED},
                )
                self.assertEqual(
                    result["claims"][0]["method"], "deterministic"
                )
                self.assertEqual(result["llm_calls"], 0)


class TestSemanticJudgeProtocol(unittest.TestCase):
    def _judge_paraphrase(self, raw_response):
        pages = make_pages((1, PARAPHRASE_EVIDENCE))
        with patch(
            "services.claim_verification.generate_judge_response",
            return_value=(raw_response, {"http_status": 200}),
        ) as mock_judge:
            result = cv.verify_answer_claims(
                answer=PARAPHRASE_ANSWER,
                pages=pages,
                allow_llm=True,
                embed_fn=uniform_embed,
            )
        return result, mock_judge

    def test_grounded_zero_overlap_paraphrase_is_supported_by_judge(self) -> None:
        raw = judge_json(
            judge_result(
                1,
                "SUPPORTED",
                page=1,
                quote=PARAPHRASE_EVIDENCE,
                reason="Both express that training needs annotated examples.",
            )
        )
        result, mock_judge = self._judge_paraphrase(raw)
        self.assertEqual(mock_judge.call_count, 1)
        self.assertEqual(result["llm_calls"], 1)
        self.assertTrue(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)
        self.assertEqual(result["claims"][0]["method"], "llm_judge")
        self.assertEqual(result["verification_method"], "local+llm_judge")

    def test_fenced_json_response_is_parsed_and_still_validated(self) -> None:
        raw = "```json\n" + judge_json(
            judge_result(1, "SUPPORTED", page=1, quote=PARAPHRASE_EVIDENCE)
        ) + "\n```"
        result, _ = self._judge_paraphrase(raw)
        self.assertTrue(result["all_claims_supported"])

    def test_judge_supported_is_not_trusted_for_partial_substitution(
        self,
    ) -> None:
        answer = "The model processes images (Page 1)."
        evidence_text = "The model processes audio and video."
        raw = judge_json(
            judge_result(
                1,
                "SUPPORTED",
                page=1,
                quote=evidence_text,
                reason="Claims the evidence supports image processing.",
            )
        )
        with patch(
            "services.claim_verification.generate_judge_response",
            return_value=(raw, {"http_status": 200}),
        ):
            result = cv.verify_answer_claims(
                answer=answer,
                pages=make_pages((1, evidence_text)),
                allow_llm=True,
                embed_fn=uniform_embed,
            )
        self.assertEqual(result["llm_calls"], 1)
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(
            result["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
        )
        self.assertIn(
            "did not cover the claim's substantive terms",
            result["claims"][0]["reason"],
        )

    def test_judge_unsupported_and_insufficient_statuses_reject(self) -> None:
        for status in ("UNSUPPORTED", "INSUFFICIENT_EVIDENCE"):
            with self.subTest(status=status):
                # Status-only rejection records are valid without a quote.
                raw = json.dumps({
                    "results": [{
                        "id": 1,
                        "status": status,
                        "reason": "Evidence does not establish the claim.",
                    }]
                })
                result, _ = self._judge_paraphrase(raw)
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(result["claims"][0]["status"], status)
                self.assertEqual(result["claims"][0]["method"], "llm_judge")

    def test_judge_supported_requires_quote_to_cover_claim(self) -> None:
        # The quote is verbatim on the supplied page and shares one word with
        # the claim, but leaves out the claim's remaining substantive terms.
        evidence_text = (
            "Training uses attention. " + PARAPHRASE_EVIDENCE
        )
        raw = judge_json(
            judge_result(
                1,
                "SUPPORTED",
                page=1,
                quote="Training uses attention.",
                reason="Unrelated quote.",
            )
        )
        with patch(
            "services.claim_verification.generate_judge_response",
            return_value=(raw, {"http_status": 200}),
        ):
            result = cv.verify_answer_claims(
                answer=PARAPHRASE_ANSWER,
                pages=make_pages((1, evidence_text)),
                allow_llm=True,
                embed_fn=uniform_embed,
            )
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(
            result["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
        )

    def test_judge_paraphrase_fails_closed_when_embeddings_unavailable(
        self,
    ) -> None:
        calls = []

        def embed_then_fail(texts):
            calls.append(list(texts))
            if len(calls) == 1:
                return uniform_embed(texts)
            raise RuntimeError("embedding backend unavailable")

        raw = judge_json(
            judge_result(1, "SUPPORTED", page=1, quote=PARAPHRASE_EVIDENCE)
        )
        with patch(
            "services.claim_verification.generate_judge_response",
            return_value=(raw, {"http_status": 200}),
        ):
            result = cv.verify_answer_claims(
                answer=PARAPHRASE_ANSWER,
                pages=make_pages((1, PARAPHRASE_EVIDENCE)),
                allow_llm=True,
                embed_fn=embed_then_fail,
            )
        self.assertEqual(result["llm_calls"], 1)
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(
            result["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
        )
        self.assertIn(
            "did not cover the claim's substantive terms",
            result["claims"][0]["reason"],
        )

    def test_malformed_or_invalid_judge_outputs_fail_closed(self) -> None:
        invalid_payloads = [
            ("not json at all", "Malformed verification JSON response."),
            ("", "empty response"),
            (None, "empty response"),
            (
                json.dumps({"results": []}),
                "omitted this claim",
            ),
            (
                json.dumps({"results": [{"id": 7, "status": "SUPPORTED",
                                            "evidence_page": 1,
                                            "evidence_quote": PARAPHRASE_EVIDENCE}]}),
                "omitted this claim",
            ),
            (
                json.dumps({"results": [
                    {"id": 1, "status": "SUPPORTED", "evidence_page": 1,
                     "evidence_quote": PARAPHRASE_EVIDENCE},
                    {"id": 1, "status": "SUPPORTED", "evidence_page": 1,
                     "evidence_quote": PARAPHRASE_EVIDENCE},
                ]}),
                "duplicate ids",
            ),
            (
                judge_json(
                    judge_result(1, "MAYBE", page=1, quote=PARAPHRASE_EVIDENCE)
                ),
                "unknown status",
            ),
            (
                judge_json(
                    judge_result(1, "SUPPORTED", page=2,
                                 quote=PARAPHRASE_EVIDENCE)
                ),
                "outside the supplied evidence",
            ),
            (
                judge_json(
                    judge_result(1, "SUPPORTED", page=1,
                                 quote="Fabricated quote not in page.")
                ),
                "not found verbatim",
            ),
            (
                json.dumps({"results": "not-a-list"}),
                "did not contain a results list",
            ),
        ]
        for payload, expected_fragment in invalid_payloads:
            with self.subTest(expected_fragment=expected_fragment):
                result, mock_judge = self._judge_paraphrase(payload)
                self.assertEqual(mock_judge.call_count, 1)
                self.assertEqual(result["llm_calls"], 1)
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
                )
                combined = (
                    result["claims"][0]["reason"] + " "
                    + (result.get("verification_failure") or "")
                )
                self.assertIn(expected_fragment, combined)

    def test_provider_exceptions_and_timeouts_fail_closed(self) -> None:
        for error in (RuntimeError("provider error"), TimeoutError("timeout")):
            with self.subTest(error=type(error).__name__):
                with patch(
                    "services.claim_verification.generate_judge_response",
                    side_effect=error,
                ) as mock_judge:
                    result = cv.verify_answer_claims(
                        answer=PARAPHRASE_ANSWER,
                        pages=make_pages((1, PARAPHRASE_EVIDENCE)),
                        allow_llm=True,
                        embed_fn=uniform_embed,
                    )
                self.assertEqual(mock_judge.call_count, 1)
                self.assertEqual(result["llm_calls"], 1)
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
                )
                self.assertEqual(result["claims"][0]["method"], "llm_judge")
                self.assertIn("provider failed", result["verification_failure"])
                self.assertEqual(
                    result["verification_method"], "local+llm_judge_failed"
                )

    def test_ambiguous_claims_are_batched_into_one_judge_call(self) -> None:
        pages = make_pages(
            (1, PARAPHRASE_EVIDENCE),
            (2, "Deployment depends on annotated examples."),
        )
        answer = (
            "Training requires labeled data (Page 1). "
            "Inference needs compact models (Page 2)."
        )
        raw = judge_json(
            judge_result(
                1, "SUPPORTED", page=1, quote=PARAPHRASE_EVIDENCE
            ),
            judge_result(
                2, "SUPPORTED", page=2,
                quote="Deployment depends on annotated examples.",
            ),
        )
        with patch(
            "services.claim_verification.generate_judge_response",
            return_value=(raw, {"http_status": 200}),
        ) as mock_judge:
            result = cv.verify_answer_claims(
                answer=answer,
                pages=pages,
                allow_llm=True,
                embed_fn=uniform_embed,
            )
        self.assertEqual(mock_judge.call_count, 1)
        self.assertEqual(result["claim_count"], 2)
        self.assertTrue(result["all_claims_supported"])
        prompt = mock_judge.call_args.args[0]
        payload = json.loads(prompt.split("CLAIMS_AND_EVIDENCE:\n", 1)[1])
        self.assertEqual([item["id"] for item in payload], [1, 2])

    def test_only_ambiguous_claims_are_sent_to_judge(self) -> None:
        pages = make_pages(
            (1, "The model uses dropout. " + PARAPHRASE_EVIDENCE)
        )
        answer = (
            "The model uses dropout (Page 1). "
            "Training requires labeled data (Page 1)."
        )
        raw = judge_json(
            judge_result(2, "SUPPORTED", page=1, quote=PARAPHRASE_EVIDENCE)
        )
        with patch(
            "services.claim_verification.generate_judge_response",
            return_value=(raw, {"http_status": 200}),
        ) as mock_judge:
            result = cv.verify_answer_claims(
                answer=answer,
                pages=pages,
                allow_llm=True,
                embed_fn=uniform_embed,
            )
        self.assertEqual(mock_judge.call_count, 1)
        self.assertEqual(
            [claim["status"] for claim in result["claims"]],
            [cv.SUPPORTED, cv.SUPPORTED],
        )
        self.assertEqual(result["claims"][0]["method"], "local")
        self.assertEqual(result["claims"][1]["method"], "llm_judge")
        prompt = mock_judge.call_args.args[0]
        payload = json.loads(prompt.split("CLAIMS_AND_EVIDENCE:\n", 1)[1])
        self.assertEqual([item["id"] for item in payload], [2])


class TestSemanticDocumentIsolation(unittest.TestCase):
    def test_pages_from_another_document_are_discarded(self) -> None:
        pages = [
            {
                "page": 1,
                "text": "Beta systems combine sensors.",
                "document_id": "doc-b",
            },
            {
                "page": 2,
                "text": "Alpha methods use calibration.",
                "document_id": "doc-a",
            },
            {
                "page": 3,
                "text": "Alpha methods use calibration.",
            },
        ]
        blocked = verify(
            "Beta systems combine sensors (Page 1).",
            pages,
            document_id="doc-a",
        )
        self.assertFalse(blocked["all_claims_supported"])
        self.assertNotEqual(blocked["claims"][0]["status"], cv.SUPPORTED)

        allowed = verify(
            "Alpha methods use calibration (Page 2).",
            pages,
            document_id="doc-a",
        )
        self.assertTrue(allowed["all_claims_supported"])

        # Context entries without document_id are accepted because they were
        # produced for the requested document; mismatched ids are still dropped.
        page_without_id = verify(
            "Alpha methods use calibration (Page 3).",
            pages,
            document_id="doc-a",
        )
        self.assertTrue(page_without_id["all_claims_supported"])

    def test_load_document_pages_rechecks_metadata_document_id(self) -> None:
        captured = {}

        class MisbehavingCollection:
            def get(self, *, where, include):
                captured["where"] = where
                captured["include"] = include
                return {
                    "documents": [
                        "Foreign document secret.",
                        "Allowed document evidence.",
                    ],
                    "metadatas": [
                        {
                            "document_id": "doc-b",
                            "page": 1,
                            "chunk_index": 0,
                        },
                        {
                            "document_id": "doc-a",
                            "page": 2,
                            "chunk_index": 0,
                        },
                    ],
                }

        loaded = load_document_pages(
            "doc-a", collection=MisbehavingCollection()
        )
        self.assertEqual(captured["where"], {"document_id": "doc-a"})
        self.assertIn("documents", captured["include"])
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["page"], 2)
        self.assertEqual(loaded[0]["document_id"], "doc-a")
        self.assertEqual(loaded[0]["text"], "Allowed document evidence.")

    def test_verify_with_document_id_never_uses_foreign_page(self) -> None:
        result = verify(
            "Alpha methods use calibration (Page 2).",
            [
                {
                    "page": 1,
                    "text": "Alpha methods use calibration.",
                    "document_id": "doc-b",
                }
            ],
            document_id="doc-a",
        )
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(result["document_id"], "doc-a")


class TestAskSemanticIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def _retrieved(self, pages):
        return [
            {
                "page": entry["page"],
                "chunk_index": 0,
                "text": entry["text"],
            }
            for entry in pages
        ]

    def _context(self, pages):
        return "\n\n".join(
            f"Page {entry['page']}:\n{entry['text']}" for entry in pages
        )

    def test_ask_supported_answer_passes_semantic_verification(self) -> None:
        text = "Scaled dot-product attention uses softmax."
        pages = [{"page": 4, "text": text}]
        generated = "Scaled dot-product attention uses softmax (Page 4)."
        with (
            patch("main.search_documents", return_value=self._retrieved(pages)),
            patch("main.has_sufficient_evidence", return_value=True),
            patch(
                "main.build_grounded_context",
                return_value=(self._context(pages), pages),
            ),
            patch("main.generate_answer", return_value=generated),
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("embeddings must not be called"),
            ),
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=AssertionError("judge must not be called"),
            ),
        ):
            response = self.client.get(
                "/ask",
                params={
                    "question": "What does attention use?",
                    "document_id": "doc-1",
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], generated)
        self.assertFalse(body["insufficient_evidence"])
        self.assertEqual(body["source_pages"], [4])
        validation = body["answer_validation"]
        self.assertTrue(validation["semantic_validation_performed"])
        self.assertEqual(validation["semantic_validation_method"], "local")
        self.assertEqual(
            validation["claim_verification_counts"][cv.SUPPORTED], 1
        )
        self.assertTrue(body["claim_verification"]["all_claims_supported"])
        self.assertEqual(body["claim_verification"]["llm_calls"], 0)

    def test_ask_semantic_rejection_returns_exact_abstention(self) -> None:
        text = "The model uses dropout."
        pages = [{"page": 1, "text": text}]
        generated = "The model uses only dropout (Page 1)."
        with (
            patch("main.search_documents", return_value=self._retrieved(pages)),
            patch("main.has_sufficient_evidence", return_value=True),
            patch(
                "main.build_grounded_context",
                return_value=(self._context(pages), pages),
            ),
            patch("main.generate_answer", return_value=generated),
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("embeddings must not be called"),
            ),
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=AssertionError("judge must not be called"),
            ),
        ):
            response = self.client.get(
                "/ask",
                params={
                    "question": "What does the model use?",
                    "document_id": "doc-1",
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], EXACT_ABSTENTION)
        self.assertEqual(body["answer"], INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertTrue(body["insufficient_evidence"])
        self.assertEqual(body["sources"], [])
        self.assertEqual(body["source_pages"], [])
        self.assertTrue(body["answer_validation"]["rejected_generation"])
        self.assertTrue(
            body["answer_validation"]["semantic_validation_performed"]
        )
        self.assertIn(
            "semantic claim verification",
            body["answer_validation"]["abstention_reason"].lower(),
        )
        claim_verification = body["claim_verification"]
        self.assertFalse(claim_verification["all_claims_supported"])
        self.assertEqual(
            claim_verification["claims"][0]["status"], cv.UNSUPPORTED
        )
        self.assertEqual(claim_verification["llm_calls"], 0)

    def test_ask_deterministic_rejection_short_circuits_semantic_verifier(
        self,
    ) -> None:
        text = "Scaled dot-product attention uses softmax. The encoder has 8 layers."
        pages = [{"page": 4, "text": text}]
        cases = [
            (
                "invalid citation",
                "Scaled dot-product attention uses softmax (Page 9).",
                "invalid_citations",
            ),
            (
                "missing citation",
                "Scaled dot-product attention uses softmax.",
                "missing_citations",
            ),
            (
                "numeric mismatch",
                "The encoder has 12 layers (Page 4).",
                "numeric_warnings",
            ),
        ]
        for label, generated, warning_key in cases:
            with self.subTest(label=label):
                with (
                    patch(
                        "main.search_documents",
                        return_value=self._retrieved(pages),
                    ),
                    patch("main.has_sufficient_evidence", return_value=True),
                    patch(
                        "main.build_grounded_context",
                        return_value=(self._context(pages), pages),
                    ),
                    patch("main.generate_answer", return_value=generated),
                    patch(
                        "main.verify_answer_claims",
                        side_effect=AssertionError(
                            "semantic verification must not run"
                        ),
                    ) as mock_verify,
                    patch(
                        "services.claim_verification.generate_judge_response",
                        side_effect=AssertionError("judge must not be called"),
                    ),
                ):
                    response = self.client.get(
                        "/ask",
                        params={
                            "question": "Explain the model.",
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
                self.assertNotIn("claim_verification", body)
                mock_verify.assert_not_called()

    def test_ask_empty_retrieval_returns_exact_abstention_without_semantic(
        self,
    ) -> None:
        with (
            patch("main.search_documents", return_value=[]),
            patch("main.document_exists", return_value=True),
            patch(
                "main.verify_answer_claims",
                side_effect=AssertionError("semantic verification must not run"),
            ) as mock_verify,
            patch("main.generate_answer") as mock_generate,
        ):
            response = self.client.get(
                "/ask",
                params={
                    "question": "What is attention?",
                    "document_id": "doc-1",
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], EXACT_ABSTENTION)
        self.assertTrue(body["insufficient_evidence"])
        self.assertEqual(body["sources"], [])
        self.assertEqual(body["source_pages"], [])
        mock_verify.assert_not_called()
        mock_generate.assert_not_called()

    def test_ask_judge_paraphrase_success_and_provider_timeout(self) -> None:
        pages = [{"page": 1, "text": PARAPHRASE_EVIDENCE}]
        generated = PARAPHRASE_ANSWER
        raw = judge_json(
            judge_result(1, "SUPPORTED", page=1, quote=PARAPHRASE_EVIDENCE)
        )
        with (
            patch("main.search_documents", return_value=self._retrieved(pages)),
            patch("main.has_sufficient_evidence", return_value=True),
            patch(
                "main.build_grounded_context",
                return_value=(self._context(pages), pages),
            ),
            patch("main.generate_answer", return_value=generated),
            patch(
                "services.claim_verification._default_embed",
                side_effect=uniform_embed,
            ),
            patch(
                "services.claim_verification.generate_judge_response",
                return_value=(raw, {"http_status": 200}),
            ) as mock_judge,
        ):
            response = self.client.get(
                "/ask",
                params={
                    "question": "What does training require?",
                    "document_id": "doc-1",
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], generated)
        self.assertFalse(body["insufficient_evidence"])
        self.assertEqual(body["source_pages"], [1])
        self.assertEqual(mock_judge.call_count, 1)
        claim_verification = body["claim_verification"]
        self.assertTrue(claim_verification["all_claims_supported"])
        self.assertEqual(claim_verification["verification_method"], "local+llm_judge")
        self.assertEqual(claim_verification["llm_calls"], 1)
        self.assertEqual(
            body["answer_validation"]["semantic_validation_method"],
            "local+llm_judge",
        )

        with (
            patch("main.search_documents", return_value=self._retrieved(pages)),
            patch("main.has_sufficient_evidence", return_value=True),
            patch(
                "main.build_grounded_context",
                return_value=(self._context(pages), pages),
            ),
            patch("main.generate_answer", return_value=generated),
            patch(
                "services.claim_verification._default_embed",
                side_effect=uniform_embed,
            ),
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=TimeoutError("verification timed out"),
            ) as mock_judge,
        ):
            failed = self.client.get(
                "/ask",
                params={
                    "question": "What does training require?",
                    "document_id": "doc-1",
                },
            )
        self.assertEqual(failed.status_code, 200)
        failed_body = failed.json()
        self.assertEqual(failed_body["answer"], EXACT_ABSTENTION)
        self.assertTrue(failed_body["insufficient_evidence"])
        self.assertEqual(failed_body["sources"], [])
        self.assertEqual(failed_body["source_pages"], [])
        self.assertEqual(mock_judge.call_count, 1)
        self.assertTrue(failed_body["answer_validation"]["rejected_generation"])
        failure = failed_body["claim_verification"]
        self.assertFalse(failure["all_claims_supported"])
        self.assertEqual(
            failure["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
        )
        self.assertIn("provider failed", failure["verification_failure"])
        self.assertEqual(
            failure["verification_method"], "local+llm_judge_failed"
        )

    def test_ask_math_and_qualitative_claims_preserve_abstention_paths(self) -> None:
        pages = [
            {
                "page": 6,
                "text": (
                    "Self-attention layers are faster than recurrent layers "
                    "when n < d. The complexity is O(n^2 \\cdot d)."
                ),
            }
        ]
        supported = (
            "Self-attention layers are faster than recurrent layers "
            "when n < d (Page 6). The complexity is O(n² · d) (Page 6)."
        )
        with (
            patch("main.search_documents", return_value=self._retrieved(pages)),
            patch("main.has_sufficient_evidence", return_value=True),
            patch(
                "main.build_grounded_context",
                return_value=(self._context(pages), pages),
            ),
            patch("main.generate_answer", return_value=supported),
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("embeddings must not be called"),
            ),
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=AssertionError("judge must not be called"),
            ),
        ):
            response = self.client.get(
                "/ask",
                params={
                    "question": "Compare attention layers and complexity.",
                    "document_id": "doc-1",
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], supported)
        self.assertTrue(body["claim_verification"]["all_claims_supported"])
        self.assertEqual(body["claim_verification"]["claim_count"], 2)
        self.assertEqual(
            [claim["status"] for claim in body["claim_verification"]["claims"]],
            [cv.SUPPORTED, cv.SUPPORTED],
        )

        distorted = (
            "Self-attention layers are faster than recurrent layers "
            "when n > d (Page 6). The complexity is O(n³ · d) (Page 6)."
        )
        with (
            patch("main.search_documents", return_value=self._retrieved(pages)),
            patch("main.has_sufficient_evidence", return_value=True),
            patch(
                "main.build_grounded_context",
                return_value=(self._context(pages), pages),
            ),
            patch("main.generate_answer", return_value=distorted),
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("embeddings must not be called"),
            ),
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=AssertionError("judge must not be called"),
            ),
        ):
            rejected = self.client.get(
                "/ask",
                params={
                    "question": "Compare attention layers and complexity.",
                    "document_id": "doc-1",
                },
            )
        self.assertEqual(rejected.status_code, 200)
        rejected_body = rejected.json()
        self.assertEqual(rejected_body["answer"], EXACT_ABSTENTION)
        self.assertTrue(rejected_body["insufficient_evidence"])
        self.assertTrue(
            rejected_body["answer_validation"]["rejected_generation"]
        )


class _AdversarialVerificationMixin:
    def verify_local(self, answer, pages):
        with (
            patch(
                "services.claim_verification.generate_judge_response",
                side_effect=AssertionError("judge must not be called"),
            ),
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("default embeddings must not be called"),
            ),
        ):
            return verify(answer, pages)

    def verify_with_mocked_judge(self, answer, pages, quote):
        raw = judge_json(
            judge_result(
                1,
                "SUPPORTED",
                page=1,
                quote=quote,
                reason="Mock judge asserts support.",
            )
        )
        with (
            patch(
                "services.claim_verification.generate_judge_response",
                return_value=(raw, {"http_status": 200}),
            ) as mock_judge,
            patch(
                "services.claim_verification._default_embed",
                side_effect=AssertionError("default embeddings must not be called"),
            ),
        ):
            result = cv.verify_answer_claims(
                answer=answer,
                pages=pages,
                allow_llm=True,
                embed_fn=uniform_embed,
            )
        return result, mock_judge


class TestAdversarialNumericGrounding(
    _AdversarialVerificationMixin,
    unittest.TestCase,
):
    def test_signed_numbers_and_percentages(self) -> None:
        cases = [
            (
                "negative temperature contradicted",
                "The temperature is -5 C (Page 1).",
                "The temperature is 5 C.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "negative percentage contradicted",
                "The discount is -5% (Page 1).",
                "The discount is 5%.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "decimal percentage supported",
                "Score is 95.5% (Page 1).",
                "Score is 95.5%.",
                True,
                cv.SUPPORTED,
            ),
            (
                "decimal percentage substituted",
                "Score is 95.5% (Page 1).",
                "Score is 95.6%.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "negative value absent on page",
                "There are -10 items (Page 1).",
                "There are 10 items.",
                False,
                cv.CONTRADICTED,
            ),
        ]
        for label, answer, evidence, accepted, expected_status in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertEqual(result["all_claims_supported"], accepted)
                self.assertEqual(
                    result["claims"][0]["status"], expected_status
                )
                self.assertEqual(result["llm_calls"], 0)

    def test_attached_units_multipliers_and_measurements(self) -> None:
        cases = [
            (
                "attached time unit mismatch",
                "Latency is 6ms (Page 1).",
                "Latency is 5 ms.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "attached time unit equivalent spacing",
                "Latency is 6ms (Page 1).",
                "Latency is 6 ms.",
                True,
                cv.SUPPORTED,
            ),
            (
                "storage unit mismatch",
                "Storage is 20GB (Page 1).",
                "Storage is 10 GB.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "storage unit equivalent spacing",
                "Storage is 20GB (Page 1).",
                "Storage is 20 GB.",
                True,
                cv.SUPPORTED,
            ),
            (
                "multiplier mismatch",
                "Speed is 3x (Page 1).",
                "Speed is 2x.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "multiplier supported",
                "Speed is 3x (Page 1).",
                "Speed is 3x.",
                True,
                cv.SUPPORTED,
            ),
            (
                "measurement with space supported",
                "Width is 3.5 mm (Page 1).",
                "Width is 3.5mm.",
                True,
                cv.SUPPORTED,
            ),
            (
                "measurement unit swap rejected",
                "Width is 3.5 mm (Page 1).",
                "Width is 3.5 cm.",
                False,
                cv.CONTRADICTED,
            ),
        ]
        for label, answer, evidence, accepted, expected_status in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertEqual(result["all_claims_supported"], accepted)
                self.assertEqual(
                    result["claims"][0]["status"], expected_status
                )

    def test_ordinals_and_dates(self) -> None:
        cases = [
            (
                "ordinal mismatch",
                "The 6th layer uses dropout (Page 1).",
                "The 5th layer uses dropout.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "ordinal supported",
                "The 6th layer uses dropout (Page 1).",
                "The 6th layer uses dropout.",
                True,
                cv.SUPPORTED,
            ),
            (
                "ordinal is not cardinal",
                "The 6th layer uses dropout (Page 1).",
                "The 6 layer uses dropout.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "date ordinal equivalent to cardinal day",
                "The date is January 6th, 2024 (Page 1).",
                "The date is January 6, 2024.",
                True,
                cv.SUPPORTED,
            ),
            (
                "date day mismatch",
                "The date is January 6th, 2024 (Page 1).",
                "The date is January 5, 2024.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "slash date supported",
                "The date is 5/5/2024 (Page 1).",
                "The date is 5/5/2024.",
                True,
                cv.SUPPORTED,
            ),
            (
                "slash date day mismatch",
                "The date is 6/5/2024 (Page 1).",
                "The date is 5/5/2024.",
                False,
                cv.CONTRADICTED,
            ),
        ]
        for label, answer, evidence, accepted, expected_status in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertEqual(result["all_claims_supported"], accepted)
                self.assertEqual(
                    result["claims"][0]["status"], expected_status
                )

    def test_swapped_values_across_entities_are_rejected(self) -> None:
        evidence = "Model A has 8 layers. Model B has 12 layers."
        cases = [
            (
                "Model A takes Model B's value",
                "Model A has 12 layers (Page 1).",
                False,
                cv.CONTRADICTED,
            ),
            (
                "Model B keeps its value",
                "Model B has 12 layers (Page 1).",
                True,
                cv.SUPPORTED,
            ),
            (
                "unknown entity label",
                "Model C has 12 layers (Page 1).",
                False,
                cv.UNSUPPORTED,
            ),
            (
                "entity value present elsewhere on page",
                "The red model has 12 layers (Page 1).",
                False,
                cv.CONTRADICTED,
            ),
        ]
        for label, answer, accepted, expected_status in cases:
            with self.subTest(label=label):
                pages = (
                    make_pages(
                        (1, "The red model has 8 layers. The blue model has 12 layers.")
                    )
                    if label == "entity value present elsewhere on page"
                    else make_pages((1, evidence))
                )
                result = self.verify_local(answer, pages)
                self.assertEqual(result["all_claims_supported"], accepted)
                self.assertEqual(
                    result["claims"][0]["status"], expected_status
                )

    def test_same_sentence_numeric_swaps_are_rejected(self) -> None:
        cases = [
            (
                "same sentence 8 and 12 layers",
                "The model has 8 layers and 12 layers (Page 1).",
                "The model has 8 layers.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "same sentence 8 and 8 layers",
                "The model has 8 layers and 8 layers (Page 1).",
                "The model has 8 layers.",
                True,
                cv.SUPPORTED,
            ),
            (
                "two entities same sentence supported",
                "Model A has 8 layers and Model B has 12 layers (Page 1).",
                "Model A has 8 layers. Model B has 12 layers.",
                True,
                cv.SUPPORTED,
            ),
            (
                "two entities same sentence swapped",
                "Model A has 12 layers and Model B has 8 layers (Page 1).",
                "Model A has 8 layers. Model B has 12 layers.",
                False,
                cv.CONTRADICTED,
            ),
        ]
        for label, answer, evidence, accepted, expected_status in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertEqual(result["all_claims_supported"], accepted)
                if len(result["claims"]) == 1:
                    self.assertEqual(
                        result["claims"][0]["status"], expected_status
                    )
                else:
                    self.assertEqual(
                        {claim["status"] for claim in result["claims"]},
                        {expected_status},
                    )

    def test_markdown_table_cells_are_grounded_by_row(self) -> None:
        table_evidence = (
            "| Model | Layers |\n"
            "| --- | --- |\n"
            "| A | 8 |\n"
            "| B | 12 |"
        )
        cases = [
            (
                "correct table answer against prose",
                table_evidence,
                "Model A has 8 layers. Model B has 12 layers.",
                True,
            ),
            (
                "swapped table answer against prose",
                "| Model | Layers |\n| --- | --- |\n| A | 12 |\n| B | 8 |",
                "Model A has 8 layers. Model B has 12 layers.",
                False,
            ),
            (
                "correct table answer against table",
                table_evidence,
                table_evidence,
                True,
            ),
            (
                "swapped table answer against table",
                "| Model | Layers |\n| --- | --- |\n| A | 12 |\n| B | 8 |",
                table_evidence,
                False,
            ),
            (
                "prose answer wrong row against table",
                "Model A has 12 layers (Page 1).",
                table_evidence,
                False,
            ),
            (
                "prose answer correct row against table",
                "Model B has 12 layers (Page 1).",
                table_evidence,
                True,
            ),
        ]
        for label, answer, evidence, accepted in cases:
            with self.subTest(label=label):
                result = self.verify_local(
                    answer, make_pages((1, evidence))
                )
                self.assertEqual(result["all_claims_supported"], accepted)
        swapped = self.verify_local(
            "| Model | Layers |\n| --- | --- |\n| A | 12 |\n| B | 8 |",
            make_pages((1, table_evidence)),
        )
        self.assertEqual(
            {claim["status"] for claim in swapped["claims"]},
            {cv.CONTRADICTED},
        )

    def test_borderless_pipe_table_rows_keep_cell_associations(self) -> None:
        evidence = "Model | Layers\nA | 8\nB | 12"
        cases = [
            (
                "correct prose against borderless table",
                "Model A has 8 layers. Model B has 12 layers.",
                True,
            ),
            (
                "swapped prose against borderless table",
                "Model A has 12 layers (Page 1).",
                False,
            ),
            (
                "correct borderless table answer",
                evidence,
                True,
            ),
            (
                "swapped borderless table answer",
                "Model | Layers\nA | 12\nB | 8",
                False,
            ),
        ]
        for label, answer, accepted in cases:
            with self.subTest(label=label):
                result = self.verify_local(
                    answer, make_pages((1, evidence))
                )
                self.assertEqual(result["all_claims_supported"], accepted)

    def test_deterministic_numeric_validator_handles_new_literal_kinds(
        self,
    ) -> None:
        cases = [
            (
                "6ms vs 5ms",
                "Latency is 6ms (Page 1).",
                "Page 1:\nLatency is 5ms.",
                True,
            ),
            (
                "6ms vs 6 ms",
                "Latency is 6ms (Page 1).",
                "Page 1:\nLatency is 6 ms.",
                False,
            ),
            (
                "-5% vs 5%",
                "The discount is -5% (Page 1).",
                "Page 1:\nThe discount is 5%.",
                True,
            ),
            (
                "3x vs 2x",
                "Speed is 3x (Page 1).",
                "Page 1:\nSpeed is 2x.",
                True,
            ),
            (
                "6th vs 6",
                "The 6th layer (Page 1).",
                "Page 1:\nThe 6 layer.",
                True,
            ),
            (
                "90 percent vs 90%",
                "Accuracy is 90 percent (Page 1).",
                "Page 1:\nAccuracy is 90%.",
                False,
            ),
            (
                "90 percentage vs 90%",
                "Accuracy is 90 percentage (Page 1).",
                "Page 1:\nAccuracy is 90%.",
                False,
            ),
            (
                "3.5mm vs 3.5 mm",
                "Width is 3.5mm (Page 1).",
                "Page 1:\nWidth is 3.5 mm.",
                False,
            ),
            (
                "3.5mm vs 3.5 cm",
                "Width is 3.5mm (Page 1).",
                "Page 1:\nWidth is 3.5 cm.",
                True,
            ),
            (
                "date ordinal equivalent",
                "The date is January 6th, 2024 (Page 1).",
                "Page 1:\nThe date is January 6, 2024.",
                False,
            ),
            (
                "slash date supported",
                "The date is 5/5/2024 (Page 1).",
                "Page 1:\nThe date is 5/5/2024.",
                False,
            ),
            (
                "slash date mismatch",
                "The date is 6/5/2024 (Page 1).",
                "Page 1:\nThe date is 5/5/2024.",
                True,
            ),
        ]
        for label, answer, context, expects_warning in cases:
            with self.subTest(label=label):
                warnings = av.find_numeric_support_warnings(
                    answer, context
                )
                self.assertEqual(bool(warnings), expects_warning, warnings)

        equal_keys = [
            (("90 percent", "90%"), True),
            (("90 percentage", "90%"), True),
            (("3.5 mm", "3.5mm"), True),
            (("90 percent", "91%"), False),
            (("3.5 mm", "3.5 cm"), False),
            (("6th", "6"), False),
            (("2.50", "2.5"), True),
            (("90.0%", "90%"), True),
            (("2.5e-3", "0.0025"), True),
            (("2.50e-3", "2.5e-3"), True),
            (("1e3", "1,000"), True),
            (("2.50", "2.6"), False),
        ]
        for (left, right), expected in equal_keys:
            with self.subTest(left=left, right=right):
                left_keys = [c["key"] for c in av.extract_numeric_claims(left)]
                right_keys = [c["key"] for c in av.extract_numeric_claims(right)]
                self.assertEqual(left_keys == right_keys, expected)

        uncited_table = (
            "| Model | Layers |\n| --- | --- |\n| A | 8 |\n| B | 99 |"
        )
        table_context = (
            "Page 1:\n| Model | Layers |\n| --- | --- |\n| A | 8 |\n| B | 99 |"
        )
        self.assertEqual(
            av.find_numeric_support_warnings(uncited_table, table_context),
            [],
        )
        wrong_table = (
            "| Model | Layers |\n| --- | --- |\n| A | 8 |\n| B | 98 |"
        )
        self.assertTrue(
            av.find_numeric_support_warnings(wrong_table, table_context)
        )

    def test_numeric_match_does_not_authorize_unsupported_attachments(
        self,
    ) -> None:
        cases = [
            "The model has 8 layers with dropout (Page 1).",
            "The model has 8 layers using dropout (Page 1).",
            "The model has 8 layers without dropout (Page 1).",
            "The model has 8 layers, which uses dropout (Page 1).",
            "The model has 8 layers, encrypted (Page 1).",
        ]
        for answer in cases:
            with self.subTest(answer=answer):
                result = self.verify_local(
                    answer,
                    make_pages((1, "The model has 8 layers.")),
                )
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(result["llm_calls"], 0)

    def test_comma_separated_entity_value_swaps_are_rejected(self) -> None:
        evidence = "Model A has 8 layers, Model B has 12 layers."
        cases = [
            (
                "comma values supported",
                "Model A has 8 layers, Model B has 12 layers (Page 1).",
                True,
            ),
            (
                "comma values swapped",
                "Model A has 12 layers, Model B has 8 layers (Page 1).",
                False,
            ),
        ]
        for label, answer, accepted in cases:
            with self.subTest(label=label):
                result = self.verify_local(
                    answer, make_pages((1, evidence))
                )
                self.assertEqual(result["all_claims_supported"], accepted)
        swapped = self.verify_local(
            "Model A has 12 layers, Model B has 8 layers (Page 1).",
            make_pages((1, evidence)),
        )
        self.assertEqual(
            swapped["claims"][0]["status"], cv.CONTRADICTED
        )

    def test_coordinated_object_entity_swaps_are_rejected(self) -> None:
        evidence_texts = [
            "Model A has 8 layers and Model B has 12 attention heads.",
            "Model A has 8 layers. Model B has 12 attention heads.",
        ]
        for evidence in evidence_texts:
            with self.subTest(evidence=evidence):
                swapped = self.verify_local(
                    "Model A has 8 layers and 12 attention heads (Page 1).",
                    make_pages((1, evidence)),
                )
                self.assertFalse(swapped["all_claims_supported"])

    def test_compound_colon_claims_require_every_clause_supported(
        self,
    ) -> None:
        answer = "The encoder has 8 layers: it uses dropout (Page 1)."
        claims = cv.extract_claims(answer)
        self.assertEqual(
            [claim["text"] for claim in claims],
            ["The encoder has 8 layers", "it uses dropout"],
        )
        for evidence in [
            "The encoder has 8 layers.",
            "It uses dropout.",
        ]:
            with self.subTest(evidence=evidence):
                result = self.verify_local(
                    answer, make_pages((1, evidence))
                )
                self.assertFalse(result["all_claims_supported"])
        supported = self.verify_local(
            answer,
            make_pages((1, "The encoder has 8 layers. It uses dropout.")),
        )
        self.assertTrue(supported["all_claims_supported"])

    def test_ordinal_day_before_month_is_equivalent(self) -> None:
        cases = [
            (
                "ordinal day with year",
                "The date is 6th January 2024 (Page 1).",
                "The date is 6 January 2024.",
                True,
            ),
            (
                "ordinal day with of and year",
                "The date is 6th of January 2024 (Page 1).",
                "The date is 6 January 2024.",
                True,
            ),
            (
                "ordinal day without year",
                "The date is 6th January (Page 1).",
                "The date is 6 January.",
                True,
            ),
            (
                "ordinal day mismatch",
                "The date is 6th January 2024 (Page 1).",
                "The date is 7 January 2024.",
                False,
            ),
            (
                "ordinal layer remains distinct",
                "The 6th layer uses dropout (Page 1).",
                "The 6 layer uses dropout.",
                False,
            ),
        ]
        for label, answer, evidence, accepted in cases:
            with self.subTest(label=label):
                result = self.verify_local(
                    answer, make_pages((1, evidence))
                )
                self.assertEqual(result["all_claims_supported"], accepted)

    def test_judge_supported_numeric_quote_requires_entity_binding(
        self,
    ) -> None:
        self.assertFalse(
            cv._quote_covers_claim(
                "Model A has 12 layers",
                "Model A has 8 layers. Model B has 12 layers.",
                embed_fn=False,
            )
        )
        self.assertTrue(
            cv._quote_covers_claim(
                "Model A has 12 layers",
                "Model A has 12 layers.",
                embed_fn=False,
            )
        )

    def test_equivalent_decimal_and_scientific_literals_match(self) -> None:
        cases = [
            (
                "trailing decimal zero",
                "The latency is 2.50 ms (Page 1).",
                "The latency is 2.5 ms.",
                True,
            ),
            (
                "trailing percent zero",
                "The accuracy is 90.0% (Page 1).",
                "The accuracy is 90%.",
                True,
            ),
            (
                "scientific notation spelling",
                "The error is 2.50e-3 (Page 1).",
                "The error is 2.5e-3.",
                True,
            ),
            (
                "scientific and decimal magnitude",
                "The error is 2.5e-3 (Page 1).",
                "The error is 0.0025.",
                True,
            ),
            (
                "scientific thousands",
                "The count is 1e3 (Page 1).",
                "The count is 1,000.",
                True,
            ),
            (
                "trailing zero is not a different magnitude",
                "The latency is 2.50 ms (Page 1).",
                "The latency is 2.6 ms.",
                False,
            ),
        ]
        for label, answer, evidence, accepted in cases:
            with self.subTest(label=label):
                result = self.verify_local(
                    answer, make_pages((1, evidence))
                )
                self.assertEqual(result["all_claims_supported"], accepted)
                self.assertEqual(result["llm_calls"], 0)


class TestAdversarialMathPreservation(
    _AdversarialVerificationMixin,
    unittest.TestCase,
):
    def test_big_o_operators_and_parentheses_are_preserved(self) -> None:
        cases = [
            (
                "plus vs minus",
                "The cost is O(n² + d) (Page 1).",
                "The cost is O(n² - d).",
            ),
            (
                "division vs multiplication",
                "The cost is O(n^2 / d) (Page 1).",
                "The cost is O(n^2 \\cdot d).",
            ),
            (
                "addition vs juxtaposition",
                "The cost is O(n + m) (Page 1).",
                "The cost is O(nm).",
            ),
            (
                "multiplication vs addition",
                "The cost is O(n*m) (Page 1).",
                "The cost is O(n + m).",
            ),
            (
                "parentheses change",
                "Cost is O((n + m) · d) (Page 1).",
                "Cost is O(n + m · d).",
            ),
            (
                "exponent change",
                "Cost is O(n³ · d) (Page 1).",
                "Cost is O(n^2 \\cdot d).",
            ),
            (
                "subscript change",
                "Cost is O(n_i) (Page 1).",
                "Cost is O(n_j).",
            ),
        ]
        for label, answer, evidence in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.UNSUPPORTED
                )
                self.assertEqual(
                    result["claims"][0]["method"], "deterministic"
                )

    def test_equivalent_math_notations_are_supported(self) -> None:
        cases = [
            (
                "unicode dot vs latex cdot",
                "Cost is O(n² · d) (Page 1).",
                "Cost is O(n^2 \\cdot d).",
            ),
            (
                "ascii star vs unicode dot",
                "Cost is O(n² · d) (Page 1).",
                "Cost is O(n^2 * d).",
            ),
            (
                "subscript unicode vs latex",
                "Cost is O(n_i · d) (Page 1).",
                "The cost is O(n_{i} \\cdot d).",
            ),
            (
                "negative unicode exponent vs latex",
                "Step is 10⁻³ (Page 1).",
                "Step is $10^{-3}$.",
            ),
            (
                "negative unicode exponent vs caret",
                "Step is 10⁻³ (Page 1).",
                "Step is 10^-3.",
            ),
            (
                "signed exponent",
                "The value is 3⁻² (Page 1).",
                "The value is $3^{-2}$.",
            ),
            (
                "positive unicode exponent",
                "The value is 2³ (Page 1).",
                "The value is $2^3$.",
            ),
            (
                "variable squared",
                "The value is x² (Page 1).",
                "The value is $x^2$.",
            ),
            (
                "negative base value",
                "The value is -x² (Page 1).",
                "The value is $-x^2$.",
            ),
        ]
        for label, answer, evidence in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertTrue(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.SUPPORTED
                )

    def test_unicode_superscript_signs_are_not_lost(self) -> None:
        cases = [
            (
                "negative exponent vs positive exponent",
                "Step is 10⁻³ (Page 1).",
                "Step is 10³.",
                False,
            ),
            (
                "negative leading sign vs positive exponent",
                "Step is -10⁻³ (Page 1).",
                "Step is $10^{-3}$.",
                False,
            ),
            (
                "positive leading sign vs negative exponent",
                "Step is 10⁻³ (Page 1).",
                "Step is $-10^{-3}$.",
                False,
            ),
            (
                "positive x squared vs negative x squared",
                "The value is x² (Page 1).",
                "The value is $-x^2$.",
                False,
            ),
            (
                "negative x squared supported",
                "The value is -x² (Page 1).",
                "The value is $-x^2$.",
                True,
            ),
        ]
        for label, answer, evidence, accepted in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertEqual(result["all_claims_supported"], accepted)

    def test_deterministic_expression_validator_preserves_operators(
        self,
    ) -> None:
        self.assertTrue(
            av.find_unsupported_expressions(
                "The cost is O(n^2 + d).",
                "Page 1:\nThe cost is O(n^2 - d).",
            )
        )
        self.assertTrue(
            av.find_unsupported_expressions(
                "The cost is O(n^2 / d).",
                "Page 1:\nThe cost is O(n^2 \\cdot d).",
            )
        )
        self.assertEqual(
            av.find_unsupported_expressions(
                "The cost is O(n² · d).",
                "Page 1:\nThe cost is O(n^2 \\cdot d).",
            ),
            [],
        )


class TestAdversarialClaimExtraction(
    _AdversarialVerificationMixin,
    unittest.TestCase,
):
    def test_factual_markdown_headings_are_extracted_and_verified(self) -> None:
        claims = cv.extract_claims("### The system avoids encryption\n")
        self.assertEqual([claim["text"] for claim in claims], [
            "The system avoids encryption"
        ])
        result = self.verify_local(
            "### The system avoids encryption\n",
            make_pages((1, "The system uses encryption.")),
        )
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.CONTRADICTED)

        mixed = cv.extract_claims(
            "### The system avoids encryption\n\n"
            "The system uses encryption (Page 1)."
        )
        self.assertEqual(
            [claim["text"] for claim in mixed],
            ["The system avoids encryption", "The system uses encryption"],
        )
        mixed_result = self.verify_local(
            "### The system avoids encryption\n\n"
            "The system uses encryption (Page 1).",
            make_pages((1, "The system uses encryption.")),
        )
        self.assertFalse(mixed_result["all_claims_supported"])
        self.assertEqual(
            [claim["status"] for claim in mixed_result["claims"]],
            [cv.CONTRADICTED, cv.SUPPORTED],
        )

        label_only = cv.extract_claims(
            "### Overview\nThe system uses encryption (Page 1)."
        )
        self.assertEqual(
            [claim["text"] for claim in label_only],
            ["The system uses encryption"],
        )

    def test_fenced_code_factual_and_syntactic_claims(self) -> None:
        self.assertEqual(
            cv.extract_claims("```python\ndef f(x):\n    return x + 1\n```"),
            [],
        )
        code_result = self.verify_local(
            "```python\ndef f(x):\n    return x + 1\n```",
            make_pages((1, "The model has 8 layers.")),
        )
        self.assertFalse(code_result["all_claims_supported"])
        self.assertEqual(code_result["claims"], [])

        fenced_claims = cv.extract_claims(
            "```\nThe model has 8 layers (Page 1).\n```"
        )
        self.assertEqual(
            [claim["text"] for claim in fenced_claims],
            ["The model has 8 layers"],
        )
        fenced_result = self.verify_local(
            "```\nThe model has 12 layers (Page 1).\n```",
            make_pages((1, "The model has 8 layers.")),
        )
        self.assertFalse(fenced_result["all_claims_supported"])
        self.assertEqual(
            fenced_result["claims"][0]["status"], cv.CONTRADICTED
        )

        comment_claims = cv.extract_claims(
            "```python\n# The model has 12 layers (Page 1).\n"
            "def f(x):\n    return x + 1\n```"
        )
        self.assertEqual(
            [claim["text"] for claim in comment_claims],
            ["The model has 12 layers"],
        )
        comment_result = self.verify_local(
            "```python\n# The model has 12 layers (Page 1).\n"
            "def f(x):\n    return x + 1\n```",
            make_pages((1, "The model has 8 layers.")),
        )
        self.assertFalse(comment_result["all_claims_supported"])
        self.assertEqual(
            comment_result["claims"][0]["status"], cv.CONTRADICTED
        )

    def test_inline_code_and_colon_lead_ins(self) -> None:
        inline_result = self.verify_local(
            "The model uses `dropout` (Page 1).",
            make_pages((1, "The model uses dropout.")),
        )
        self.assertTrue(inline_result["all_claims_supported"])

        inline_false = self.verify_local(
            "The system uses encryption (Page 1). "
            "`The system avoids encryption.`",
            make_pages((1, "The system uses encryption.")),
        )
        self.assertFalse(inline_false["all_claims_supported"])
        self.assertEqual(
            [claim["status"] for claim in inline_false["claims"]],
            [cv.SUPPORTED, cv.CONTRADICTED],
        )

        colon_false = self.verify_local(
            "The encoder has 12 layers: it uses dropout (Page 1).",
            make_pages((1, "The encoder has 8 layers. It uses dropout.")),
        )
        self.assertFalse(colon_false["all_claims_supported"])
        self.assertEqual(
            colon_false["claims"][0]["status"], cv.CONTRADICTED
        )

        colon_true = self.verify_local(
            "The encoder has 8 layers: it uses dropout (Page 1).",
            make_pages((1, "The encoder has 8 layers. It uses dropout.")),
        )
        self.assertTrue(colon_true["all_claims_supported"])

        following = cv.extract_claims(
            "The model has the following properties:\n"
            "- It uses dropout (Page 1)."
        )
        self.assertEqual(
            [claim["text"] for claim in following],
            ["It uses dropout"],
        )
        following_result = self.verify_local(
            "The model has the following properties:\n"
            "- It uses dropout (Page 1).",
            make_pages((1, "The model uses dropout.")),
        )
        self.assertTrue(following_result["all_claims_supported"])


class TestAdversarialRoleAndMeaning(
    _AdversarialVerificationMixin,
    unittest.TestCase,
):
    def test_active_passive_equivalence_and_role_reversals(self) -> None:
        cases = [
            (
                "active claim passive evidence",
                "The encoder improves the decoder (Page 1).",
                "The decoder is improved by the encoder.",
                True,
                cv.SUPPORTED,
            ),
            (
                "passive claim active evidence",
                "The decoder is improved by the encoder (Page 1).",
                "The encoder improves the decoder.",
                True,
                cv.SUPPORTED,
            ),
            (
                "get passive equivalence",
                "The decoder gets improved by the encoder (Page 1).",
                "The encoder improves the decoder.",
                True,
                cv.SUPPORTED,
            ),
            (
                "active reversal",
                "The decoder improves the encoder (Page 1).",
                "The encoder improves the decoder.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "passive reversal",
                "The encoder is improved by the decoder (Page 1).",
                "The encoder improves the decoder.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "get passive reversal",
                "The encoder gets improved by the decoder (Page 1).",
                "The encoder improves the decoder.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "subject object swap with uses",
                "Encryption uses the system (Page 1).",
                "The system uses encryption.",
                False,
                cv.CONTRADICTED,
            ),
            (
                "passive claim evidence roles do not match",
                "The encoder is improved by the decoder (Page 1).",
                "The decoder is improved by the encoder.",
                False,
                cv.CONTRADICTED,
            ),
        ]
        for label, answer, evidence, accepted, expected_status in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertEqual(result["all_claims_supported"], accepted)
                self.assertEqual(
                    result["claims"][0]["status"], expected_status
                )

    def test_unordered_tokens_and_ambiguous_roles_fail_closed(self) -> None:
        local = self.verify_local(
            "The encoder improves the decoder (Page 1).",
            make_pages((1, "decoder encoder improve")),
        )
        self.assertFalse(local["all_claims_supported"])
        self.assertEqual(
            local["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
        )

        cases = [
            (
                "unordered evidence tokens",
                "The encoder improves the decoder (Page 1).",
                "decoder encoder improve",
            ),
            (
                "role mismatch in evidence",
                "The encoder improves the decoder (Page 1).",
                "The decoder and the encoder improve throughput.",
            ),
        ]
        for label, answer, evidence in cases:
            with self.subTest(label=label):
                result, mock_judge = self.verify_with_mocked_judge(
                    answer, make_pages((1, evidence)), evidence
                )
                self.assertEqual(mock_judge.call_count, 1)
                self.assertEqual(result["llm_calls"], 1)
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
                )
                self.assertEqual(result["claims"][0]["method"], "llm_judge")
                self.assertIn(
                    "did not cover the claim's substantive terms",
                    result["claims"][0]["reason"],
                )

    def test_antonym_substitutions_are_contradicted(self) -> None:
        cases = [
            (
                "avoid vs use",
                "The system avoids encryption (Page 1).",
                "The system uses encryption.",
            ),
            (
                "reduces vs improves",
                "The model reduces performance (Page 1).",
                "The model improves performance.",
            ),
            (
                "quick vs slow",
                "The approach is quick (Page 1).",
                "The method is slow.",
            ),
        ]
        for label, answer, evidence in cases:
            with self.subTest(label=label):
                result = self.verify_local(answer, make_pages((1, evidence)))
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.CONTRADICTED
                )
                self.assertEqual(
                    result["claims"][0]["method"], "deterministic"
                )

        mocked, mock_judge = self.verify_with_mocked_judge(
            "The model avoids encryption (Page 1).",
            make_pages((1, "The model uses encryption.")),
            "The model uses encryption.",
        )
        self.assertEqual(mock_judge.call_count, 0)
        self.assertFalse(mocked["all_claims_supported"])
        self.assertEqual(
            mocked["claims"][0]["status"], cv.CONTRADICTED
        )

    def test_high_overlap_contradictory_meaning_not_trusted_to_judge(
        self,
    ) -> None:
        answer = "The system uses modern encryption (Page 1)."
        evidence = "The system uses legacy encryption."
        result, mock_judge = self.verify_with_mocked_judge(
            answer, make_pages((1, evidence)), evidence
        )
        self.assertEqual(mock_judge.call_count, 1)
        self.assertEqual(result["llm_calls"], 1)
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(
            result["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
        )
        self.assertEqual(result["claims"][0]["method"], "llm_judge")
        self.assertIn(
            "did not cover the claim's substantive terms",
            result["claims"][0]["reason"],
        )

        local = self.verify_local(
            "The model uses dropout (Page 1).",
            make_pages((1, "The model avoids dropout.")),
        )
        self.assertFalse(local["all_claims_supported"])
        self.assertEqual(
            local["claims"][0]["status"], cv.CONTRADICTED
        )

    def test_partial_support_is_rejected(self) -> None:
        local = self.verify_local(
            "The model has 12 layers and supports attention (Page 1).",
            make_pages((1, "The model has 12 layers.")),
        )
        self.assertFalse(local["all_claims_supported"])
        self.assertEqual(
            [claim["status"] for claim in local["claims"]],
            [cv.SUPPORTED, cv.UNSUPPORTED],
        )

        supported = self.verify_local(
            "The model has 12 layers and uses dropout (Page 1).",
            make_pages((1, "The model has 12 layers and uses dropout.")),
        )
        self.assertTrue(supported["all_claims_supported"])

        answer = "The network processes audio and video (Page 1)."
        for evidence in [
            "The network processes images.",
            "The network processes audio.",
        ]:
            with self.subTest(evidence=evidence):
                result, mock_judge = self.verify_with_mocked_judge(
                    answer, make_pages((1, evidence)), evidence
                )
                self.assertEqual(mock_judge.call_count, 1)
                self.assertFalse(result["all_claims_supported"])
                self.assertEqual(
                    result["claims"][0]["status"], cv.INSUFFICIENT_EVIDENCE
                )
                self.assertIn(
                    "did not cover the claim's substantive terms",
                    result["claims"][0]["reason"],
                )


class TestAdversarialMathProseScope(
    _AdversarialVerificationMixin,
    unittest.TestCase,
):
    def test_descriptive_math_prose_is_not_grounded_in_unrelated_pages(
        self,
    ) -> None:
        answer = "The accuracy of the kernel method scales as O(n^2) (Page 1)."
        pages = make_pages(
            (1, "The training cost is O(n^2)."),
            (2, "The accuracy of the kernel method is high."),
        )
        result = self.verify_local(answer, pages)
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.UNSUPPORTED)

        keyword_pages = make_pages(
            (1, "The training cost is O(n^2)."),
            (
                2,
                "The accuracy of the kernel method is high. "
                "The complexity is discussed.",
            ),
        )
        keyword_result = self.verify_local(answer, keyword_pages)
        self.assertFalse(keyword_result["all_claims_supported"])
        self.assertEqual(
            keyword_result["claims"][0]["status"], cv.UNSUPPORTED
        )

    def test_descriptive_math_prose_is_supported_on_cited_page(self) -> None:
        answer = "The accuracy of the kernel method scales as O(n^2) (Page 2)."
        pages = make_pages(
            (1, "The training cost is O(n^2)."),
            (
                2,
                "The accuracy of the kernel method is high. "
                "The cost is O(n^2).",
            ),
        )
        result = self.verify_local(answer, pages)
        self.assertTrue(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)
        self.assertEqual(result["claims"][0]["evidence_page"], 2)

    def test_descriptive_math_prose_is_not_taken_from_a_different_formula(
        self,
    ) -> None:
        answer = "The accuracy of the kernel method scales as O(n^2) (Page 1)."
        pages = make_pages(
            (1, "The training cost is O(n^2)."),
            (
                2,
                "The accuracy of the kernel method is high. "
                "The memory formula is O(m).",
            ),
        )
        result = self.verify_local(answer, pages)
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.UNSUPPORTED)
        self.assertEqual(result["llm_calls"], 0)

    def test_formula_context_without_a_competing_expression_still_supports(
        self,
    ) -> None:
        answer = "Self-attention costs O(n^2 · d) (Page 6)."
        pages = make_pages(
            (4, "Scaled dot-product attention formula and scaling rationale."),
            (6, "Three desiderata intro and table O(n2 · d)."),
        )
        result = self.verify_local(answer, pages)
        self.assertTrue(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)


if __name__ == "__main__":
    unittest.main()
