import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(BACKEND_DIR))

from evaluation.run_answer_quality_evaluation import (  # noqa: E402
    QUALITY_SCORE_MAP,
    _is_successful,
    construct_context,
    run_answer_quality_evaluation,
    validate_persistent_document,
    validate_evaluation_mode_provider,
    write_preflight_artifacts,
)
from google.genai import errors  # noqa: E402


CASE = {
    "id": 901,
    "question": "What does the supplied text say about self-attention?",
    "expected_answer": "Self-attention relates positions in a sequence.",
    "expected_pages": [3],
    "topic": "Self-attention",
}

GOOD_JUDGE = {
    "scores": {
        "correctness": 4,
        "relevance": 4,
        "faithfulness": 5,
        "citation_accuracy": 4,
        "completeness": 4,
        "evidence_handling": 5,
    },
    "explanations": {
        "correctness": "Consistent with the excerpt.",
        "relevance": "Addresses the question.",
        "faithfulness": "Supported by the excerpt.",
        "citation_accuracy": "Cites a retrieved page.",
        "completeness": "Covers the requested point.",
        "evidence_handling": "Does not overstate the evidence.",
    },
    "supporting_evidence": ["Page 3: Self-attention relates positions."],
    "overall_assessment": "The answer is supported.",
    "unsupported_claims": [],
    "evaluation_error": None,
    "response_diagnostics": {},
}

VALID_RETRIEVAL_VALIDATION = {
    "status": "passed",
    "all_chunks_valid": True,
    "valid_chunk_count": 1,
    "invalid_chunk_count": 0,
    "invalid_chunks": [],
}

VALID_CITATION_VALIDATION = {
    "status": "passed",
    "cited_pages": [3],
    "invalid_citations": [],
    "has_citations": True,
    "available_pages": [3],
    "missing_from_context": [],
    "evidence_by_page": {
        3: ["Self-attention relates positions."],
    },
    "all_citations_have_evidence": True,
}


class TestAnswerQualityEvaluation(unittest.TestCase):
    class IndexCollection:
        def __init__(self, *, document_id="verified-document", count=2, size=384):
            self.records = {
                "ids": [f"chunk-{index}" for index in range(count)],
                "metadatas": [
                    {
                        "document_id": document_id,
                        "chunk_size": 1000,
                        "chunk_overlap": 200,
                    }
                    for _ in range(count)
                ],
                "embeddings": [[0.0] * size for _ in range(count)],
            }

        def get(self, **kwargs):
            self.get_arguments = kwargs
            return self.records

    def run_one(
        self,
        *,
        answer="Self-attention relates positions (Page 3).",
        judge=None,
        chunks=None,
        retrieve=None,
    ):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        calls = {"answer": 0, "judge": 0, "retrieve": 0}

        def retrieve_fn(**kwargs):
            calls["retrieve"] += 1
            if retrieve:
                return retrieve(**kwargs)
            return chunks if chunks is not None else [
                {"page": 3, "text": "Self-attention relates positions."}
            ]

        def answer_fn(**_kwargs):
            calls["answer"] += 1
            if isinstance(answer, Exception):
                raise answer
            return answer

        def judge_fn(**_kwargs):
            calls["judge"] += 1
            return judge if judge is not None else GOOD_JUDGE

        report = run_answer_quality_evaluation(
            "test-document",
            retrieve_fn=retrieve_fn,
            answer_fn=answer_fn,
            judge_fn=judge_fn,
            cases=[CASE],
            results_path=root / "results.json",
            report_path=root / "report.md",
            evaluation_mode="mocked_test",
        )
        return report, calls, root

    def test_valid_answer_with_citation_scores_all_requested_dimensions(self):
        report, calls, root = self.run_one()
        result = report["results"][0]
        saved = json.loads(
            (root / "results.json").read_text(encoding="utf-8")
        )

        self.assertEqual(result["status"], "successful")
        self.assertNotIn("error_diagnostics", result)
        self.assertEqual(set(result["quality_scores"]), set(QUALITY_SCORE_MAP))
        self.assertEqual(result["retrieved_source_pages"], [3])
        self.assertEqual(result["overall_answer_quality_score"], 4.4)
        self.assertEqual(report["overall_answer_quality_score"], 4.4)
        self.assertEqual(calls, {"answer": 1, "judge": 1, "retrieve": 1})
        self.assertTrue(result["retrieval_validation"]["all_chunks_valid"])
        self.assertEqual(result["citation_validation"]["cited_pages"], [3])
        self.assertTrue(
            result["citation_validation"]["all_citations_have_evidence"]
        )
        self.assertEqual(
            saved["results"][0]["citation_validation"],
            json.loads(json.dumps(result["citation_validation"])),
        )
        self.assertEqual(
            saved["results"][0]["retrieval_validation"],
            result["retrieval_validation"],
        )

    def test_multiple_pages_are_formatted_into_judge_context(self):
        contexts = []

        def judge_fn(**kwargs):
            contexts.append(kwargs)
            return GOOD_JUDGE

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Queries and keys."},
                    {"page": 4, "text": "Values and attention weights."},
                ],
                answer_fn=lambda **_: "It uses them (Page 3; Page 4).",
                judge_fn=judge_fn,
                cases=[CASE],
                results_path=path / "results.json",
                report_path=path / "report.md",
                evaluation_mode="mocked_test",
            )

        self.assertEqual(report["results"][0]["retrieved_source_pages"], [3, 4])
        self.assertEqual(
            contexts[0]["question"],
            CASE["question"],
        )
        self.assertEqual(
            contexts[0]["generated_answer"],
            "It uses them (Page 3; Page 4).",
        )
        self.assertIn("Page 3:", contexts[0]["document_context"])
        self.assertIn("Page 4:", contexts[0]["document_context"])

    def test_insufficient_but_nonempty_evidence_can_be_judged(self):
        captured = {}
        abstention = (
            "I could not find the answer in the supplied excerpts (Page 8)."
        )

        def judge_fn(**kwargs):
            captured.update(kwargs)
            result = dict(GOOD_JUDGE)
            result["scores"] = dict(GOOD_JUDGE["scores"])
            result["scores"]["correctness"] = 2
            result["scores"]["faithfulness"] = 5
            result["scores"]["evidence_handling"] = 5
            return result

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 8, "text": "An unrelated training detail."}
                ],
                answer_fn=lambda **_: abstention,
                judge_fn=judge_fn,
                cases=[CASE],
                results_path=root / "results.json",
                report_path=root / "report.md",
                evaluation_mode="mocked_test",
            )
        self.assertEqual(report["results"][0]["status"], "successful")
        self.assertEqual(report["results"][0]["quality_scores"]["evidence_handling"], 5)
        self.assertIn("Page 8:", captured["document_context"])

    def test_no_citation_fails_deterministic_validation_before_judge(self):
        report, calls, _ = self.run_one(
            answer="Self-attention relates positions.",
        )
        result = report["results"][0]

        self.assertEqual(result["status"], "failed")
        self.assertEqual(
            result["evaluation_error"],
            "Deterministic citation validation failed.",
        )
        self.assertEqual(result["citation_validation"]["cited_pages"], [])
        self.assertFalse(
            result["citation_validation"]["all_citations_have_evidence"]
        )
        self.assertIsNone(result["quality_scores"])
        self.assertEqual(calls["judge"], 0)
        self.assertEqual(
            result["retrieval_validation"]["status"],
            "passed",
        )
        self.assertEqual(
            result["citation_validation"]["status"],
            "failed",
        )

    def test_retrieval_exception_has_explicit_not_performed_states(self):
        report, calls, _ = self.run_one(
            retrieve=lambda **_: (_ for _ in ()).throw(
                RuntimeError("retrieval unavailable")
            )
        )
        result = report["results"][0]

        self.assertEqual(result["status"], "failed")
        self.assertEqual(
            result["evaluation_error"],
            "Retrieval failure: RuntimeError",
        )
        self.assertEqual(
            result["retrieval_validation"]["status"],
            "not_performed",
        )
        self.assertIn(
            "Retrieval raised",
            result["retrieval_validation"]["reason"],
        )
        self.assertEqual(
            result["citation_validation"]["status"],
            "not_performed",
        )
        self.assertEqual(calls["answer"], 0)
        self.assertEqual(calls["judge"], 0)

    def test_malformed_citation_fails_before_judge(self):
        report, calls, _ = self.run_one(
            answer="Self-attention relates positions (Page 3.5).",
        )
        result = report["results"][0]

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["citation_validation"]["cited_pages"], [])
        self.assertEqual(
            result["citation_validation"]["invalid_citations"],
            ["3.5"],
        )
        self.assertFalse(
            result["citation_validation"]["all_citations_have_evidence"]
        )
        self.assertEqual(calls["judge"], 0)

    def test_cited_page_absent_from_chunks_fails_before_judge(self):
        report, calls, _ = self.run_one(
            answer="Self-attention relates positions (Page 99).",
        )
        result = report["results"][0]

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["citation_validation"]["cited_pages"], [99])
        self.assertEqual(
            result["citation_validation"]["missing_from_context"],
            [99],
        )
        self.assertFalse(
            result["citation_validation"]["all_citations_have_evidence"]
        )
        self.assertEqual(calls["judge"], 0)

    def test_mixed_valid_and_malformed_citations_fail_before_judge(self):
        report, calls, _ = self.run_one(
            answer="Supported (Page 3). Unavailable (page unavailable).",
        )
        result = report["results"][0]

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["citation_validation"]["cited_pages"], [3])
        self.assertEqual(
            result["citation_validation"]["invalid_citations"],
            ["unavailable"],
        )
        self.assertFalse(
            result["citation_validation"]["all_citations_have_evidence"]
        )
        self.assertEqual(calls["judge"], 0)

    def test_invalid_chunk_metadata_fails_before_answer_and_judge(self):
        cases = (
            (
                [{"text": "Evidence."}],
                "Missing page metadata.",
            ),
            (
                [{"page": None, "text": "Evidence."}],
                "Missing page metadata.",
            ),
            (
                [{"page": "3", "text": "Evidence."}],
                "Page must be a positive integer.",
            ),
            (
                [{"page": 0, "text": "Evidence."}],
                "Page must be a positive integer.",
            ),
            (
                [{"page": -1, "text": "Evidence."}],
                "Page must be a positive integer.",
            ),
            (
                [{"page": 3}],
                "Missing text.",
            ),
            (
                [{"page": 3, "text": " \t\n "}],
                "Text is empty or whitespace-only.",
            ),
        )

        for chunks, expected_issue in cases:
            with self.subTest(chunks=chunks):
                report, calls, _ = self.run_one(chunks=chunks)
                result = report["results"][0]

                self.assertEqual(result["status"], "failed")
                self.assertEqual(
                    result["evaluation_error"],
                    "Retrieved chunk validation failed.",
                )
                self.assertEqual(
                    result["citation_validation"]["status"],
                    "not_performed",
                )
                self.assertFalse(
                    result["retrieval_validation"]["all_chunks_valid"]
                )
                self.assertIn(
                    expected_issue,
                    result["retrieval_validation"]["invalid_chunks"][0]["issues"],
                )
                self.assertEqual(calls["answer"], 0)
                self.assertEqual(calls["judge"], 0)

    def test_empty_model_answer_is_failed_and_not_scored(self):
        report, calls, _ = self.run_one(answer="")
        result = report["results"][0]

        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["quality_scores"])
        self.assertEqual(report["average_scores"]["correctness"], None)
        self.assertEqual(calls["judge"], 0)

    def test_generator_empty_fallback_is_failed_not_scored(self):
        report, calls, _ = self.run_one(answer="No answer was generated.")
        self.assertEqual(report["failed_evaluations"], 1)
        self.assertIsNone(report["results"][0]["quality_scores"])
        self.assertEqual(calls["judge"], 0)

    def test_generation_api_exception_is_failed_without_scores(self):
        report, calls, _ = self.run_one(answer=RuntimeError("service unavailable"))
        self.assertEqual(report["results"][0]["status"], "failed")
        self.assertIn("RuntimeError", report["results"][0]["evaluation_error"])
        self.assertIsNone(report["results"][0]["quality_scores"])
        self.assertEqual(calls["judge"], 0)

    def test_http_429_is_terminal_and_leaves_later_questions_pending(self):
        class RateLimitError(Exception):
            status_code = 429

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [
                CASE,
                {**CASE, "id": 902, "question": "A second test question?"},
            ]
            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=lambda **_: (_ for _ in ()).throw(RateLimitError()),
                judge_fn=lambda **_: self.fail("Judge must not be called"),
                cases=cases,
                results_path=root / "results.json",
                report_path=root / "report.md",
                evaluation_mode="mocked_test",
            )

        self.assertTrue(report["stopped_early"])
        self.assertEqual(report["results"][0]["status"], "failed")
        self.assertEqual(report["results"][1]["status"], "pending")
        self.assertEqual(report["failed_evaluations"], 1)
        self.assertEqual(report["pending_evaluations"], 1)
        self.assertIsNone(report["results"][0]["quality_scores"])
        self.assertEqual(
            report["results"][0]["error_diagnostics"]["http_status"],
            429,
        )
        self.assertEqual(
            report["results"][0]["error_diagnostics"]["retry_policy"],
            "terminal_no_retry",
        )

    def test_answer_generation_api_error_persists_safe_diagnostics(self):
        error = errors.ClientError(
            401,
            {
                "error": {
                    "status": "UNAUTHENTICATED",
                    "message": "api_key=AIzaSecret123",
                }
            },
            SimpleNamespace(
                status_code=401,
                headers={"authorization": "Bearer secret-token"},
            ),
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=lambda **_: (_ for _ in ()).throw(error),
                judge_fn=lambda **_: self.fail("Judge must not be called"),
                cases=[CASE],
                results_path=root / "results.json",
                report_path=root / "report.md",
                evaluation_mode="mocked_test",
            )

            serialized = (root / "results.json").read_text(encoding="utf-8")
            saved = __import__("json").loads(serialized)

        diagnostics = report["results"][0]["error_diagnostics"]
        self.assertEqual(diagnostics["exception_type"], "ClientError")
        self.assertEqual(diagnostics["http_status"], 401)
        self.assertEqual(diagnostics["status"], "UNAUTHENTICATED")
        self.assertNotIn("AIzaSecret123", repr(diagnostics))
        self.assertNotIn("secret-token", repr(diagnostics))
        self.assertNotIn("AIzaSecret123", serialized)
        self.assertNotIn("secret-token", serialized)
        self.assertIsNone(report["results"][0]["quality_scores"])
        self.assertEqual(
            saved["results"][0]["error_diagnostics"],
            diagnostics,
        )

    def test_failed_api_error_checkpoint_is_resumable(self):
        error = errors.ClientError(
            401,
            {
                "error": {
                    "status": "UNAUTHENTICATED",
                    "message": "Authentication failed.",
                }
            },
            SimpleNamespace(status_code=401, headers={}),
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.json"
            report_path = root / "report.md"
            run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=lambda **_: (_ for _ in ()).throw(error),
                judge_fn=lambda **_: self.fail("Judge must not be called"),
                cases=[CASE],
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )

            calls = []

            def answer(**_kwargs):
                calls.append("answer")
                return "Supported answer (Page 3)."

            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=answer,
                judge_fn=lambda **_: GOOD_JUDGE,
                cases=[CASE],
                resume=True,
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )

        self.assertEqual(calls, ["answer"])
        self.assertEqual(report["successful_evaluations"], 1)
        self.assertEqual(report["failed_evaluations"], 0)

    def test_live_gemini_mode_accepts_gemini_provider(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "gemini"}):
            provider = validate_evaluation_mode_provider("live_gemini")
        self.assertEqual(provider, "gemini")

    def test_live_gemini_mode_rejects_unsupported_provider(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "unsupported"}):
            with self.assertRaisesRegex(
                ValueError,
                "LLM_PROVIDER must be one of",
            ):
                validate_evaluation_mode_provider("live_gemini")

    def test_unsupported_live_mode_is_rejected(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "gemini"}):
            with self.assertRaisesRegex(
                ValueError,
                "Unsupported live evaluation mode",
            ):
                validate_evaluation_mode_provider("live_unknown")

    def test_offline_mode_does_not_require_provider_consistency(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "gemini"}):
            provider = validate_evaluation_mode_provider("mocked_test")
        self.assertIsNone(provider)

    def test_live_mode_mismatch_fails_before_index_validation(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "unsupported"}):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with self.assertRaisesRegex(
                    ValueError,
                    "LLM_PROVIDER must be one of",
                ):
                    run_answer_quality_evaluation(
                        "test-document",
                        retrieve_fn=lambda **_: self.fail(
                            "Retrieval must not be called"
                        ),
                        answer_fn=lambda **_: self.fail(
                            "Answer generation must not be called"
                        ),
                        cases=[CASE],
                        results_path=root / "results.json",
                        report_path=root / "report.md",
                        evaluation_mode="live_gemini",
                        index_validator=lambda _: self.fail(
                            "Index validation must not be called"
                        ),
                    )

    def test_unsupported_live_mode_fails_before_index_validation(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "gemini"}):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with self.assertRaisesRegex(
                    ValueError,
                    "Unsupported live evaluation mode",
                ):
                    run_answer_quality_evaluation(
                        "test-document",
                        retrieve_fn=lambda **_: self.fail(
                            "Retrieval must not be called"
                        ),
                        answer_fn=lambda **_: self.fail(
                            "Answer generation must not be called"
                        ),
                        cases=[CASE],
                        results_path=root / "results.json",
                        report_path=root / "report.md",
                        evaluation_mode="live_unknown",
                        index_validator=lambda _: self.fail(
                            "Index validation must not be called"
                        ),
                    )

    def test_incomplete_judge_output_is_failed_not_scored(self):
        incomplete = {"scores": {"correctness": 5}, "evaluation_error": None}
        report, calls, _ = self.run_one(judge=incomplete)
        result = report["results"][0]

        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["quality_scores"])
        self.assertEqual(report["successful_evaluations"], 0)
        self.assertEqual(report["failure_rate"], 1.0)
        self.assertEqual(calls["judge"], 1)
        self.assertTrue(
            result["citation_validation"]["all_citations_have_evidence"]
        )
        self.assertIsNone(result["quality_scores"])
        self.assertEqual(
            result["retrieval_validation"]["status"],
            "passed",
        )
        self.assertEqual(
            result["citation_validation"]["status"],
            "passed",
        )

    def test_failed_results_do_not_affect_successful_score_averages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [
                CASE,
                {**CASE, "id": 902, "question": "A second test question?"},
            ]
            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=lambda **kwargs: (
                    "No answer was generated."
                    if kwargs["question"] == CASE["question"]
                    else "Supported answer (Page 3)."
                ),
                judge_fn=lambda **_: GOOD_JUDGE,
                cases=cases,
                results_path=root / "results.json",
                report_path=root / "report.md",
                evaluation_mode="mocked_test",
            )

        self.assertEqual(report["successful_evaluations"], 1)
        self.assertEqual(report["failed_evaluations"], 1)
        self.assertEqual(report["failure_rate"], 0.5)
        self.assertEqual(report["average_scores"]["correctness"], 4.0)

    def test_resume_skips_successful_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.json"
            report_path = root / "report.md"
            first = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=lambda **_: "Supported answer (Page 3).",
                judge_fn=lambda **_: GOOD_JUDGE,
                cases=[CASE],
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )
            second = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: self.fail("Successful case retrieved again"),
                answer_fn=lambda **_: self.fail("Successful case regenerated"),
                judge_fn=lambda **_: self.fail("Successful case re-judged"),
                cases=[CASE],
                resume=True,
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )

        self.assertEqual(first["successful_evaluations"], 1)
        self.assertEqual(second["successful_evaluations"], 1)

    def test_legacy_successful_checkpoint_is_reevaluated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.json"
            report_path = root / "report.md"
            legacy = {
                "document_id": "test-document",
                "dataset": {"sha256": "injected-test-cases"},
                "evaluation_mode": "mocked_test",
                "results": [{
                    **CASE,
                    "generated_answer": "Legacy answer (Page 3).",
                    "retrieved_source_pages": [3],
                    "judge": GOOD_JUDGE,
                    "quality_scores": {
                        dimension: 4
                        for dimension in QUALITY_SCORE_MAP
                    },
                    "evaluation_error": None,
                    "status": "successful",
                }],
            }
            results_path.write_text(
                json.dumps(legacy),
                encoding="utf-8",
            )
            calls = []

            def answer(**_kwargs):
                calls.append("answer")
                return "Supported answer (Page 3)."

            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=answer,
                judge_fn=lambda **_: GOOD_JUDGE,
                cases=[CASE],
                resume=True,
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )

        self.assertEqual(calls, ["answer"])
        self.assertEqual(report["successful_evaluations"], 1)
        self.assertEqual(
            report["results"][0]["citation_validation"]["status"],
            "passed",
        )

    def test_validated_successful_checkpoint_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.json"
            report_path = root / "report.md"
            checkpoint = {
                "document_id": "test-document",
                "dataset": {"sha256": "injected-test-cases"},
                "evaluation_mode": "mocked_test",
                "results": [{
                    **CASE,
                    "generated_answer": "Supported answer (Page 3).",
                    "retrieved_source_pages": [3],
                    "retrieval_validation": VALID_RETRIEVAL_VALIDATION,
                    "citation_validation": VALID_CITATION_VALIDATION,
                    "judge": GOOD_JUDGE,
                    "quality_scores": {
                        dimension: 4
                        for dimension in QUALITY_SCORE_MAP
                    },
                    "evaluation_error": None,
                    "status": "successful",
                }],
            }
            results_path.write_text(json.dumps(checkpoint), encoding="utf-8")

            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: self.fail("Retrieval must not run"),
                answer_fn=lambda **_: self.fail("Answer generation must not run"),
                judge_fn=lambda **_: self.fail("Judge must not run"),
                cases=[CASE],
                resume=True,
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )

        self.assertEqual(report["successful_evaluations"], 1)

    def test_success_predicate_requires_valid_evidence_page_keys(self):
        base_validation = dict(VALID_CITATION_VALIDATION)
        base_validation["evidence_by_page"] = {
            3: ["Self-attention relates positions."],
        }
        base_result = {
            "status": "successful",
            "retrieval_validation": dict(VALID_RETRIEVAL_VALIDATION),
            "citation_validation": base_validation,
            "quality_scores": {
                dimension: 4
                for dimension in QUALITY_SCORE_MAP
            },
        }
        cases = (
            ({3: ["Evidence."]}, True),
            ({"3": ["Evidence."]}, True),
            ({3: ["Evidence."], "4": ["Evidence."]}, False),
            ({3: ["Evidence."], "bad": ["Evidence."]}, False),
            ({"03": ["Evidence."]}, False),
            ({"003": ["Evidence."]}, False),
            ({3: ["Evidence."], "": ["Evidence."]}, False),
            ({3: ["Evidence."], 0: ["Evidence."]}, False),
            ({3: ["Evidence."], "0": ["Evidence."]}, False),
            ({3: ["Evidence."], -1: ["Evidence."]}, False),
            ({3: ["Evidence."], "-1": ["Evidence."]}, False),
            ({3: ["Evidence."], 3.5: ["Evidence."]}, False),
            ({3: ["Evidence."], "3.5": ["Evidence."]}, False),
            ({3: ["Evidence."], None: ["Evidence."]}, False),
            ({3: ["Evidence."], True: ["Evidence."]}, False),
            ({3: ["Evidence."], False: ["Evidence."]}, False),
            ({}, False),
            ({4: ["Evidence."]}, False),
            ({3: []}, False),
            ({3: [" \t\n "]}, False),
        )

        for evidence_by_page, expected in cases:
            with self.subTest(evidence_by_page=evidence_by_page):
                result = dict(base_result)
                result["citation_validation"] = {
                    **base_validation,
                    "evidence_by_page": evidence_by_page,
                }
                self.assertEqual(_is_successful(result), expected)

    def test_success_predicate_rejects_duplicate_page_identifiers(self):
        cases = (
            ([3, 3], [3], {3: ["Evidence."]}),
            ([3], [3, 3], {3: ["Evidence."]}),
            ([3], [3], {3: ["Evidence."], "3": ["Evidence."]}),
        )

        for cited_pages, available_pages, evidence_by_page in cases:
            with self.subTest(
                cited_pages=cited_pages,
                available_pages=available_pages,
                evidence_by_page=evidence_by_page,
            ):
                result = {
                    "status": "successful",
                    "retrieval_validation": dict(
                        VALID_RETRIEVAL_VALIDATION
                    ),
                    "citation_validation": {
                        **VALID_CITATION_VALIDATION,
                        "cited_pages": cited_pages,
                        "available_pages": available_pages,
                        "evidence_by_page": evidence_by_page,
                    },
                    "quality_scores": {
                        dimension: 4
                        for dimension in QUALITY_SCORE_MAP
                    },
                }
                self.assertFalse(_is_successful(result))

    def test_success_predicate_requires_mutually_consistent_page_sets(self):
        cases = (
            ([3], [4], {3: ["Evidence."]}),
            ([3], [3], {4: ["Evidence."]}),
            ([3], [3, 4], {3: ["Evidence."]}),
            ([3, 4], [3, 4], {3: ["Evidence."]}),
        )

        for cited_pages, available_pages, evidence_by_page in cases:
            with self.subTest(
                cited_pages=cited_pages,
                available_pages=available_pages,
                evidence_by_page=evidence_by_page,
            ):
                result = {
                    "status": "successful",
                    "retrieval_validation": dict(
                        VALID_RETRIEVAL_VALIDATION
                    ),
                    "citation_validation": {
                        **VALID_CITATION_VALIDATION,
                        "cited_pages": cited_pages,
                        "available_pages": available_pages,
                        "evidence_by_page": evidence_by_page,
                    },
                    "quality_scores": {
                        dimension: 4
                        for dimension in QUALITY_SCORE_MAP
                    },
                }
                self.assertFalse(_is_successful(result))

    def test_success_predicate_requires_complete_evidence_fields(self):
        required_fields = (
            "cited_pages",
            "invalid_citations",
            "has_citations",
            "available_pages",
            "missing_from_context",
            "evidence_by_page",
            "all_citations_have_evidence",
        )
        for field in required_fields:
            with self.subTest(field=field):
                validation = dict(VALID_CITATION_VALIDATION)
                validation.pop(field)
                result = {
                    "status": "successful",
                    "retrieval_validation": dict(
                        VALID_RETRIEVAL_VALIDATION
                    ),
                    "citation_validation": validation,
                    "quality_scores": {
                        dimension: 4
                        for dimension in QUALITY_SCORE_MAP
                    },
                }
                self.assertFalse(_is_successful(result))

    def test_successful_checkpoint_missing_citation_validation_is_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.json"
            report_path = root / "report.md"
            checkpoint = {
                "document_id": "test-document",
                "dataset": {"sha256": "injected-test-cases"},
                "evaluation_mode": "mocked_test",
                "results": [{
                    **CASE,
                    "generated_answer": "Old answer (Page 3).",
                    "retrieved_source_pages": [3],
                    "retrieval_validation": VALID_RETRIEVAL_VALIDATION,
                    "judge": GOOD_JUDGE,
                    "quality_scores": {
                        dimension: 4
                        for dimension in QUALITY_SCORE_MAP
                    },
                    "evaluation_error": None,
                    "status": "successful",
                }],
            }
            results_path.write_text(json.dumps(checkpoint), encoding="utf-8")
            calls = []

            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=lambda **_: calls.append("answer") or (
                    "Supported answer (Page 3)."
                ),
                judge_fn=lambda **_: GOOD_JUDGE,
                cases=[CASE],
                resume=True,
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )

        self.assertEqual(calls, ["answer"])
        self.assertEqual(report["successful_evaluations"], 1)

    def test_successful_checkpoint_with_failed_validation_is_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.json"
            report_path = root / "report.md"
            failed_citation = {
                **VALID_CITATION_VALIDATION,
                "status": "failed",
                "all_citations_have_evidence": False,
            }
            checkpoint = {
                "document_id": "test-document",
                "dataset": {"sha256": "injected-test-cases"},
                "evaluation_mode": "mocked_test",
                "results": [{
                    **CASE,
                    "generated_answer": "Old answer.",
                    "retrieved_source_pages": [3],
                    "retrieval_validation": VALID_RETRIEVAL_VALIDATION,
                    "citation_validation": failed_citation,
                    "judge": GOOD_JUDGE,
                    "quality_scores": {
                        dimension: 4
                        for dimension in QUALITY_SCORE_MAP
                    },
                    "evaluation_error": None,
                    "status": "successful",
                }],
            }
            results_path.write_text(json.dumps(checkpoint), encoding="utf-8")
            calls = []

            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=lambda **_: calls.append("answer") or (
                    "Supported answer (Page 3)."
                ),
                judge_fn=lambda **_: GOOD_JUDGE,
                cases=[CASE],
                resume=True,
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )

        self.assertEqual(calls, ["answer"])
        self.assertEqual(report["successful_evaluations"], 1)

    def test_resume_retries_failed_citation_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.json"
            report_path = root / "report.md"
            first = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=lambda **_: "No citation.",
                judge_fn=lambda **_: self.fail("Judge must not be called"),
                cases=[CASE],
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )
            calls = []

            def answer(**_kwargs):
                calls.append("answer")
                return "Supported answer (Page 3)."

            second = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: [
                    {"page": 3, "text": "Self-attention relates positions."}
                ],
                answer_fn=answer,
                judge_fn=lambda **_: GOOD_JUDGE,
                cases=[CASE],
                resume=True,
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )

        self.assertEqual(first["failed_evaluations"], 1)
        self.assertEqual(calls, ["answer"])
        self.assertEqual(second["successful_evaluations"], 1)

    def test_retry_does_not_retain_stale_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.json"
            report_path = root / "report.md"
            checkpoint = {
                "document_id": "test-document",
                "dataset": {"sha256": "injected-test-cases"},
                "evaluation_mode": "mocked_test",
                "results": [{
                    **CASE,
                    "generated_answer": "Stale answer (Page 99).",
                    "retrieved_source_pages": [99],
                    "retrieval_validation": VALID_RETRIEVAL_VALIDATION,
                    "citation_validation": VALID_CITATION_VALIDATION,
                    "judge": GOOD_JUDGE,
                    "quality_scores": {
                        dimension: 5
                        for dimension in QUALITY_SCORE_MAP
                    },
                    "evaluation_error": "Stale failure",
                    "status": "failed",
                }],
            }
            results_path.write_text(json.dumps(checkpoint), encoding="utf-8")

            report = run_answer_quality_evaluation(
                "test-document",
                retrieve_fn=lambda **_: (_ for _ in ()).throw(
                    RuntimeError("retrieval unavailable")
                ),
                answer_fn=lambda **_: self.fail("Answer must not run"),
                judge_fn=lambda **_: self.fail("Judge must not run"),
                cases=[CASE],
                resume=True,
                results_path=results_path,
                report_path=report_path,
                evaluation_mode="mocked_test",
            )
            saved = json.loads(
                results_path.read_text(encoding="utf-8")
            )

        result = report["results"][0]
        self.assertEqual(result["generated_answer"], None)
        self.assertEqual(result["retrieved_source_pages"], [])
        self.assertIsNone(result["quality_scores"])
        self.assertEqual(result["judge"], {})
        self.assertEqual(
            result["retrieval_validation"]["status"],
            "not_performed",
        )
        self.assertEqual(
            result["citation_validation"]["status"],
            "not_performed",
        )
        self.assertEqual(saved["results"][0], result)

    def test_preflight_writes_pending_report_without_score_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch(
                "evaluation.run_answer_quality_evaluation.evaluate_with_judge",
                side_effect=AssertionError("Preflight must not call the judge"),
            ):
                report = write_preflight_artifacts(
                    results_path=root / "preflight.json",
                    report_path=root / "preflight.md",
                )
            saved = json.loads((root / "preflight.json").read_text(encoding="utf-8"))
            markdown = (root / "preflight.md").read_text(encoding="utf-8")

        self.assertEqual(report["status"], "not_run")
        self.assertIsNone(report["document_id"])
        self.assertEqual(report["dataset"]["question_count"], 30)
        self.assertEqual(report["evaluated_questions"], 0)
        self.assertEqual(report["pending_evaluations"], 30)
        self.assertIsNone(report["failure_rate"])
        self.assertTrue(all(
            score is None for score in report["average_scores"].values()
        ))
        self.assertEqual(saved["evaluation_mode"], "preflight_only")
        self.assertIn("No model-quality scores were generated", markdown)
        self.assertEqual(
            saved["results"][0]["retrieval_validation"]["status"],
            "not_performed",
        )
        self.assertEqual(
            saved["results"][0]["citation_validation"]["status"],
            "not_performed",
        )

    def test_persistent_index_guard_accepts_valid_metadata_and_embeddings(self):
        collection = self.IndexCollection()
        result = validate_persistent_document(
            "verified-document",
            collection=collection,
        )

        self.assertEqual(result["chunk_count"], 2)
        self.assertEqual(result["embedding_dimension"], 384)
        self.assertEqual(
            collection.get_arguments["where"],
            {"document_id": "verified-document"},
        )
        self.assertIn("embeddings", collection.get_arguments["include"])

    def test_persistent_index_guard_rejects_missing_document(self):
        collection = self.IndexCollection()
        collection.records = {"ids": [], "metadatas": [], "embeddings": []}

        with self.assertRaisesRegex(ValueError, "No persistent chunks"):
            validate_persistent_document("missing-document", collection)

    def test_persistent_index_guard_rejects_missing_or_inconsistent_chunk_size(self):
        for value in (None, 4000, 1000.0, True):
            with self.subTest(value=value):
                collection = self.IndexCollection()
                collection.records["metadatas"][0]["chunk_size"] = value
                with self.assertRaisesRegex(ValueError, "chunk_size=1000"):
                    validate_persistent_document(
                        "verified-document",
                        collection,
                    )

    def test_persistent_index_guard_rejects_missing_or_inconsistent_overlap(self):
        for value in (None, 0, 200.0, True):
            with self.subTest(value=value):
                collection = self.IndexCollection()
                collection.records["metadatas"][0]["chunk_overlap"] = value
                with self.assertRaisesRegex(ValueError, "chunk_overlap=200"):
                    validate_persistent_document(
                        "verified-document",
                        collection,
                    )

    def test_persistent_index_guard_rejects_wrong_embedding_dimension(self):
        collection = self.IndexCollection(size=384)
        collection.records["embeddings"][1] = [0.0] * 768

        with self.assertRaisesRegex(ValueError, "dimension 384"):
            validate_persistent_document("verified-document", collection)

    def test_live_runner_validates_index_before_retrieval(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "gemini"}):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                calls = []

                def validate(document_id):
                    calls.append(("validate", document_id))
                    return {
                        "document_id": document_id,
                        "chunk_count": 52,
                        "chunk_size": 1000,
                        "chunk_overlap": 200,
                        "embedding_dimension": 384,
                    }

                def retrieve(**_kwargs):
                    calls.append(("retrieve", None))
                    return [{"page": 3, "text": "Self-attention relates positions."}]

                report = run_answer_quality_evaluation(
                    "persistent-document",
                    retrieve_fn=retrieve,
                    answer_fn=lambda **_: "Supported answer (Page 3).",
                    judge_fn=lambda **_: GOOD_JUDGE,
                    cases=[CASE],
                    results_path=root / "results.json",
                    report_path=root / "report.md",
                    evaluation_mode="live_gemini",
                    index_validator=validate,
                )

        self.assertEqual(calls[0], ("validate", "persistent-document"))
        self.assertEqual(calls[1], ("retrieve", None))
        self.assertEqual(report["validated_index"]["chunk_count"], 52)

    def test_context_format_has_page_labels(self):
        self.assertEqual(
            construct_context([
                {"page": 2, "text": "  First excerpt  "},
                {"page": 5, "text": "Second excerpt"},
            ]),
            "Page 2:\nFirst excerpt\n\nPage 5:\nSecond excerpt",
        )


if __name__ == "__main__":
    unittest.main()
