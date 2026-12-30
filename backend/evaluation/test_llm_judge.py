from types import SimpleNamespace
from pathlib import Path
import sys
import os
import json
import tempfile
import unittest
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from evaluation.llm_judge import evaluate_answer
from evaluation.llm_judge import (
    _extract_cited_pages,
    _extract_invalid_citations,
)
from evaluation.run_answer_evaluation import (
    average_scores,
    load_checkpoint,
    run_evaluation,
    save_checkpoint,
    successful_evaluation_count,
)


def mock_client(raw_content=None, error=None, responses=None):
    calls = []

    if error is not None:
        client = SimpleNamespace()
        def generate_error(**kwargs):
            calls.append(kwargs)
            raise error
        client.models = SimpleNamespace(generate_content=generate_error)
        client.calls = calls
        return client

    response_items = responses if responses is not None else [raw_content]

    client = SimpleNamespace()
    def generate_response(**kwargs):
        calls.append(kwargs)
        content = (
            response_items.pop(0)
            if len(response_items) > 1
            else response_items[0]
        )
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(
            text=content,
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP",
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text=content)]
                    ),
                )
            ],
            sdk_http_response=SimpleNamespace(status_code=200),
        )

    client.models = SimpleNamespace(generate_content=generate_response)
    client.calls = calls
    return client


VALID_RESPONSE = """{
  "scores": {
    "correctness": 5,
    "relevance": 5,
    "faithfulness": 5,
    "citation_accuracy": 4,
    "completeness": 5,
    "evidence_handling": 5
  },
  "explanations": {
    "correctness": "It matches the context.",
    "relevance": "It directly answers the question.",
    "faithfulness": "It is supported by the context.",
    "citation_accuracy": "The cited page is supplied.",
    "completeness": "It covers the requested information.",
    "evidence_handling": "It makes no unsupported claims."
  },
  "supporting_evidence": ["Page 3: The encoder uses self-attention."],
  "overall_assessment": "Strong answer.",
  "unsupported_claims": []
}"""


class MockRateLimitError(Exception):
    code = 429

    def __init__(self, retry_after=None):
        super().__init__("Too Many Requests")
        headers = {}
        if retry_after is not None:
            headers["retry-after"] = str(retry_after)
        self.response = SimpleNamespace(
            status_code=429,
            headers=headers,
        )


class TestLLMJudge(unittest.TestCase):
    def test_answer_dataset_page_mappings(self):
        dataset_path = BASE_DIR / "evaluation" / "answer_test_cases.json"
        with open(dataset_path, "r", encoding="utf-8") as file:
            cases = json.load(file)

        expected_pages = {
            1: [1],
            2: [3],
            3: [3, 4, 5],
            4: [5],
            5: [6],
        }
        self.assertEqual(len(cases), 30)
        for case in cases[:5]:
            self.assertEqual(
                case["expected_pages"],
                expected_pages[case["id"]],
            )

    def test_answer_dataset_has_unique_ids(self):
        cases = self._load_answer_dataset()
        ids = [case["id"] for case in cases]
        self.assertEqual(len(ids), len(set(ids)))

    def test_answer_dataset_has_required_nonempty_fields(self):
        required_fields = {
            "id",
            "question",
            "expected_answer",
            "expected_pages",
            "topic",
        }
        for case in self._load_answer_dataset():
            self.assertTrue(required_fields.issubset(case))
            self.assertIsInstance(case["question"], str)
            self.assertTrue(case["question"].strip())
            self.assertIsInstance(case["expected_answer"], str)
            self.assertTrue(case["expected_answer"].strip())
            self.assertIsInstance(case["topic"], str)
            self.assertTrue(case["topic"].strip())

    def test_answer_dataset_pages_and_questions_are_valid(self):
        cases = self._load_answer_dataset()
        questions = [case["question"].strip().casefold() for case in cases]
        self.assertEqual(len(questions), len(set(questions)))

        for case in cases:
            pages = case["expected_pages"]
            self.assertIsInstance(pages, list)
            self.assertTrue(pages)
            self.assertTrue(
                all(
                    isinstance(page, int)
                    and not isinstance(page, bool)
                    and 1 <= page <= 15
                    for page in pages
                )
            )

    def test_original_five_dataset_cases_are_preserved(self):
        cases = self._load_answer_dataset()
        expected_original_cases = [
            {
                "id": 1,
                "question": "What does the abstract say about the Transformer architecture?",
                "expected_answer": "The Transformer is a simple network architecture based solely on attention mechanisms, using an encoder-decoder structure without recurrence or convolutions. It achieved strong machine translation results and showed good generalization to English constituency parsing.",
                "expected_pages": [1],
                "topic": "Abstract",
            },
            {
                "id": 2,
                "question": "How are the Transformer encoder and decoder structured?",
                "expected_answer": "The encoder is a stack of six identical layers, each with multi-head self-attention and a position-wise feed-forward network. The decoder is also a stack of six identical layers and adds encoder-decoder attention between its masked self-attention and feed-forward sublayers.",
                "expected_pages": [3],
                "topic": "Encoder and decoder",
            },
            {
                "id": 3,
                "question": "How does self-attention work in the Transformer?",
                "expected_answer": "For each position, the model creates queries, keys, and values and computes scaled dot-product attention. Dot products are divided by the square root of the key dimension, passed through softmax to obtain attention weights, and then used to calculate the weighted sum of the values.",
                "expected_pages": [3, 4, 5],
                "topic": "Self-attention",
            },
            {
                "id": 4,
                "question": "What is the role of encoder-decoder attention?",
                "expected_answer": "Encoder-decoder attention lets each position in the decoder attend to all positions in the encoder output, allowing the decoder to use information from the input sequence.",
                "expected_pages": [5],
                "topic": "Encoder-decoder attention",
            },
            {
                "id": 5,
                "question": "How does positional encoding provide sequence order information?",
                "expected_answer": "Because the Transformer has no recurrence or convolution, positional encodings are added to input embeddings. Sinusoidal functions of different frequencies encode absolute and relative positions, while learned positional embeddings are also possible.",
                "expected_pages": [6],
                "topic": "Positional encoding",
            },
        ]
        self.assertEqual(cases[:5], expected_original_cases)

    def _load_answer_dataset(self):
        dataset_path = BASE_DIR / "evaluation" / "answer_test_cases.json"
        with open(dataset_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def test_q3_answer_mentions_softmax_weighted_values(self):
        dataset_path = BASE_DIR / "evaluation" / "answer_test_cases.json"
        with open(dataset_path, "r", encoding="utf-8") as file:
            cases = json.load(file)

        q3 = next(case for case in cases if case["id"] == 3)
        answer = q3["expected_answer"].lower()
        self.assertIn("softmax", answer)
        self.assertIn("weighted sum", answer)
        self.assertIn("values", answer)

    def test_atomic_checkpoint_save(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            report = save_checkpoint(
                "test-document",
                [],
                checkpoint,
                total_test_cases=5,
            )
            self.assertIsNone(report["checkpoint_save_error"])
            self.assertTrue(checkpoint.exists())
            self.assertEqual(load_checkpoint(checkpoint)["document_id"], "test-document")
            self.assertEqual(report["pending_evaluations"], 5)

    def test_atomic_checkpoint_save_failure_preserves_previous(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            original = '{"document_id": "previous-valid-checkpoint"}\n'
            checkpoint.write_text(original, encoding="utf-8")

            with patch(
                "evaluation.run_answer_evaluation.os.replace",
                side_effect=OSError("replace failed"),
            ):
                report = save_checkpoint(
                    "test-document",
                    [],
                    checkpoint,
                    total_test_cases=5,
                )

            self.assertEqual(report["checkpoint_save_error"], "OSError")
            self.assertEqual(checkpoint.read_text(encoding="utf-8"), original)
            self.assertEqual(
                list(checkpoint.parent.glob("*.tmp")),
                [],
            )

    @patch("evaluation.run_answer_evaluation.load_test_cases")
    def test_checkpoint_stops_and_saves_on_http_429(self, load_test_cases):
        load_test_cases.return_value = self._load_answer_dataset()[:5]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"

            def answer_429(**kwargs):
                raise MockRateLimitError("12")

            report = run_evaluation(
                "test-document",
                checkpoint_path=checkpoint,
                retrieve_fn=lambda **kwargs: [
                    {"page": 1, "text": "Relevant context"}
                ],
                answer_fn=answer_429,
                judge_fn=lambda **kwargs: {},
            )

            saved = load_checkpoint(checkpoint)
            self.assertTrue(report["stopped_early"])
            self.assertEqual(report["failed_evaluations"], 1)
            self.assertEqual(report["pending_evaluations"], 4)
            self.assertEqual(report["failure_rate"], 0.2)
            self.assertEqual(saved["results"][0]["id"], 1)
            self.assertEqual(
                saved["results"][0]["judge"]["response_diagnostics"]["http_status"],
                429,
            )
            self.assertEqual(saved["results"][0]["judge"]["scores"], {})

    @patch("evaluation.run_answer_evaluation.load_test_cases")
    def test_resume_skips_successful_checkpoint_results(self, load_test_cases):
        load_test_cases.return_value = self._load_answer_dataset()[:5]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            dimensions = (
                "correctness",
                "relevance",
                "faithfulness",
                "citation_accuracy",
            )
            existing = [
                {
                    "id": test_id,
                    "topic": "topic",
                    "question": "question",
                    "generated_answer": "answer",
                    "expected_answer": "expected",
                    "expected_pages": [],
                    "retrieved_source_pages": [1],
                    "judge": {
                        "scores": {
                            dimension: 5
                            for dimension in dimensions
                        },
                        "explanations": {},
                    },
                    "evaluation_error": None,
                }
                for test_id in range(1, 6)
            ]
            checkpoint.write_text(
                json.dumps({
                    "document_id": "test-document",
                    "results": existing,
                }),
                encoding="utf-8",
            )

            def unexpected_call(**kwargs):
                raise AssertionError("Resume duplicated an API call")

            report = run_evaluation(
                "test-document",
                resume=True,
                checkpoint_path=checkpoint,
                retrieve_fn=unexpected_call,
                answer_fn=unexpected_call,
                judge_fn=unexpected_call,
            )

            self.assertEqual(report["successful_evaluations"], 5)
            self.assertEqual(report["failed_evaluations"], 0)
            self.assertFalse(report["stopped_early"])

    @patch("evaluation.run_answer_evaluation.load_test_cases")
    def test_resume_processes_failed_and_unfinished_questions(
        self,
        load_test_cases,
    ):
        load_test_cases.return_value = self._load_answer_dataset()[:5]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            dimensions = (
                "correctness",
                "relevance",
                "faithfulness",
                "citation_accuracy",
            )
            successful = {
                "id": 1,
                "topic": "topic",
                "question": "question",
                "generated_answer": "answer",
                "expected_answer": "expected",
                "expected_pages": [],
                "retrieved_source_pages": [1],
                "judge": {
                    "scores": {dimension: 5 for dimension in dimensions},
                    "explanations": {},
                },
                "evaluation_error": None,
            }
            failed = {
                "id": 2,
                "topic": "topic",
                "question": "question",
                "generated_answer": "answer",
                "expected_answer": "expected",
                "expected_pages": [],
                "retrieved_source_pages": [1],
                "judge": {"scores": {}},
                "evaluation_error": "Judge response was empty.",
            }
            checkpoint.write_text(
                json.dumps({
                    "document_id": "test-document",
                    "results": [successful, failed],
                }),
                encoding="utf-8",
            )
            calls = []

            def retrieve(**kwargs):
                calls.append("retrieve")
                return [{"page": 1, "text": "Relevant context"}]

            def answer(**kwargs):
                calls.append("answer")
                return "Answer"

            def judge(**kwargs):
                calls.append("judge")
                return {
                    "scores": {dimension: 5 for dimension in dimensions},
                    "explanations": {},
                    "supporting_evidence": [],
                    "overall_assessment": "Good",
                    "unsupported_claims": [],
                    "evaluation_error": None,
                    "dimensions": {},
                }

            report = run_evaluation(
                "test-document",
                resume=True,
                checkpoint_path=checkpoint,
                retrieve_fn=retrieve,
                answer_fn=answer,
                judge_fn=judge,
            )

            self.assertEqual(calls.count("answer"), 4)
            self.assertEqual(report["successful_evaluations"], 5)
            self.assertEqual(report["failed_evaluations"], 0)

    def test_retry_failed_reruns_failed_only(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            dimensions = (
                "correctness",
                "relevance",
                "faithfulness",
                "citation_accuracy",
            )
            successful = {
                "id": 1,
                "evaluation_error": None,
                "judge": {
                    "scores": {dimension: 5 for dimension in dimensions},
                },
            }
            failed = {
                "id": 2,
                "evaluation_error": "Judge response was empty.",
                "judge": {"scores": {}},
            }
            checkpoint.write_text(
                json.dumps({
                    "document_id": "test-document",
                    "results": [successful, failed],
                }),
                encoding="utf-8",
            )
            answer_calls = []

            def retrieve(**kwargs):
                return [{"page": 1, "text": "Relevant context"}]

            def answer(**kwargs):
                answer_calls.append(kwargs["question"])
                return "Answer"

            def judge(**kwargs):
                return {
                    "scores": {dimension: 5 for dimension in dimensions},
                    "explanations": {},
                    "supporting_evidence": [],
                    "overall_assessment": "Good",
                    "unsupported_claims": [],
                    "evaluation_error": None,
                    "dimensions": {},
                }

            report = run_evaluation(
                "test-document",
                resume=True,
                retry_failed=True,
                checkpoint_path=checkpoint,
                retrieve_fn=retrieve,
                answer_fn=answer,
                judge_fn=judge,
            )

            self.assertEqual(len(answer_calls), 1)
            self.assertIn("How are the Transformer encoder", answer_calls[0])

    def test_rerun_successful_reruns_successful_only(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            dimensions = (
                "correctness",
                "relevance",
                "faithfulness",
                "citation_accuracy",
            )
            successful = {
                "id": 1,
                "evaluation_error": None,
                "judge": {
                    "scores": {dimension: 5 for dimension in dimensions},
                },
            }
            failed = {
                "id": 2,
                "evaluation_error": "Judge response was empty.",
                "judge": {"scores": {}},
            }
            checkpoint.write_text(
                json.dumps({
                    "document_id": "test-document",
                    "results": [successful, failed],
                }),
                encoding="utf-8",
            )
            answer_calls = []

            def retrieve(**kwargs):
                return [{"page": 1, "text": "Relevant context"}]

            def answer(**kwargs):
                answer_calls.append(kwargs["question"])
                return "Answer"

            def judge(**kwargs):
                return {
                    "scores": {dimension: 5 for dimension in dimensions},
                    "explanations": {},
                    "supporting_evidence": [],
                    "overall_assessment": "Good",
                    "unsupported_claims": [],
                    "evaluation_error": None,
                    "dimensions": {},
                }

            report = run_evaluation(
                "test-document",
                resume=True,
                rerun_successful=True,
                checkpoint_path=checkpoint,
                retrieve_fn=retrieve,
                answer_fn=answer,
                judge_fn=judge,
            )

            self.assertEqual(len(answer_calls), 1)
            self.assertIn("What does the abstract", answer_calls[0])

    def test_failed_results_are_excluded_from_aggregation(self):
        results = [
            {
                "evaluation_error": None,
                "judge": {
                    "scores": {
                        "correctness": 5,
                        "relevance": 5,
                        "faithfulness": 5,
                        "citation_accuracy": 5,
                    }
                },
            },
            {
                "evaluation_error": "Judge response was empty.",
                "judge": {"scores": {}},
            },
        ]
        self.assertEqual(successful_evaluation_count(results), 1)
        self.assertEqual(
            average_scores(results),
            {
                "correctness": 5.0,
                "relevance": 5.0,
                "faithfulness": 5.0,
                "citation_accuracy": 5.0,
            },
        )

    def test_valid_judge_response(self):
        result = evaluate_answer(
            "What uses self-attention?",
            "The encoder uses self-attention (Page 3).",
            "Page 3:\nThe encoder uses self-attention.",
            gemini_client=mock_client(VALID_RESPONSE),
        )
        self.assertIsNone(result["evaluation_error"])
        self.assertEqual(result["scores"]["correctness"], 5)
        self.assertEqual(result["overall_assessment"], "Strong answer.")

    def test_markdown_fenced_json_response(self):
        result = evaluate_answer(
            "What uses self-attention?",
            "The encoder uses self-attention (Page 3).",
            "Page 3:\nThe encoder uses self-attention.",
            gemini_client=mock_client(
                "```json\n" + VALID_RESPONSE + "\n```"
            ),
        )
        self.assertIsNone(result["evaluation_error"])
        self.assertEqual(result["scores"]["citation_accuracy"], 4)

    def test_invalid_json_response(self):
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=mock_client("{not-json"),
        )
        self.assertIn("malformed JSON", result["evaluation_error"])
        self.assertEqual(result["scores"], {})

    def test_malformed_json_retries_once_then_fails(self):
        client = mock_client(responses=["{bad", "{still-bad"])
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=client,
        )
        self.assertIn("malformed JSON", result["evaluation_error"])
        self.assertEqual(len(client.calls), 2)

    def test_empty_response_retries_once_then_fails(self):
        client = mock_client(responses=["", ""])
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=client,
        )
        self.assertEqual(result["evaluation_error"], "Judge response was empty.")
        self.assertEqual(result["scores"], {})
        self.assertEqual(len(client.calls), 2)

    def test_empty_response_recovers_after_one_retry(self):
        client = mock_client(responses=["", VALID_RESPONSE])
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=client,
        )
        self.assertIsNone(result["evaluation_error"])
        self.assertEqual(result["response_diagnostics"]["api_attempt_count"], 2)

    def test_missing_evaluation_fields(self):
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=mock_client(
                '{"scores": {"correctness": 5}}'
            ),
        )
        self.assertIn("incomplete", result["evaluation_error"])
        self.assertEqual(result["scores"], {})

    def test_incomplete_judge_response_retries_once(self):
        client = mock_client(responses=[
            '{"scores": {"correctness": 5}}',
            '{"scores": {"correctness": 5}}',
        ])
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=client,
        )
        self.assertIn("incomplete", result["evaluation_error"])
        self.assertEqual(result["scores"], {})
        self.assertEqual(len(client.calls), 2)

    def test_invalid_score_is_rejected(self):
        invalid = VALID_RESPONSE.replace(
            '"correctness": 5',
            '"correctness": 9',
        )
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=mock_client(invalid),
        )
        self.assertIn("scores.correctness", result["evaluation_error"])
        self.assertEqual(result["scores"], {})

    def test_boolean_score_is_rejected(self):
        invalid = VALID_RESPONSE.replace(
            '"correctness": 5',
            '"correctness": true',
        )
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=mock_client(invalid),
        )
        self.assertIn("scores.correctness", result["evaluation_error"])
        self.assertEqual(result["scores"], {})

    def test_gemini_api_failure(self):
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=mock_client(
                error=RuntimeError("service unavailable")
            ),
        )
        self.assertIn("GEMINI judge API failure", result["evaluation_error"])

    def test_http_429_stops_without_application_retry(self):
        client = mock_client(error=MockRateLimitError("7"))
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=client,
        )
        self.assertIn("HTTP 429", result["evaluation_error"])
        self.assertEqual(result["response_diagnostics"]["http_status"], 429)
        self.assertEqual(
            result["response_diagnostics"]["retry_after_seconds"],
            7.0,
        )
        self.assertEqual(len(client.calls), 1)
        self.assertNotIn("max_retries", client.calls[0])
        self.assertEqual(result["scores"], {})

    def test_finish_reason_stop_with_missing_fields_is_not_json_error(self):
        client = mock_client(responses=['{"scores": {}}'])
        result = evaluate_answer(
            "Question",
            "Answer",
            "Page 1:\nRelevant context.",
            gemini_client=client,
        )
        self.assertIn("incomplete", result["evaluation_error"])
        self.assertTrue(
            result["response_diagnostics"]["json_valid"]
        )
        self.assertIn(
            "scores.correctness",
            result["response_diagnostics"]["missing_or_invalid_fields"],
        )

    def test_empty_generated_answer(self):
        result = evaluate_answer(
            "Question",
            "",
            "Page 1:\nRelevant context.",
            gemini_client=mock_client(VALID_RESPONSE),
        )
        self.assertIn("generated answer was empty", result["evaluation_error"])

    def test_empty_document_context(self):
        result = evaluate_answer(
            "Question",
            "Some answer",
            "",
            gemini_client=mock_client(VALID_RESPONSE),
        )
        self.assertIn("document context was empty", result["evaluation_error"])

    def test_incorrect_citation_page(self):
        result = evaluate_answer(
            "Question",
            "The answer is supported (Page 99).",
            "Page 3:\nRelevant context.",
            gemini_client=mock_client(VALID_RESPONSE),
        )
        self.assertEqual(
            result["scores"]["citation_accuracy"],
            1,
        )
        self.assertIn("Page 99", result["explanations"]["citation_accuracy"])

    def test_valid_citation_formats_are_preserved(self):
        answers = (
            "Claim (Page 3).",
            "Claim [Page 3].",
            "Claim Page: 3.",
            "Claim Page 3.",
        )
        context = "Page 3:\nRelevant context."

        for answer in answers:
            with self.subTest(answer=answer):
                result = evaluate_answer(
                    "Question",
                    answer,
                    context,
                    gemini_client=mock_client(VALID_RESPONSE),
                )

                self.assertIsNone(result["evaluation_error"])
                self.assertEqual(result["scores"]["citation_accuracy"], 4)

    def test_malformed_citations_are_not_converted_to_valid_pages(self):
        answers = (
            "Claim (Page 3.5).",
            "Claim (Page -1).",
            "Claim (Page 3abc).",
            "Claim (Page 0).",
        )

        for answer in answers:
            with self.subTest(answer=answer):
                result = evaluate_answer(
                    "Question",
                    answer,
                    "Page 3:\nRelevant context.",
                    gemini_client=mock_client(VALID_RESPONSE),
                )

                self.assertEqual(result["scores"]["citation_accuracy"], 1)
                self.assertIn("malformed citation", result["explanations"]["citation_accuracy"])

    def test_exact_lowercase_malformed_citation_outputs(self):
        cases = (
            ("A page unavailable", [], ["unavailable"]),
            ("A (page unavailable)", [], ["unavailable"]),
            ("Answer: page unavailable", [], ["unavailable"]),
            (
                "The answer cites page 3, but page unavailable is also present.",
                [3],
                ["unavailable"],
            ),
        )

        for answer, expected_pages, expected_invalid in cases:
            with self.subTest(answer=answer):
                self.assertEqual(_extract_cited_pages(answer), set(expected_pages))
                self.assertEqual(
                    _extract_invalid_citations(answer),
                    expected_invalid,
                )

    def test_explicit_missing_page_statement_is_malformed(self):
        cases = (
            (
                "The answer says page unavailable without giving a page number.",
                [],
                ["unavailable"],
            ),
            (
                "The Answer Says Page Unavailable Without Giving A Page Number!",
                [],
                ["unavailable"],
            ),
            (
                "The answer says page\tunavailable without giving page number.",
                [],
                ["unavailable"],
            ),
        )

        for answer, expected_pages, expected_invalid in cases:
            with self.subTest(answer=answer):
                self.assertEqual(
                    _extract_cited_pages(answer),
                    set(expected_pages),
                )
                self.assertEqual(
                    _extract_invalid_citations(answer),
                    expected_invalid,
                )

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
                    _extract_cited_pages(answer),
                    expected_pages,
                )
                self.assertEqual(
                    _extract_invalid_citations(answer),
                    expected_invalid,
                )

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
                self.assertEqual(_extract_cited_pages(answer), set())
                self.assertEqual(_extract_invalid_citations(answer), [])

    def test_malformed_citations_are_added_to_unsupported_claims(self):
        result = evaluate_answer(
            "Question",
            "Claim (Page 3). Another claim (page unavailable).",
            "Page 3:\nRelevant context.",
            gemini_client=mock_client(VALID_RESPONSE),
        )

        self.assertEqual(result["scores"]["citation_accuracy"], 1)
        self.assertEqual(
            result["unsupported_claims"],
            ["Malformed citation reference(s): Page unavailable"],
        )

    def test_multiple_valid_and_malformed_citations_are_checked(self):
        result = evaluate_answer(
            "Question",
            "Claim (Page 3). Another claim [page 3.5].",
            "Page 3:\nRelevant context.",
            gemini_client=mock_client(VALID_RESPONSE),
        )

        self.assertEqual(result["scores"]["citation_accuracy"], 1)
        self.assertIn("Page 3.5", result["explanations"]["citation_accuracy"])

    def test_missing_citation_can_be_scored_by_judge(self):
        response = VALID_RESPONSE.replace(
            '"citation_accuracy": 4',
            '"citation_accuracy": 1',
        ).replace(
            '"The cited page is supplied."',
            '"The factual answer provides no source citation."',
        )
        result = evaluate_answer(
            "What uses self-attention?",
            "The encoder uses self-attention.",
            "Page 3:\nThe encoder uses self-attention.",
            gemini_client=mock_client(response),
        )
        self.assertIsNone(result["evaluation_error"])
        self.assertEqual(result["scores"]["citation_accuracy"], 1)

    def test_judge_handles_evidence_from_multiple_pages(self):
        result = evaluate_answer(
            "How does self-attention work?",
            "Queries, keys, and values are used (Page 3; Page 4).",
            "Page 3:\nThe model creates queries, keys, and values.\n\n"
            "Page 4:\nScaled dot-product attention uses a softmax.",
            gemini_client=mock_client(VALID_RESPONSE),
        )
        self.assertIsNone(result["evaluation_error"])
        self.assertEqual(result["scores"]["completeness"], 5)

    def test_unsupported_claims_are_preserved(self):
        response = VALID_RESPONSE.replace(
            '"unsupported_claims": []',
            '"unsupported_claims": ["The encoder has 12 layers."]',
        )
        result = evaluate_answer(
            "Question",
            "The encoder has 12 layers.",
            "Page 3:\nThe encoder is a stack of six layers.",
            gemini_client=mock_client(response),
        )
        self.assertIn(
            "The encoder has 12 layers.",
            result["unsupported_claims"],
        )


if __name__ == "__main__":
    unittest.main()
