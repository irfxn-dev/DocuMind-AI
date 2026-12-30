import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from evaluation import run_judge_only_evaluation as judge_only  # noqa: E402
from services import llm_provider  # noqa: E402


class TestJudgeOnlyEvaluation(unittest.TestCase):
    def _make_pilot_input(self, tmpdir: str) -> Path:
        p = Path(tmpdir) / "pilot.json"
        p.write_text(
            json.dumps(
                {
                    "generation_provider": "ollama",
                    "ollama_model": "qwen3:1.7b",
                    "document_id": "test-document",
                    "results": [
                        {
                            "id": str(i),
                            "question": f"Q{i}?",
                            "expected_pages": [1],
                            "generated_answer": f"Answer {i} (Page 1).",
                            "citation_validation": {"cited_pages": [1]},
                        }
                        for i in range(1, 7)
                    ],
                }
            ),
            encoding="utf-8",
        )
        return p

    def test_five_records_one_judge_call_each_no_generate_answer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = self._make_pilot_input(tmpdir)
            out_res = Path(tmpdir) / "out.json"
            out_rep = Path(tmpdir) / "out.md"
            calls = []

            def fake_judge(prompt, provider=None):
                calls.append(provider)
                if len(calls) == 2:
                    return "{malformed json", {"http_status": 200}
                return (
                    json.dumps(
                        {
                            "correctness": 5,
                            "relevance": 5,
                            "faithfulness": 5,
                            "citation_accuracy": 5,
                            "completeness": 4,
                            "evidence_handling": 5,
                            "unsupported_claims": [],
                        }
                    ),
                    {"http_status": 200},
                )

            with patch.object(
                llm_provider,
                "generate_answer",
                side_effect=AssertionError("generate_answer must not be called"),
            ):
                payload = judge_only.run_judge_only(
                    input_results_path=in_path,
                    output_results_path=out_res,
                    output_report_path=out_rep,
                    retrieve_fn=lambda **kw: [{"page": 1, "text": "Evidence."}],
                    judge_call_fn=fake_judge,
                    judge_provider="gemini",
                )

            self.assertEqual(payload["requests_attempted"], 5)
            self.assertEqual(calls, ["gemini"] * 5)
            self.assertEqual(payload["successful_count"], 4)
            self.assertEqual(payload["failed_count"], 1)
            self.assertIsNone(payload["results"][1]["scores"])
            self.assertEqual(payload["results"][1]["status"], "failed")

    def test_missing_document_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "pilot.json"
            in_path.write_text(
                json.dumps(
                    {
                        "results": [
                            {
                                "id": "1",
                                "question": "Q1?",
                                "generated_answer": "Answer (Page 1).",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "document_id"):
                judge_only.run_judge_only(
                    input_results_path=in_path,
                    output_results_path=Path(tmpdir) / "out.json",
                    output_report_path=Path(tmpdir) / "out.md",
                )
            self.assertFalse((Path(tmpdir) / "out.json").exists())
            self.assertFalse((Path(tmpdir) / "out.md").exists())

    def test_output_files_protected_against_overwrite(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = self._make_pilot_input(tmpdir)
            out_res = Path(tmpdir) / "out.json"
            out_rep = Path(tmpdir) / "out.md"
            out_res.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                judge_only.run_judge_only(
                    input_results_path=in_path,
                    output_results_path=out_res,
                    output_report_path=out_rep,
                )

    def test_strict_schema_validation_and_q1_q5_regression(self):
        def make_detailed(scores_map, *, missing=None, cit=None, rep=None):
            return json.dumps(
                {
                    "scores": {
                        dim: {
                            "score": val,
                            "explanation": f"Explained {dim}",
                            "supporting_evidence": "Excerpt support",
                            "weakness": "None" if val == 5 else f"Issue in {dim}",
                        }
                        for dim, val in scores_map.items()
                    },
                    "unsupported_claims": [],
                    "missing_information": missing or [],
                    "citation_issues": cit or [],
                    "repetition_issues": rep or [],
                    "overall_assessment": "Evaluated.",
                }
            )

        q_responses = [
            make_detailed({"correctness": 5, "relevance": 5, "faithfulness": 5, "citation_accuracy": 5, "completeness": 5, "evidence_handling": 5}),
            make_detailed({"correctness": 5, "relevance": 5, "faithfulness": 5, "citation_accuracy": 5, "completeness": 4, "evidence_handling": 4}, missing=["encoder-decoder attention"], rep=["repeated decoder masking"]),
            make_detailed({"correctness": 5, "relevance": 5, "faithfulness": 5, "citation_accuracy": 4, "completeness": 4, "evidence_handling": 5}, cit=["missing Page 5"]),
            make_detailed({"correctness": 5, "relevance": 5, "faithfulness": 5, "citation_accuracy": 5, "completeness": 5, "evidence_handling": 4}, cit=["raw reference [38, 2, 9]"]),
            "{bad json",
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = self._make_pilot_input(tmpdir)
            out_res = Path(tmpdir) / "out.json"
            out_rep = Path(tmpdir) / "out.md"
            idx = {"i": 0}

            def fake_judge(prompt, provider=None):
                resp = q_responses[idx["i"]]
                idx["i"] += 1
                return resp, {"http_status": 200}

            payload = judge_only.run_judge_only(
                input_results_path=in_path,
                output_results_path=out_res,
                output_report_path=out_rep,
                retrieve_fn=lambda **kw: [{"page": 1, "text": "Evidence."}],
                judge_call_fn=fake_judge,
                judge_provider="ollama",
                strict_schema=True,
            )

            self.assertEqual(payload["successful_count"], 4)
            self.assertEqual(payload["failed_count"], 1)
            self.assertEqual(payload["results"][1]["repetition_issues"], ["repeated decoder masking"])
            self.assertEqual(payload["results"][2]["citation_issues"], ["missing Page 5"])
            self.assertEqual(payload["results"][3]["citation_issues"], ["raw reference [38, 2, 9]"])
            self.assertEqual(payload["average_scores"]["correctness"], 5.0)
            self.assertEqual(payload["average_scores"]["completeness"], 4.5)

        # Boolean score and missing explanation must fail strict validation
        bad_bool = {"scores": {d: {"score": True, "explanation": "x", "supporting_evidence": "y", "weakness": "None"} for d in judge_only.DIMENSIONS}, "unsupported_claims": [], "missing_information": [], "citation_issues": [], "repetition_issues": [], "overall_assessment": "ok"}
        self.assertIsNone(judge_only.validate_detailed_judge_response(bad_bool))
        bad_expl = {"scores": {d: {"score": 4, "explanation": "", "supporting_evidence": "y", "weakness": "None"} for d in judge_only.DIMENSIONS}, "unsupported_claims": [], "missing_information": [], "citation_issues": [], "repetition_issues": [], "overall_assessment": "ok"}
        self.assertIsNone(judge_only.validate_detailed_judge_response(bad_expl))


if __name__ == "__main__":
    unittest.main()
