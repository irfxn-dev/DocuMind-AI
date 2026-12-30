"""Dedicated judge-only evaluation runner for existing generated answers."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from evaluation.llm_judge import (  # noqa: E402
    DIMENSIONS,
    _extract_json,
)
from evaluation.run_answer_quality_evaluation import (  # noqa: E402
    construct_context,
    load_test_cases,
)
from services.llm_provider import generate_judge_response  # noqa: E402


EVALUATION_DIR = Path(__file__).parent
DEFAULT_INPUT_RESULTS = (
    EVALUATION_DIR / "answer_quality_evaluation_ollama_pilot_results.json"
)
DEFAULT_OUTPUT_RESULTS = (
    EVALUATION_DIR
    / "answer_quality_evaluation_ollama_gemini_judge_results.json"
)
DEFAULT_OUTPUT_REPORT = (
    EVALUATION_DIR
    / "answer_quality_evaluation_ollama_gemini_judge_report.md"
)


def _validate_scores(parsed: dict[str, Any]) -> dict[str, int] | None:
    scores = parsed.get("scores", parsed)
    if not isinstance(scores, dict):
        return None
    validated: dict[str, int] = {}
    for dim in DIMENSIONS:
        val = scores.get(dim)
        if isinstance(val, dict):
            val = val.get("score")
        if not isinstance(val, int) or isinstance(val, bool) or not 1 <= val <= 5:
            return None
        validated[dim] = val
    return validated


def validate_detailed_judge_response(
    parsed: dict[str, Any],
) -> tuple[dict[str, int], dict[str, dict[str, Any]]] | None:
    scores_obj = parsed.get("scores", parsed)
    if not isinstance(scores_obj, dict):
        return None
    for list_key in (
        "unsupported_claims",
        "missing_information",
        "citation_issues",
        "repetition_issues",
    ):
        if not isinstance(parsed.get(list_key), list):
            return None
    overall = parsed.get("overall_assessment")
    if not isinstance(overall, str) or not overall.strip():
        return None

    flat_scores: dict[str, int] = {}
    detailed: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        entry = scores_obj.get(dim)
        if not isinstance(entry, dict):
            return None
        score = entry.get("score")
        if (
            not isinstance(score, int)
            or isinstance(score, bool)
            or not 1 <= score <= 5
        ):
            return None
        for text_key in ("explanation", "supporting_evidence", "weakness"):
            val = entry.get(text_key)
            if not isinstance(val, str) or not val.strip():
                return None
        flat_scores[dim] = score
        detailed[dim] = {
            "score": score,
            "explanation": entry["explanation"].strip(),
            "supporting_evidence": entry["supporting_evidence"].strip(),
            "weakness": entry["weakness"].strip(),
        }
    return flat_scores, detailed


def run_judge_only(
    *,
    input_results_path: Path = DEFAULT_INPUT_RESULTS,
    output_results_path: Path = DEFAULT_OUTPUT_RESULTS,
    output_report_path: Path = DEFAULT_OUTPUT_REPORT,
    retrieve_fn: Any = None,
    judge_call_fn: Any = generate_judge_response,
    judge_provider: str = "gemini",
    strict_schema: bool = False,
) -> dict[str, Any]:
    if output_results_path.exists():
        raise FileExistsError(f"Output file already exists: {output_results_path}")
    if output_report_path.exists():
        raise FileExistsError(f"Output file already exists: {output_report_path}")

    with open(input_results_path, "r", encoding="utf-8") as f:
        pilot_data = json.load(f)

    pilot_results = pilot_data.get("results", [])[:5]
    document_id = pilot_data.get("document_id")
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError(
            "Input results must include a non-empty document_id"
        )
    cases_by_id = {str(c["id"]): c for c in load_test_cases()}

    if retrieve_fn is None:
        from services.retrieval_service import search_documents

        retrieve_fn = search_documents

    evaluated: list[dict[str, Any]] = []
    requests_attempted = 0

    for item in pilot_results:
        qid = str(item["id"])
        case = cases_by_id.get(qid, {})
        question = item["question"]
        generated_answer = item.get("generated_answer") or ""
        expected_answer = case.get("expected_answer", "")
        expected_pages = item.get("expected_pages", case.get("expected_pages", []))

        chunks = retrieve_fn(
            question=question,
            document_id=document_id,
            top_k=5,
        )
        context = construct_context(chunks)
        prompt = (
            "Evaluate the generated answer strictly against the document context, "
            "expected answer, and expected pages.\n"
            "Do NOT automatically give 5/5. Penalize:\n"
            "- missing important information under completeness;\n"
            "- incomplete page citations vs expected_pages under citation_accuracy;\n"
            "- repetition that reduces clarity under repetition_issues;\n"
            "- irrelevant raw reference carryover (e.g. [38, 2, 9]) under evidence_handling.\n"
            "Return ONLY a valid JSON object with:\n"
            "- scores: object mapping each of (" + ", ".join(DIMENSIONS) + ") to "
            "{score (int 1-5), explanation, supporting_evidence, weakness};\n"
            "- unsupported_claims (list), missing_information (list), "
            "citation_issues (list), repetition_issues (list), overall_assessment (string).\n\n"
            f"QUESTION:\n{question}\n\n"
            f"EXPECTED ANSWER:\n{expected_answer}\n\n"
            f"EXPECTED PAGES:\n{expected_pages}\n\n"
            f"DOCUMENT CONTEXT:\n{context}\n\n"
            f"GENERATED ANSWER:\n{generated_answer}\n"
        )

        requests_attempted += 1
        record: dict[str, Any] = {
            "id": qid,
            "question": question,
            "generation_provider": pilot_data.get("generation_provider", "ollama"),
            "ollama_model": pilot_data.get("ollama_model", "qwen3:1.7b"),
            "judge_provider": judge_provider,
            "citation_validation": item.get("citation_validation"),
            "scores": None,
            "unsupported_claims": [],
            "status": "failed",
            "error": None,
        }

        try:
            raw_text, diagnostics = judge_call_fn(
                prompt,
                provider=judge_provider,
            )
            record["response_diagnostics"] = diagnostics
            if not raw_text:
                record["error"] = "Empty judge response"
            else:
                parsed = _extract_json(raw_text)
                if strict_schema:
                    detailed_res = validate_detailed_judge_response(parsed)
                    if detailed_res is None:
                        record["error"] = (
                            "Missing or invalid structured judge response"
                        )
                    else:
                        flat_scores, detailed = detailed_res
                        record["scores"] = flat_scores
                        record["detailed_scores"] = detailed
                        record["unsupported_claims"] = parsed.get(
                            "unsupported_claims", []
                        )
                        record["missing_information"] = parsed.get(
                            "missing_information", []
                        )
                        record["citation_issues"] = parsed.get(
                            "citation_issues", []
                        )
                        record["repetition_issues"] = parsed.get(
                            "repetition_issues", []
                        )
                        record["overall_assessment"] = parsed.get(
                            "overall_assessment", ""
                        )
                        record["status"] = "completed"
                else:
                    validated = _validate_scores(parsed)
                    if validated is None:
                        record["error"] = (
                            "Missing or invalid six-dimensional scores"
                        )
                    else:
                        record["scores"] = validated
                        record["unsupported_claims"] = parsed.get(
                            "unsupported_claims", []
                        )
                        record["status"] = "completed"
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"

        evaluated.append(record)
        completed_records = [
            r for r in evaluated if r["status"] == "completed" and r["scores"]
        ]
        average_scores = (
            {
                dim: round(
                    sum(r["scores"][dim] for r in completed_records)
                    / len(completed_records),
                    4,
                )
                for dim in DIMENSIONS
            }
            if completed_records
            else None
        )
        payload = {
            "evaluation_mode": "judge_only_gemini_on_ollama_pilot",
            "generation_provider": pilot_data.get("generation_provider", "ollama"),
            "ollama_model": pilot_data.get("ollama_model", "qwen3:1.7b"),
            "judge_provider": judge_provider,
            "document_id": document_id,
            "requests_attempted": requests_attempted,
            "successful_count": len(completed_records),
            "failed_count": sum(1 for r in evaluated if r["status"] == "failed"),
            "average_scores": average_scores,
            "results": evaluated,
        }
        output_results_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    lines = [
        "# Gemini Judge-Only Evaluation of Ollama Pilot (Q1–Q5)",
        "",
        f"- Document ID: `{document_id}`",
        f"- Generation Provider: `{payload['generation_provider']}` (`{payload['ollama_model']}`)",
        f"- Judge Provider: `{judge_provider}`",
        f"- Requests Attempted: `{requests_attempted}`",
        f"- Successful: `{payload['successful_count']}` | Failed: `{payload['failed_count']}`",
        "",
    ]
    for r in evaluated:
        lines.append(f"## {r['id']}: {r['question']}")
        lines.append(f"- Status: `{r['status']}` | Error: `{r['error']}`")
        lines.append(f"- Scores: `{r['scores']}`")
        lines.append("")
    output_report_path.write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run judge-only evaluation on saved Ollama pilot results."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_RESULTS)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT_RESULTS)
    parser.add_argument("--report", type=Path, default=DEFAULT_OUTPUT_REPORT)
    args = parser.parse_args()
    payload = run_judge_only(
        input_results_path=args.input,
        output_results_path=args.results,
        output_report_path=args.report,
    )
    print(
        f"JUDGE_ONLY_DONE attempted={payload['requests_attempted']} "
        f"success={payload['successful_count']} failed={payload['failed_count']}"
    )


if __name__ == "__main__":
    main()
