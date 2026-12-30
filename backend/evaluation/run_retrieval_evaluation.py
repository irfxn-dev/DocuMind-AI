import argparse
import json
import sys
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).parent
DATASET_FILE = EVALUATION_DIR / "answer_test_cases.json"
RESULTS_FILE = EVALUATION_DIR / "retrieval_evaluation_results.json"
REPORT_FILE = EVALUATION_DIR / "retrieval_evaluation_report.md"

sys.path.insert(0, str(BASE_DIR))

from evaluation.retrieval_evaluation import (  # noqa: E402
    METRIC_KEYS,
    evaluate_retrieval_dataset,
)
from services.retrieval_service import search_documents  # noqa: E402
from services.vector_service import collection  # noqa: E402


def load_test_cases(path: Path = DATASET_FILE) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        test_cases = json.load(file)
    if not isinstance(test_cases, list):
        raise ValueError("Answer test case dataset must be a JSON list")
    return test_cases


def render_report(results: dict[str, Any]) -> str:
    metrics = results["overall_metrics"]
    lines = [
        "# DocuMind AI Retrieval Evaluation",
        "",
        f"- **Document ID:** `{results['document_id']}`",
        f"- **Source file:** `{results['source_filename']}`",
        f"- **Indexed chunks:** {results['indexed_chunk_count']}",
        f"- **Questions:** {results['evaluation_question_count']}",
        f"- **Retrieval cutoff:** top {results['retrieval_top_k']} chunks",
        "",
        "## Overall metrics",
        "",
        "| Metric | Macro average |",
        "| --- | ---: |",
        f"| Precision@5 | {metrics['precision_at_5']:.4f} |",
        f"| Recall@5 | {metrics['recall_at_5']:.4f} |",
        f"| MRR | {metrics['mrr']:.4f} |",
        f"| Hit Rate@5 | {metrics['hit_rate_at_5']:.4f} |",
        "",
        "## Metric definitions",
        "",
        "Relevance is assigned at page level: a retrieved page is relevant "
        "when it appears in that question's `expected_pages`. Metrics first "
        "collapse repeated page numbers in ranked top-five chunks, preserving "
        "the first occurrence.",
        "",
        "- **Precision@5:** relevant unique pages divided by 5. Missing "
        "unique-page slots count as non-relevant.",
        "- **Recall@5:** relevant unique retrieved pages divided by the "
        "number of distinct expected pages.",
        "- **MRR:** reciprocal rank of the first relevant unique page; zero "
        "when none is retrieved.",
        "- **Hit Rate@5:** 1 when at least one expected page is retrieved, "
        "otherwise 0.",
        "- **Overall metrics:** arithmetic mean of the per-question metric "
        "values across all evaluated questions.",
        "",
        "BM25 scores, semantic distances, RRF scores, chunk indexes, and "
        "ranked pages for each question are included in the JSON results.",
        "",
        "## Per-question results",
        "",
        "| ID | Topic | Expected pages | Retrieved unique pages | "
        "Precision@5 | Recall@5 | MRR | Hit Rate@5 |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for result in results["question_results"]:
        metric = result["metrics"]
        lines.append(
            f"| {result['question_id']} "
            f"| {result.get('topic') or ''} "
            f"| {result['expected_pages']} "
            f"| {result['unique_retrieved_pages']} "
            f"| {metric['precision_at_5']:.4f} "
            f"| {metric['recall_at_5']:.4f} "
            f"| {metric['mrr']:.4f} "
            f"| {metric['hit_rate_at_5']:.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate existing hybrid retrieval against the 30 "
            "Attention Is All You Need test cases."
        )
    )
    parser.add_argument(
        "--document-id",
        required=True,
        help="Chroma document ID for the indexed 1706.03762v7.pdf source.",
    )
    args = parser.parse_args()

    results = evaluate_retrieval_dataset(
        document_id=args.document_id,
        test_cases=load_test_cases(),
        collection=collection,
        retrieve_fn=search_documents,
    )

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
        file.write("\n")

    REPORT_FILE.write_text(
        render_report(results),
        encoding="utf-8",
    )

    print(f"Evaluated questions: {results['evaluation_question_count']}")
    print(f"Document ID: {results['document_id']}")
    for metric in METRIC_KEYS:
        print(f"{metric}: {results['overall_metrics'][metric]:.4f}")
    print(f"JSON results: {RESULTS_FILE}")
    print(f"Markdown report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
