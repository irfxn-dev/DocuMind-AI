import argparse
import json
import sys
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).parent
DATASET_FILE = EVALUATION_DIR / "answer_test_cases.json"
RESULTS_FILE = EVALUATION_DIR / "query_expansion_ablation_results.json"
REPORT_FILE = EVALUATION_DIR / "query_expansion_ablation_report.md"

sys.path.insert(0, str(BASE_DIR))

from evaluation.query_expansion_ablation import (  # noqa: E402
    ABLATION_MODES,
    EXPANDED_QUERY_MODE,
    ORIGINAL_QUERY_MODE,
    run_query_expansion_ablation,
)
from services.vector_service import collection  # noqa: E402


METRIC_LABELS = {
    "precision_at_5": "Precision@5",
    "recall_at_5": "Recall@5",
    "mrr": "MRR",
    "hit_rate_at_5": "Hit Rate@5",
}


def recommendation(results: dict[str, Any]) -> str:
    comparison = results["metric_comparison"]
    original = {
        metric: comparison[metric][ORIGINAL_QUERY_MODE]
        for metric in METRIC_LABELS
    }
    expanded = {
        metric: comparison[metric][EXPANDED_QUERY_MODE]
        for metric in METRIC_LABELS
    }

    all_non_worse = all(
        expanded[metric] >= original[metric]
        for metric in METRIC_LABELS
    )
    any_better = any(
        expanded[metric] > original[metric]
        for metric in METRIC_LABELS
    )
    if all_non_worse and any_better:
        return (
            "Retain the current expansion for further validation: it improved "
            "at least one measured metric and did not reduce any."
        )

    if (
        expanded["mrr"] > original["mrr"]
        and (
            expanded["recall_at_5"] < original["recall_at_5"]
            or expanded["hit_rate_at_5"] < original["hit_rate_at_5"]
        )
    ):
        return (
            "Revise query expansion rather than retaining it unchanged or "
            "disabling it globally. It improves MRR but reduces retrieval "
            "coverage; evaluate a selective strategy that preserves the "
            "original-query candidates."
        )

    if all(
        expanded[metric] <= original[metric]
        for metric in METRIC_LABELS
    ):
        return (
            "Disable query expansion for this evaluation set: it does not "
            "improve any measured metric and is worse on at least one."
        )

    return (
        "Revise query expansion and validate on a larger or stratified set: "
        "the measured metrics show a trade-off without a uniformly better "
        "mode."
    )


def _chunks_for_question(
    results: dict[str, Any],
    mode: str,
    question_id: int,
) -> list[dict[str, Any]]:
    question_result = next(
        item
        for item in results["mode_results"][mode]["question_results"]
        if item["question_id"] == question_id
    )
    return question_result["retrieved_chunks"]


def load_test_cases(path: Path = DATASET_FILE) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        test_cases = json.load(file)
    if not isinstance(test_cases, list):
        raise ValueError("Answer test case dataset must be a JSON list")
    return test_cases


def render_report(results: dict[str, Any]) -> str:
    original = results["mode_results"][ORIGINAL_QUERY_MODE]
    expanded = results["mode_results"][EXPANDED_QUERY_MODE]
    lines = [
        "# Query Expansion Ablation",
        "",
        f"- **Document ID:** `{results['document_id']}`",
        f"- **Source file:** `{results['source_filename']}`",
        f"- **Questions:** {results['evaluation_question_count']}",
        f"- **Top-k:** {results['retrieval_top_k']} chunks",
        "- **Changed component:** query expansion only",
        "",
        "## Overall metrics",
        "",
        "| Metric | Original query | Expanded query | "
        "Expanded − original |",
        "| --- | ---: | ---: | ---: |",
    ]

    for metric, label in METRIC_LABELS.items():
        comparison = results["metric_comparison"][metric]
        lines.append(
            f"| {label} "
            f"| {comparison[ORIGINAL_QUERY_MODE]:.4f} "
            f"| {comparison[EXPANDED_QUERY_MODE]:.4f} "
            f"| {comparison['expanded_minus_original']:+.4f} |"
        )

    lines.extend([
        "",
        "Metrics use the existing page-level evaluation: repeated pages in "
        "the top-five chunks are collapsed in rank order; Precision@5 divides "
        "relevant unique pages by 5; Recall@5 divides by distinct expected "
        "pages; MRR uses the first relevant unique-page rank; Hit Rate@5 is "
        "1 if any expected page appears. Overall values are macro-averages "
        "over all questions.",
        "",
        "Both arms use the same document ID, Chroma collection, embedding "
        "function, BM25 implementation, RRF constant, and top-k. The original "
        "arm temporarily makes the existing expansion function return the "
        "question unchanged during that retrieval call; the expanded arm "
        "uses the existing expansion unchanged. No production retrieval "
        "code is modified.",
        "",
        "## Per-question comparison",
        "",
        "| ID | Expected pages | Original pages | Expanded pages | "
        "Δ P@5 | Δ Recall@5 | Δ MRR | Δ Hit Rate@5 |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ])

    for item in results["question_comparisons"]:
        delta = item["metric_deltas_expanded_minus_original"]
        lines.append(
            f"| {item['question_id']} "
            f"| {item['expected_pages']} "
            f"| {item[ORIGINAL_QUERY_MODE]['retrieved_pages']} "
            f"| {item[EXPANDED_QUERY_MODE]['retrieved_pages']} "
            f"| {delta['precision_at_5']:+.4f} "
            f"| {delta['recall_at_5']:+.4f} "
            f"| {delta['mrr']:+.4f} "
            f"| {delta['hit_rate_at_5']:+.4f} |"
        )

    lines.extend(["", "## Q24 and Q28", ""])
    comparisons = {
        item["question_id"]: item
        for item in results["question_comparisons"]
    }
    for question_id in (24, 28):
        item = comparisons[question_id]
        lines.extend([
            f"### Q{question_id}: {item['topic']}",
            "",
            f"**Question:** {item['question']}",
            "",
            f"**Expected pages:** {item['expected_pages']}",
            "",
            f"**Original query:** {item['original_query_text']}",
            "",
            f"**Expanded query:** {item['expanded_query_text']}",
            "",
            f"- Original query pages: "
            f"{item[ORIGINAL_QUERY_MODE]['retrieved_pages']}; metrics: "
            f"{item[ORIGINAL_QUERY_MODE]['metrics']}",
            f"- Expanded query pages: "
            f"{item[EXPANDED_QUERY_MODE]['retrieved_pages']}; metrics: "
            f"{item[EXPANDED_QUERY_MODE]['metrics']}",
            "",
        ])
        for mode, label in (
            (ORIGINAL_QUERY_MODE, "Original-query retrieval"),
            (EXPANDED_QUERY_MODE, "Expanded-query retrieval"),
        ):
            lines.extend([
                f"**{label} ranked chunks:**",
                "",
                "| Rank | Page | Chunk index | BM25 | Semantic distance | RRF |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for chunk in _chunks_for_question(results, mode, question_id):
                lines.append(
                    f"| {chunk['rank']} | {chunk['page']} "
                    f"| {chunk['chunk_index']} "
                    f"| {chunk['bm25_score']:.4f} "
                    f"| {chunk['semantic_distance']:.4f} "
                    f"| {chunk['rrf_score']:.6f} |"
                )
            lines.append("")

    lines.extend([
        "## Decision",
        "",
        recommendation(results),
        "",
        "This is an evaluation report only; it does not change or select a "
        "production mode.",
        "",
        "## Artifacts",
        "",
        "Full per-question chunk scores and both mode result sets are in "
        "`query_expansion_ablation_results.json`.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare original and existing expanded queries on the "
            "30-case retrieval dataset."
        )
    )
    parser.add_argument(
        "--document-id",
        required=True,
        help="Chroma document ID for the indexed 1706.03762v7.pdf source.",
    )
    args = parser.parse_args()

    results = run_query_expansion_ablation(
        document_id=args.document_id,
        test_cases=load_test_cases(),
        collection=collection,
    )

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
        file.write("\n")

    REPORT_FILE.write_text(render_report(results), encoding="utf-8")

    print(f"Evaluated questions per mode: {results['evaluation_question_count']}")
    print(f"Document ID: {results['document_id']}")
    for metric, label in METRIC_LABELS.items():
        comparison = results["metric_comparison"][metric]
        print(
            f"{label}: original={comparison[ORIGINAL_QUERY_MODE]:.4f}, "
            f"expanded={comparison[EXPANDED_QUERY_MODE]:.4f}, "
            f"delta={comparison['expanded_minus_original']:+.4f}"
        )
    print(f"Modes: {', '.join(ABLATION_MODES)}")
    print(f"JSON results: {RESULTS_FILE}")
    print(f"Markdown report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
