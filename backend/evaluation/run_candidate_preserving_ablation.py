import argparse
import json
import sys
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).parent
DATASET_FILE = EVALUATION_DIR / "answer_test_cases.json"
RESULTS_FILE = EVALUATION_DIR / "candidate_preserving_ablation_results.json"
REPORT_FILE = EVALUATION_DIR / "candidate_preserving_ablation_report.md"
sys.path.insert(0, str(BASE_DIR))

from evaluation.candidate_preserving_ablation import (  # noqa: E402
    MAX_RRF_STRATEGY,
    ORIGINAL_PRIMARY_STRATEGY,
    RANKING_STRATEGIES,
    SUM_RRF_STRATEGY,
    run_candidate_preserving_ablation,
)
from evaluation.retrieval_evaluation import METRIC_KEYS  # noqa: E402
from services.vector_service import collection  # noqa: E402


STRATEGY_LABELS = {
    MAX_RRF_STRATEGY: "Maximum RRF",
    SUM_RRF_STRATEGY: "Sum RRF",
    ORIGINAL_PRIMARY_STRATEGY: "Original RRF primary; expanded RRF tie-break",
}
METRIC_LABELS = {
    "precision_at_5": "Precision@5",
    "recall_at_5": "Recall@5",
    "mrr": "MRR",
    "hit_rate_at_5": "Hit Rate@5",
}


def load_test_cases() -> list[dict[str, Any]]:
    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        test_cases = json.load(file)
    if not isinstance(test_cases, list):
        raise ValueError("Answer test case dataset must be a JSON list")
    return test_cases


def best_strategy(results: dict[str, Any]) -> str:
    metrics = results["overall_metrics"]
    # Recall is the primary objective; MRR, hit rate, and precision break ties.
    return max(
        RANKING_STRATEGIES,
        key=lambda strategy: (
            metrics[strategy]["recall_at_5"],
            metrics[strategy]["mrr"],
            metrics[strategy]["hit_rate_at_5"],
            metrics[strategy]["precision_at_5"],
        ),
    )


def _display_score(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return f"{value:.6f}"


def _chunks_table(chunks: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Rank | Chroma ID | Page | Chunk | Original rank | Original BM25 | "
        "Original distance | Original RRF | Expanded rank | Expanded BM25 | "
        "Expanded distance | Expanded RRF | Ranking score |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: |",
    ]
    for candidate in chunks:
        original = candidate["original_query"] or {}
        expanded = candidate["expanded_query"] or {}
        lines.append(
            f"| {candidate['rank']} | `{candidate['chunk_id']}` "
            f"| {candidate['page']} | {candidate['chunk_index']} "
            f"| {_display_score(original.get('rank'))} "
            f"| {_display_score(original.get('bm25_score'))} "
            f"| {_display_score(original.get('semantic_distance'))} "
            f"| {_display_score(original.get('rrf_score'))} "
            f"| {_display_score(expanded.get('rank'))} "
            f"| {_display_score(expanded.get('bm25_score'))} "
            f"| {_display_score(expanded.get('semantic_distance'))} "
            f"| {_display_score(expanded.get('rrf_score'))} "
            f"| {_display_score(candidate['ranking_score'])} |"
        )
    return lines


def render_report(results: dict[str, Any]) -> str:
    lines = [
        "# Candidate-Preserving Query Expansion Ablation",
        "",
        f"- **Document ID:** `{results['document_id']}`",
        f"- **Source:** `{results['source_filename']}`",
        f"- **Questions:** {results['evaluation_question_count']}",
        f"- **Candidates per query:** top "
        f"{results['retrieval_top_k_per_query']} from original and expanded",
        f"- **Unique indexed chunks:** {results['indexed_chunk_count']}",
        f"- **RRF constant:** {results['rrf_constant']}",
        "",
        "## Overall metrics",
        "",
        "| Strategy | Precision@5 | Recall@5 | MRR | Hit Rate@5 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for strategy in RANKING_STRATEGIES:
        metrics = results["overall_metrics"][strategy]
        lines.append(
            f"| {STRATEGY_LABELS[strategy]} "
            + " ".join(
                f"| {metrics[key]:.4f}"
                for key in METRIC_KEYS
            )
            + " |"
        )

    chosen = best_strategy(results)
    lines.extend([
        "",
        "The recommended strategy is selected by Recall@5 first, then MRR, "
        "Hit Rate@5, and Precision@5 as successive tie-breakers. This "
        "prioritizes the stated goal of preserving relevant-page coverage; "
        "the full metrics expose trade-offs rather than hiding them in a "
        "weighted score.",
        "",
        f"**Measured recommendation: {STRATEGY_LABELS[chosen]}.**",
        "",
        "## Per-question rankings",
        "",
        "Each cell lists retrieved page numbers in chunk-ranked top-five "
        "order; a page can repeat for distinct chunks. "
        "Full ranked candidates and mode-specific scores follow below and "
        "are also included in the JSON results.",
        "",
        "| ID | Expected pages | Max-RRF pages | Sum-RRF pages | "
        "Original-primary pages |",
        "| ---: | --- | --- | --- | --- |",
    ])

    for question in results["question_results"]:
        strategy_results = question["strategy_results"]
        lines.append(
            f"| {question['question_id']} "
            f"| {question['expected_pages']} "
            f"| {[item['page'] for item in strategy_results[MAX_RRF_STRATEGY]['top_5']]} "
            f"| {[item['page'] for item in strategy_results[SUM_RRF_STRATEGY]['top_5']]} "
            f"| {[item['page'] for item in strategy_results[ORIGINAL_PRIMARY_STRATEGY]['top_5']]} |"
        )

    lines.extend(["", "## Per-question candidate ranking scores", ""])
    for question in results["question_results"]:
        lines.extend([
            f"### Q{question['question_id']}: {question['topic']}",
            "",
            f"**Expected pages:** {question['expected_pages']}",
            "",
        ])
        for strategy in RANKING_STRATEGIES:
            evaluation = question["strategy_results"][strategy]
            lines.extend([
                f"#### {STRATEGY_LABELS[strategy]}",
                "",
                f"Metrics: `{evaluation['metrics']}`",
                "",
            ])
            lines.extend(_chunks_table(evaluation["ranked_candidates"]))
            lines.append("")

    lines.extend(["## Q24 and Q28 details", ""])
    for question_id in (24, 28):
        question = next(
            item
            for item in results["question_results"]
            if item["question_id"] == question_id
        )
        lines.extend([
            f"### Q{question_id}: {question['topic']}",
            "",
            f"**Question:** {question['question']}",
            "",
            f"**Expected pages:** {question['expected_pages']}",
            "",
            f"**Original-query candidate IDs:** "
            f"{[item['chunk_id'] for item in question['original_candidates']]}",
            "",
            f"**Expanded-query candidate IDs:** "
            f"{[item['chunk_id'] for item in question['expanded_candidates']]}",
            "",
            f"**Merged unique candidates:** {question['merged_candidate_count']}",
            "",
        ])
        for strategy in RANKING_STRATEGIES:
            evaluation = question["strategy_results"][strategy]
            lines.extend([
                f"#### {STRATEGY_LABELS[strategy]}",
                "",
                f"Metrics: `{evaluation['metrics']}`; top-five pages: "
                f"{[item['page'] for item in evaluation['top_5']]}",
                "",
            ])

    lines.extend([
        "## Method and interpretation",
        "",
        "Original and expanded queries are retrieved independently using the "
        "existing hybrid retriever and the same document ID, Chroma "
        "collection, embedding model, BM25, RRF constant, and top-five "
        "candidate cutoff. Candidates are joined by their unique ChromaDB "
        "chunk IDs, not page numbers. The retriever response does not expose "
        "IDs, so the evaluator maps each returned page/chunk-index pair to "
        "the indexed ID after verifying those metadata pairs are unique; "
        "ambiguous mappings stop the run.",
        "",
        "- **Maximum RRF:** sort by the higher of the original and expanded "
        "RRF scores for each candidate.",
        "- **Sum RRF:** sort by the sum of the two mode-specific RRF scores; "
        "a missing mode contributes zero.",
        "- **Original-primary:** sort by original RRF; expanded RRF breaks "
        "ties. Candidates found only by expansion receive original score "
        "zero, so they cannot displace a positive-scoring original candidate "
        "unless it is tied at zero.",
        "- **Metrics:** page-level, using unique pages among each strategy's "
        "top five merged candidates and the existing expected-page labels.",
        "",
        "The candidate union retains original-query candidates before "
        "ranking. Top-five metrics can still decrease if a ranking strategy "
        "places an original-query relevant candidate below rank five.",
        "",
        "No Groq API was called, and production retrieval code or benchmark "
        "artifacts were not modified.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare candidate-preserving ranking strategies for original "
            "and expanded query results."
        )
    )
    parser.add_argument(
        "--document-id",
        required=True,
        help="Chroma document ID for the indexed 1706.03762v7.pdf source.",
    )
    args = parser.parse_args()

    if RESULTS_FILE.exists() or REPORT_FILE.exists():
        raise FileExistsError(
            "Candidate-preserving benchmark output already exists; refusing "
            "to overwrite prior results."
        )

    results = run_candidate_preserving_ablation(
        document_id=args.document_id,
        test_cases=load_test_cases(),
        collection=collection,
    )
    report = render_report(results)

    with open(RESULTS_FILE, "x", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
        file.write("\n")
    with open(REPORT_FILE, "x", encoding="utf-8") as file:
        file.write(report)

    print(f"Evaluated questions: {results['evaluation_question_count']}")
    print(f"Document ID: {results['document_id']}")
    for strategy in RANKING_STRATEGIES:
        values = results["overall_metrics"][strategy]
        print(
            f"{STRATEGY_LABELS[strategy]}: "
            + ", ".join(
                f"{METRIC_LABELS[key]}={values[key]:.4f}"
                for key in METRIC_KEYS
            )
        )
    print(f"Recommended strategy: {STRATEGY_LABELS[best_strategy(results)]}")
    print(f"JSON results: {RESULTS_FILE}")
    print(f"Markdown report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
