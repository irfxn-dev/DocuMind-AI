import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping


BASE_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).parent
DATASET_FILE = EVALUATION_DIR / "answer_test_cases.json"
CHUNK_RESULTS_FILE = EVALUATION_DIR / "chunk_level_retrieval_analysis_results.json"
RESULTS_FILE = EVALUATION_DIR / "diversity_retrieval_experiment_results.json"
REPORT_FILE = EVALUATION_DIR / "diversity_retrieval_experiment_report.md"
sys.path.insert(0, str(BASE_DIR))

from evaluation.diversity_retrieval_experiment import (  # noqa: E402
    EXISTING_CHUNK_CONFIG,
    SMALL_CHUNK_CONFIG,
    recommend_configuration,
    run_diversity_retrieval_experiment,
    sha256_file,
)
from services.vector_service import embedding_function  # noqa: E402


CHUNK_CONFIG_LABELS = {
    EXISTING_CHUNK_CONFIG: "Existing chunks (4,000/200)",
    SMALL_CHUNK_CONFIG: "Smaller chunks (1,000/200)",
}
STRATEGY_LABELS = {
    "standard_rrf": "Standard RRF",
    "page_diversity_max_1_per_page": "Page diversity (max 1/page)",
    "page_diversity_max_2_per_page": "Page diversity (max 2/page)",
    "mmr_lambda_0.5": "MMR (lambda=0.5)",
    "mmr_lambda_0.7": "MMR (lambda=0.7)",
    "mmr_lambda_0.9": "MMR (lambda=0.9)",
}
METRIC_KEYS = (
    "precision_at_5",
    "recall_at_5",
    "mrr",
    "hit_rate_at_5",
)
METRIC_LABELS = {
    "precision_at_5": "P@5",
    "recall_at_5": "Recall@5",
    "mrr": "MRR",
    "hit_rate_at_5": "Hit@5",
}


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _pages(ranked: list[dict[str, Any]]) -> list[int]:
    return [int(item["page"]) for item in ranked]


def _format_optional(value: Any, precision: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{precision}f}"


def _score_table(ranked: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Rank | Page/index | Chunk ID | Base RRF rank | Original RRF | "
        "BM25 | Cosine distance | Selection score | MMR relevance | "
        "Max normalized similarity |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: |",
    ]
    for candidate in ranked:
        distance = candidate.get("semantic_distance")
        relevance = candidate.get("normalized_relevance")
        similarity = candidate.get(
            "maximum_normalized_similarity_to_selected"
        )
        lines.append(
            f"| {candidate['selected_rank']} "
            f"| {candidate['page']}/{candidate['chunk_index']} "
            f"| `{candidate['chunk_id']}` "
            f"| {candidate['rrf_rank']} "
            f"| {candidate['rrf_score']:.6f} "
            f"| {candidate['bm25_score']:.4f} "
            f"| {_format_optional(distance)} "
            f"| {candidate['selection_score']:.6f} "
            f"| {_format_optional(relevance)} "
            f"| {_format_optional(similarity)} |"
        )
    return lines


def render_report(results: Mapping[str, Any]) -> str:
    lines = [
        "# Diversity-Aware Retrieval Experiment",
        "",
        f"- **Document:** `{results['source_filename']}`",
        f"- **Document ID:** `{results['document_id']}`",
        f"- **Questions:** {results['evaluation_question_count']}",
        f"- **Embedding model / dimensions:** `{results['embedding_model']}` / "
        f"{results['embedding_dimensions']}",
        f"- **RRF constant:** {results['rrf_constant']}",
        f"- **Candidate pool:** top 10 existing query-expanded RRF candidates "
        "per question and chunk configuration; all strategies rerank the same "
        "pool.",
        "",
        "## Aggregate results",
        "",
        "| Chunk configuration | Strategy | P@5 | Recall@5 | MRR | Hit@5 | "
        "Duplicate slots / 150 | Questions with duplicates | Mean unique pages |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for config_key, config in results["chunk_configurations"].items():
        for strategy_key, metrics in config["strategy_metrics"].items():
            lines.append(
                f"| {CHUNK_CONFIG_LABELS[config_key]} "
                f"| {STRATEGY_LABELS[strategy_key]} "
                + " ".join(
                    f"| {metrics[key]:.4f}"
                    for key in METRIC_KEYS
                )
                + f" | {metrics['duplicate_page_slots']} / "
                f"{metrics['top_5_slots_total']} "
                f"| {metrics['questions_with_duplicate_pages']} "
                f"| {metrics['mean_unique_pages_top_5']:.4f} |"
            )

    recommendation = results["recommendation"]
    lines.extend(["", "## Measured recommendation", ""])
    if recommendation["status"] == "no_strategy_meets_both_conditions":
        lines.extend([
            "No diversity strategy reduced aggregate duplicate-page slots "
            "while preserving the standard-RRF Recall@5 baseline within its "
            "chunk configuration. The evidence does not justify replacing "
            "standard RRF under the stated objective.",
            "",
        ])
    else:
        best = recommendation["best_configuration"]
        lines.extend([
            f"**Best measured trade-off:** "
            f"{CHUNK_CONFIG_LABELS[best['chunk_configuration']]} with "
            f"{STRATEGY_LABELS[best['strategy']]}. It reduces duplicate slots "
            f"by {best['duplicate_slots_reduced']} while matching or exceeding "
            f"that chunk configuration's standard-RRF recall "
            f"({best['recall_at_5']:.4f} vs "
            f"{best['baseline_recall_at_5']:.4f}); MRR is "
            f"{best['mrr']:.4f} and P@5 is "
            f"{best['precision_at_5']:.4f}.",
            "",
            "This selection prioritizes duplicate reduction subject to "
            "non-decreasing recall; it is not a universal production "
            "recommendation.",
            "",
        ])

    lines.extend([
        "## Per-question rankings",
        "",
        "Page lists show the selected top-five chunks (the same page may "
        "appear more than once). Full score-bearing rankings for Q24/Q28 are "
        "shown below; all per-question scores are in the JSON.",
        "",
    ])
    for config_key, config in results["chunk_configurations"].items():
        lines.extend([
            f"### {CHUNK_CONFIG_LABELS[config_key]}",
            "",
            "| ID | Expected | Standard RRF | Page max 1 | Page max 2 | "
            "MMR .5 | MMR .7 | MMR .9 |",
            "| ---: | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for question in config["question_results"]:
            strategies = question["strategies"]
            lines.append(
                f"| {question['question_id']} "
                f"| {question['expected_pages']} "
                f"| {_pages(strategies['standard_rrf']['top_5'])} "
                f"| {_pages(strategies['page_diversity_max_1_per_page']['top_5'])} "
                f"| {_pages(strategies['page_diversity_max_2_per_page']['top_5'])} "
                f"| {_pages(strategies['mmr_lambda_0.5']['top_5'])} "
                f"| {_pages(strategies['mmr_lambda_0.7']['top_5'])} "
                f"| {_pages(strategies['mmr_lambda_0.9']['top_5'])} |"
            )

    lines.extend(["", "## Q24 and Q28", ""])
    for config_key, config in results["chunk_configurations"].items():
        by_id = {
            question["question_id"]: question
            for question in config["question_results"]
        }
        lines.extend([
            f"### {CHUNK_CONFIG_LABELS[config_key]}",
            "",
        ])
        for question_id in (24, 28):
            question = by_id[question_id]
            lines.extend([
                f"#### Q{question_id}: {question['topic']}",
                "",
                f"**Question:** {question['question']}",
                "",
                f"**Expected pages:** {question['expected_pages']}",
                "",
                "| Strategy | P@5 | Recall@5 | MRR | Hit@5 | Duplicate slots | "
                "Top-five selected chunks and scores |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ])
            for strategy_key, strategy in question["strategies"].items():
                metrics = strategy["metrics"]
                selected = ", ".join(
                    f"r{item['selected_rank']} p{item['page']}/"
                    f"{item['chunk_index']} `{item['chunk_id']}` "
                    f"RRF={item['rrf_score']:.6f} "
                    f"sel={item['selection_score']:.5f}"
                    for item in strategy["top_5"]
                )
                lines.append(
                    f"| {STRATEGY_LABELS[strategy_key]} "
                    + " ".join(
                        f"| {metrics[key]:.4f}"
                        for key in METRIC_KEYS
                    )
                    + f" | {metrics['duplicate_page_slots']} "
                    f"| {selected} |"
                )
            lines.extend(["", "Score breakdowns:", ""])
            for strategy_key, strategy in question["strategies"].items():
                lines.extend([
                    f"**{STRATEGY_LABELS[strategy_key]}:**",
                    "",
                ])
                lines.extend(_score_table(strategy["top_5"]))
                lines.append("")

    lines.extend([
        "",
        "## Method",
        "",
        "Standard RRF uses the saved RRF order directly. Page diversity "
        "greedily selects the highest-RRF candidate whose page is below the "
        "one- or two-chunk cap. Over-cap candidates are deferred, not "
        "discarded; if no eligible candidate remains before top five is "
        "filled, the cap is relaxed and the highest-ranked deferred "
        "candidate is selected.",
        "",
        "MMR uses `MMR(c) = lambda * relevance_norm(c) - (1-lambda) * "
        "max_similarity_norm(c, selected)`. Candidate relevance is min-max "
        "normalized RRF within each question's top-ten pool; equal RRF scores "
        "map to relevance 1. Cosine similarity is clipped to [0,1] so "
        "negative and orthogonal similarity contribute zero redundancy. The "
        "first selection has zero redundancy. Exact MMR ties follow the "
        "stable base RRF order (RRF score, original rank, then chunk ID).",
        "",
        "Both chunk configurations use the same question set, expected-page "
        "labels, RRF top-ten candidate-pool size, and top-five evaluation. "
        "The existing chunk candidate data comes from the verified indexed "
        "Experiment C analysis; the smaller candidates are its in-memory "
        "1,000/200 re-split. MMR embeddings were computed from the existing "
        "MiniLM embedding function for candidates only; no experimental "
        "chunks were persisted.",
        "",
        "## Limitations",
        "",
        "- Candidate reranking cannot recover a relevant chunk outside the "
        "shared top-ten RRF pool.",
        "- Ground truth is page-level. Chunk rankings on the same relevant "
        "page count as a hit, even if a particular chunk is not sufficient "
        "to answer the question.",
        "- MMR results depend on the stated per-question min-max RRF "
        "normalization, clipped cosine redundancy, and the 10-candidate "
        "pool; other candidate sizes or normalization rules may change "
        "results.",
        "- Results are from one document and 30 questions and should be "
        "treated as an experiment, not a general retrieval benchmark.",
        "- No Groq calls were made; production retrieval, chunking, and "
        "ChromaDB contents were not changed.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare standard RRF, page-diversity constraints, and MMR over "
            "the verified Experiment C candidate pools."
        )
    )
    parser.add_argument(
        "--source-results",
        type=Path,
        default=CHUNK_RESULTS_FILE,
        help="Verified Experiment C results JSON used as a read-only candidate source.",
    )
    args = parser.parse_args()

    if not args.source_results.is_file():
        raise FileNotFoundError(
            f"Required Experiment C results are missing: {args.source_results}"
        )
    if RESULTS_FILE.exists() or REPORT_FILE.exists():
        raise FileExistsError(
            "Diversity experiment output already exists; refusing to overwrite "
            "previous benchmark artifacts."
        )

    source_results = load_json(args.source_results)
    test_cases = load_json(DATASET_FILE)
    results = run_diversity_retrieval_experiment(
        source_results=source_results,
        test_cases=test_cases,
        embedding_function=embedding_function,
        source_results_sha256=sha256_file(str(args.source_results)),
        dataset_sha256=sha256_file(str(DATASET_FILE)),
    )
    results["recommendation"] = recommend_configuration(results)
    report = render_report(results)
    with open(RESULTS_FILE, "x", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
        file.write("\n")
    with open(REPORT_FILE, "x", encoding="utf-8") as file:
        file.write(report)

    print(f"Evaluated questions: {results['evaluation_question_count']}")
    for config_key, config in results["chunk_configurations"].items():
        print(f"\n{CHUNK_CONFIG_LABELS[config_key]}")
        for strategy_key, metrics in config["strategy_metrics"].items():
            print(
                f"{STRATEGY_LABELS[strategy_key]}: "
                + ", ".join(
                    f"{METRIC_LABELS[key]}={metrics[key]:.4f}"
                    for key in METRIC_KEYS
                )
                + f", duplicate_slots={metrics['duplicate_page_slots']}"
                + f", duplicate_questions="
                f"{metrics['questions_with_duplicate_pages']}"
            )
    print("Recommendation:", json.dumps(results["recommendation"]))
    print(f"Results: {RESULTS_FILE}")
    print(f"Report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
