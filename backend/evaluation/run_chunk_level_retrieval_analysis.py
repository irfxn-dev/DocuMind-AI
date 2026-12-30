import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


BASE_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).parent
DATASET_FILE = EVALUATION_DIR / "answer_test_cases.json"
RESULTS_FILE = EVALUATION_DIR / "chunk_level_retrieval_analysis_results.json"
REPORT_FILE = EVALUATION_DIR / "chunk_level_retrieval_analysis_report.md"
sys.path.insert(0, str(BASE_DIR))

from evaluation.chunk_level_retrieval_analysis import (  # noqa: E402
    ANALYSIS_RANK_CUTOFF,
    EXPANDED_QUERY_MODE,
    ORIGINAL_QUERY_MODE,
    SMALL_CHUNK_OVERLAP,
    SMALL_CHUNK_SIZE,
    run_chunk_level_analysis,
)
from evaluation.retrieval_evaluation import METRIC_KEYS  # noqa: E402
from services.vector_service import collection, embedding_function  # noqa: E402


METRIC_LABELS = {
    "precision_at_5": "Precision@5",
    "recall_at_5": "Recall@5",
    "mrr": "MRR",
    "hit_rate_at_5": "Hit Rate@5",
}


def load_test_cases() -> list[dict[str, Any]]:
    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        cases = json.load(file)
    if not isinstance(cases, list):
        raise ValueError("Answer test case dataset must be a JSON list")
    return cases


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _render_ranked_chunks(
    chunks: Sequence[Mapping[str, Any]],
    expected_pages: Sequence[int],
    small: bool = False,
) -> list[str]:
    if small:
        headings = (
            "| Rank | Small chunk | Page/index | BM25 | Cosine distance | "
            "RRF | Expected page | Excerpt |"
        )
        separator = (
            "| ---: | --- | --- | ---: | ---: | ---: | --- | --- |"
        )
    else:
        headings = (
            "| RRF rank | Chunk ID | Page/index | BM25 rank | Semantic "
            "rank | BM25 score | Cosine distance | RRF | Expected page | "
            "Excerpt |"
        )
        separator = (
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | "
            "--- | --- |"
        )
    lines = [headings, separator]
    for chunk in chunks:
        label = "yes" if chunk["page"] in expected_pages else "no"
        excerpt = _cell(chunk.get("text_excerpt", ""))
        if small:
            distance = chunk.get("semantic_distance")
            distance_text = (
                f"{distance:.4f}" if distance is not None else "-"
            )
            lines.append(
                f"| {chunk['rank']} | `{chunk['chunk_id']}` "
                f"| {chunk['page']}/{chunk['chunk_index']} "
                f"| {chunk['bm25_score']:.4f} "
                f"| {distance_text} "
                f"| {chunk['rrf_score']:.6f} | {label} | {excerpt} |"
            )
        else:
            distance = chunk.get("semantic_distance")
            lines.append(
                f"| {chunk['rank']} | `{chunk['chunk_id']}` "
                f"| {chunk['page']}/{chunk['chunk_index']} "
                f"| {chunk['bm25_rank'] if chunk['bm25_rank'] is not None else '-'} "
                f"| {chunk['semantic_rank'] if chunk['semantic_rank'] is not None else '-'} "
                f"| {chunk['bm25_score']:.4f} "
                f"| {distance:.4f} "
                f"| {chunk['rrf_score']:.6f} | {label} | {excerpt} |"
            )
    return lines


def render_report(results: dict[str, Any]) -> str:
    current = results["current_index"]
    small = results["smaller_chunk_experiment"]
    lines = [
        "# Chunk-Level Retrieval Analysis",
        "",
        f"- **Document ID:** `{results['document_id']}`",
        f"- **Source PDF:** `{results['source_filename']}`",
        f"- **Questions:** {results['evaluation_question_count']}",
        f"- **Embedding model:** `{results['embedding_model']}`",
        f"- **Distance used by Chroma:** {results['semantic_distance_metric']}",
        f"- **RRF constant / evaluation cutoff:** "
        f"{results['rrf_constant']} / top {results['retrieval_top_k']}",
        "",
        "## Existing chunk configuration and index",
        "",
        "The production splitter processes each extracted PDF page separately. "
        "It configures `chunk_overlap=200` but omits `chunk_size`; the runtime "
        "RecursiveCharacterTextSplitter default in this environment is "
        f"{current['runtime_splitter_defaults']['chunk_size']} characters. "
        "The page loop means chunks do not cross PDF page boundaries, and "
        "`chunk_index` restarts on each page.",
        "",
        f"Indexed chunks: **{current['chunk_count']}** across "
        f"**{current['page_count']}** pages; length statistics: "
        f"{current['length_statistics']}.",
        "",
        "| Page | Indexed chunks | Chunk IDs and character lengths |",
        "| ---: | ---: | --- |",
    ]
    for page, count in current["page_chunk_counts"].items():
        ids_and_lengths = [
            f"`{chunk['chunk_id']}` ({chunk['character_count']} chars)"
            for chunk in current["chunk_records"]
            if str(chunk["page"]) == page
        ]
        lines.append(
            f"| {page} | {count} | {', '.join(ids_and_lengths)} |"
        )

    lines.extend([
        "",
        f"Only page(s) with multiple indexed chunks: "
        f"`{current['pages_with_multiple_chunks']}`. Measured exact "
        f"within-page overlaps: `{results['page_reconstruction_overlap_characters']}` "
        "characters. The split between page 2 chunks has 199 exact shared "
        "characters. No indexed chunk spans a page boundary.",
        "",
        "## Existing retrieval: original versus expanded",
        "",
        "These metrics use the existing page-level labels and de-duplicate "
        "repeated pages within each top-five chunk list. The expected-pages "
        "dataset does not label individual chunks, so `expected_page_label` "
        "is a page-derived proxy rather than chunk-level ground truth.",
        "",
        "| Query mode | Precision@5 | Recall@5 | MRR | Hit Rate@5 | "
        "Questions with duplicate pages in top five | Duplicate slots |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode, label in (
        (ORIGINAL_QUERY_MODE, "Original query"),
        (EXPANDED_QUERY_MODE, "Expanded query"),
    ):
        metrics = results["current_retrieval_overall_metrics"][mode]
        duplicates = results["current_duplicate_page_summary_top_5"][mode]
        lines.append(
            f"| {label} "
            + " ".join(f"| {metrics[key]:.4f}" for key in METRIC_KEYS)
            + f" | {duplicates['questions_with_duplicates']} "
            f"| {duplicates['duplicate_slots']} |"
        )

    lines.extend([
        "",
        "## Evaluation-only smaller-chunk experiment",
        "",
        f"The verified page text was reconstructed from indexed chunks by "
        f"removing their measured exact overlaps, then re-split in memory at "
        f"{small['chunk_size']} characters with {small['chunk_overlap']} "
        "characters overlap, preserving page metadata. Nothing was added to "
        "or changed in ChromaDB. The existing all-MiniLM-L6-v2 embedding "
        "function, BM25 tokenization, cosine distance, RRF constant, "
        "document corpus, and page labels were retained. Semantic candidate "
        "pool size followed the production formula, capped at 20 for top-5 "
        "retrieval.",
        "",
        f"Smaller chunks: **{small['small_chunk_count']}**; length "
        f"statistics: `{small['chunk_length_statistics']}`.",
        "",
        "| Chunk/query mode | Precision@5 | Recall@5 | MRR | Hit Rate@5 | "
        "Questions with duplicate pages | Duplicate slots |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode, label in (
        ("original_query", "Smaller / original"),
        ("expanded_query", "Smaller / expanded"),
    ):
        metrics = small["overall_metrics"][mode]
        duplicates = small["duplicate_page_summary_top_5"][mode]
        lines.append(
            f"| {label} "
            + " ".join(f"| {metrics[key]:.4f}" for key in METRIC_KEYS)
            + f" | {duplicates['questions_with_duplicates']} "
            f"| {duplicates['duplicate_slots']} |"
        )

    lines.extend([
        "",
        "### Per-question summary",
        "",
        "| ID | Expected pages | Existing original pages | Existing expanded pages | "
        "Small original pages | Small expanded pages |",
        "| ---: | --- | --- | --- | --- | --- |",
    ])
    small_by_id = {
        question["question_id"]: question
        for question in small["question_results"]
    }
    for question in results["question_results"]:
        smaller = small_by_id[question["question_id"]]
        lines.append(
            f"| {question['question_id']} "
            f"| {question['expected_pages']} "
            f"| {[item['page'] for item in question['original_query']['ranked_top_10_chunks'][:5]]} "
            f"| {[item['page'] for item in question['expanded_query']['ranked_top_10_chunks'][:5]]} "
            f"| {[item['page'] for item in smaller['original_query']['top_10'][:5]]} "
            f"| {[item['page'] for item in smaller['expanded_query']['top_10'][:5]]} |"
        )

    lines.extend([
        "",
        "## Per-question chunk evidence and rankings",
        "",
    ])
    for question in results["question_results"]:
        qid = question["question_id"]
        lines.extend([
            f"### Q{qid}: {question['topic']}",
            "",
            f"**Question:** {question['question']}",
            "",
            f"**Expected pages:** {question['expected_pages']}",
            "",
            f"**Expected answer:** {question['expected_answer']}",
            "",
            "**Indexed chunks on expected pages:**",
            "",
            "| Chunk ID | Page/index | Characters | Expected-answer term coverage | Excerpt |",
            "| --- | --- | ---: | ---: | --- |",
        ])
        for chunk in question["original_query"]["expected_page_chunks"]:
            coverage = chunk["expected_answer_term_coverage"]
            lines.append(
                f"| `{chunk['chunk_id']}` | {chunk['page']}/{chunk['chunk_index']} "
                f"| {chunk['character_count']} "
                f"| {coverage['coverage']:.4f} "
                f"| {_cell(chunk['text_excerpt'])} |"
            )

        for mode, label in (
            (ORIGINAL_QUERY_MODE, "Existing original-query top five"),
            (EXPANDED_QUERY_MODE, "Existing expanded-query top five"),
        ):
            lines.extend(["", f"**{label}:**", ""])
            lines.extend(_render_ranked_chunks(
                question[mode]["ranked_top_10_chunks"][:5],
                question["expected_pages"],
            ))

        smaller_question = small_by_id[qid]
        for mode, label in (
            ("original_query", "Smaller original-query top five"),
            ("expanded_query", "Smaller expanded-query top five"),
        ):
            lines.extend(["", f"**{label}:**", ""])
            lines.extend(_render_ranked_chunks(
                smaller_question[mode]["top_10"][:5],
                question["expected_pages"],
                small=True,
            ))
        lines.append("")

    lines.extend(["## Q24 and Q28 focused findings", ""])
    current_chunks_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in current["chunk_records"]
    }
    for qid in (24, 28):
        question = next(
            item for item in results["question_results"]
            if item["question_id"] == qid
        )
        lines.extend([
            f"### Q{qid}",
            "",
            f"**Expected answer:** {question['expected_answer']}",
            "",
        ])
        for mode, label in (
            (ORIGINAL_QUERY_MODE, "Original query"),
            (EXPANDED_QUERY_MODE, "Expanded query"),
        ):
            lines.extend([
                f"**{label} top-ten ranking:**",
                "",
            ])
            lines.extend(_render_ranked_chunks(
                question[mode]["ranked_top_10_chunks"],
                question["expected_pages"],
            ))
            lines.append("")

        for chunk in question["original_query"]["expected_page_chunks"]:
            lines.extend([
                f"**Full indexed evidence chunk** "
                f"`{chunk['chunk_id']}` (page {chunk['page']}, "
                f"{chunk['character_count']} characters):",
                "",
                "```text",
                current_chunks_by_id[chunk["chunk_id"]]["full_text"],
                "```",
                "",
            ])

        smaller_question = small_by_id[qid]
        for mode, label in (
            ("original_query", "Smaller/original"),
            ("expanded_query", "Smaller/expanded"),
        ):
            small_result = smaller_question[mode]
            ranked_relevant = [
                chunk for chunk in small_result["top_10"]
                if chunk["page"] in question["expected_pages"]
            ]
            lines.extend([
                f"**{label} small chunks on expected pages in top ten:** "
                f"{[(item['rank'], item['chunk_id'], item['page'], item['chunk_index'], round(item['rrf_score'], 6)) for item in ranked_relevant]}",
                "",
                "**Highest expected-answer term coverage among smaller "
                "chunks on expected pages:**",
                "",
                "| Small chunk | Page/index | Characters | Term coverage | Excerpt |",
                "| --- | --- | ---: | ---: | --- |",
            ])
            best_coverage = sorted(
                small_result["expected_page_chunks"],
                key=lambda item: (
                    item["expected_answer_term_coverage"]["coverage"],
                    -item["chunk_index"],
                ),
                reverse=True,
            )[:5]
            for chunk in best_coverage:
                lines.append(
                    f"| `{chunk['chunk_id']}` "
                    f"| {chunk['page']}/{chunk['chunk_index']} "
                    f"| {chunk['character_count']} "
                    f"| {chunk['expected_answer_term_coverage']['coverage']:.4f} "
                    f"| {_cell(chunk['text_excerpt'])} |"
                )
            lines.append("")

    lines.extend([
        "## Findings and limitations",
        "",
        "- Expected-page labels identify relevant pages, not relevant "
        "individual chunks. Consequently, page hits and lexical "
        "expected-answer term coverage are proxies; they do not prove a "
        "chunk is semantically sufficient to answer a question.",
        "- Current indexed chunks are page-bounded. Q24 and Q28 evidence is "
        "not split across current chunk boundaries: each expected page has "
        "one indexed chunk containing the cited answer material.",
        "- The smaller-chunk experiment is an in-memory re-split and a "
        "retrieval proxy. Its embeddings are computed with the existing "
        "embedding function and cosine distance; it does not measure a "
        "re-indexed production collection or changed PDF extraction.",
        "- Smaller chunks create more candidates and can increase duplicate "
        "page occupancy in top five. Compare the duplicate-slot rates and "
        "per-question rankings before considering any production change.",
        "- `expected_answer_term_coverage` is a transparent lexical "
        "diagnostic only; paraphrases and tokenization affect it.",
        "- No Groq requests were made. Production chunking, retrieval, "
        "embeddings, labels, and existing benchmark artifacts were not "
        "modified.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze chunk-level retrieval for an explicitly selected "
            "indexed document."
        )
    )
    parser.add_argument(
        "--document-id",
        default=os.getenv("DOCUMIND_DOCUMENT_ID"),
        help="Indexed ChromaDB document ID (or DOCUMIND_DOCUMENT_ID)",
    )
    args = parser.parse_args()
    if not args.document_id or not args.document_id.strip():
        parser.error("--document-id or DOCUMIND_DOCUMENT_ID is required")

    if RESULTS_FILE.exists() or REPORT_FILE.exists():
        raise FileExistsError(
            "Chunk-level analysis output already exists; refusing to "
            "overwrite prior artifacts."
        )

    results = run_chunk_level_analysis(
        document_id=args.document_id,
        test_cases=load_test_cases(),
        collection=collection,
        embedding_function=embedding_function,
    )
    report = render_report(results)
    with open(RESULTS_FILE, "x", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
        file.write("\n")
    with open(REPORT_FILE, "x", encoding="utf-8") as file:
        file.write(report)

    print(f"Analyzed questions: {results['evaluation_question_count']}")
    print(f"Document: {results['document_id']}")
    print(
        "Current page-based metrics:",
        json.dumps(results["current_retrieval_overall_metrics"], indent=2),
    )
    print(
        "Smaller-chunk metrics:",
        json.dumps(
            results["smaller_chunk_experiment"]["overall_metrics"],
            indent=2,
        ),
    )
    print(f"Results: {RESULTS_FILE}")
    print(f"Report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
