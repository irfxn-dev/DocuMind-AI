
import argparse
import os
import sys
import json
from pathlib import Path

# STEP 1: Add backend directory to Python path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

# STEP 2: Import required services
from services.retrieval_service import search_documents
from evaluation_service import evaluate_chunks

# STEP 3: Document ID
parser = argparse.ArgumentParser(
    description="Run legacy chunk evaluation for an explicit document ID"
)
parser.add_argument(
    "--document-id",
    default=os.getenv("DOCUMIND_DOCUMENT_ID"),
    help="Indexed ChromaDB document ID (or DOCUMIND_DOCUMENT_ID)",
)
args = parser.parse_args()
if not args.document_id or not args.document_id.strip():
    parser.error("--document-id or DOCUMIND_DOCUMENT_ID is required")
DOCUMENT_ID = args.document_id

# STEP 4: Evaluation directory
EVALUATION_DIR = Path(__file__).parent

# STEP 5: Load test questions
with open(
    EVALUATION_DIR / "test_questions.json",
    "r",
    encoding="utf-8"
) as f:
    questions = json.load(f)

# STEP 6: Load relevant chunk labels
with open(
    EVALUATION_DIR / "relevant_chunks.json",
    "r",
    encoding="utf-8"
) as f:
    relevance_data = json.load(f)

all_results = []

print("\n===== DOCUMIND AI CHUNK EVALUATION =====")

# STEP 7: Evaluate every question
for test in questions:

    question_id = str(test["id"])
    question = test["question"]

    relevant_ids = relevance_data[question_id]["relevant_chunks"]

    # STEP 8: Retrieve relevant chunks
    retrieved_chunks = search_documents(
        question=question,
        document_id=DOCUMENT_ID,
        top_k=5
    )

    # STEP 9: Display Top 5 Retrieved Chunks
    print("\n--- TOP 5 RETRIEVED CHUNKS ---")
    print("Question:", question)

    for rank, chunk in enumerate(retrieved_chunks, start=1):

        print(
            f"Rank: {rank} | "
            f"Page: {chunk['page']} | "
            f"Chunk: {chunk['chunk_index']} | "
            f"BM25: {chunk['bm25_score']} | "
            f"RRF: {chunk['rrf_score']}"
        )

    # STEP 10: Evaluate retrieval results
    result = evaluate_chunks(
        retrieved_chunks,
        relevant_ids,
        k=5
    )

    result["question_id"] = test["id"]
    result["topic"] = test["topic"]

    all_results.append(result)

    # STEP 11: Display question-wise metrics
    print("\n--- EVALUATION METRICS ---")
    print("Relevant chunks found:", result["relevant_chunks_found"])
    print("Total relevant chunks:", result["total_relevant_chunks"])
    print("Precision@5:", result["precision_at_k"])
    print("Recall@5:", result["recall_at_k"])
    print("MRR:", result["mrr"])


# STEP 12: Calculate average metrics
if all_results:

    count = len(all_results)

    avg_precision = sum(
        r["precision_at_k"] for r in all_results
    ) / count

    avg_recall = sum(
        r["recall_at_k"] for r in all_results
    ) / count

    avg_mrr = sum(
        r["mrr"] for r in all_results
    ) / count

    print("\n===== FINAL CHUNK EVALUATION =====")

    print("Total questions:", count)
    print("Average Precision@5:", round(avg_precision, 3))
    print("Average Recall@5:", round(avg_recall, 3))
    print("Average MRR:", round(avg_mrr, 3))

    # STEP 13: Save evaluation results
    output_file = EVALUATION_DIR / "chunk_evaluation_results.json"

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(all_results, f, indent=4)

    print("\nResults saved successfully!")
    print("Output file:", output_file)

else:

    print("No evaluation questions found.")
