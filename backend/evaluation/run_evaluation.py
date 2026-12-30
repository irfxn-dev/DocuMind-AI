
import argparse
import os
import sys
import json
from pathlib import Path

# STEP 1: Add backend directory to Python path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

# STEP 2: Import retrieval and evaluation services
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
QUESTIONS_FILE = EVALUATION_DIR / "test_questions.json"

with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

# STEP 6: Load relevant chunk labels
RELEVANCE_FILE = EVALUATION_DIR / "relevant_chunks.json"

with open(RELEVANCE_FILE, "r", encoding="utf-8") as file:
    relevance_data = json.load(file)

all_results = []

print("\n======================================")
print("       DOCUMIND AI EVALUATION")
print("======================================")

# STEP 7: Process every evaluation question
for test in questions:

    question_id = str(test["id"])
    question = test["question"]
    topic = test["topic"]

    relevant_ids = relevance_data[question_id]["relevant_chunks"]

    print("\n======================================")
    print(f"QUESTION {question_id}: {topic}")
    print("======================================")
    print("Question:", question)

    # STEP 8: Retrieve Top 5 chunks
    retrieved_chunks = search_documents(
        question=question,
        document_id=DOCUMENT_ID,
        top_k=5
    )

    # STEP 9: Display retrieved chunks
    print("\n--- TOP 5 RETRIEVED CHUNKS ---")

    for rank, chunk in enumerate(retrieved_chunks, start=1):

        print(
            f"Rank: {rank} | "
            f"Page: {chunk['page']} | "
            f"Chunk: {chunk['chunk_index']} | "
            f"BM25: {chunk['bm25_score']} | "
            f"RRF: {chunk['rrf_score']}"
        )

    # STEP 10: Calculate evaluation metrics
    result = evaluate_chunks(
        retrieved_chunks=retrieved_chunks,
        relevant_chunk_ids=relevant_ids,
        k=5
    )

    result["question_id"] = test["id"]
    result["topic"] = topic

    all_results.append(result)

    # STEP 11: Display question-wise results
    print("\n--- QUESTION EVALUATION ---")

    print(
        "Relevant chunks found:",
        result["relevant_chunks_found"]
    )

    print(
        "Total relevant chunks:",
        result["total_relevant_chunks"]
    )

    print(
        "Precision@5:",
        result["precision_at_k"]
    )

    print(
        "Recall@5:",
        result["recall_at_k"]
    )

    print("MRR:", result["mrr"])


# STEP 12: Calculate average evaluation metrics
if all_results:

    total_questions = len(all_results)

    average_precision = sum(
        result["precision_at_k"]
        for result in all_results
    ) / total_questions

    average_recall = sum(
        result["recall_at_k"]
        for result in all_results
    ) / total_questions

    average_mrr = sum(
        result["mrr"]
        for result in all_results
    ) / total_questions

    print("\n======================================")
    print("       FINAL EVALUATION RESULTS")
    print("======================================")

    print("Total questions:", total_questions)

    print(
        "Average Precision@5:",
        round(average_precision, 3)
    )

    print(
        "Average Recall@5:",
        round(average_recall, 3)
    )

    print(
        "Average MRR:",
        round(average_mrr, 3)
    )

    # STEP 13: Save results as JSON
    output_file = (
        EVALUATION_DIR / "chunk_evaluation_results.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(all_results, file, indent=4)

    print("\nEvaluation completed successfully!")
    print("Results saved to:", output_file)

else:

    print("\nNo evaluation questions found.")
