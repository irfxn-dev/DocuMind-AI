import sys
from pathlib import Path

# Add backend folder to Python import path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from services.retrieval_service import search_documents

from evaluation_service import evaluate_chunks

retrieved_chunks = [
    {"page": 1, "chunk_index": 0},
    {"page": 1, "chunk_index": 1},
    {"page": 2, "chunk_index": 0},
    {"page": 3, "chunk_index": 2},
    {"page": 3, "chunk_index": 3}
]

relevant_chunk_ids = {
    (1, 0),
    (2, 0),
    (3, 3)
}

result = evaluate_chunks(
    retrieved_chunks,
    relevant_chunk_ids,
    k=5
)

print("\n===== CHUNK EVALUATION =====")
print(result)
