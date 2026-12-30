
def evaluate_chunks(
    retrieved_chunks,
    relevant_chunk_ids,
    k=5
):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant_set = {
        tuple(chunk_id)
        for chunk_id in relevant_chunk_ids
    }

    top_chunks = retrieved_chunks[:k]

    retrieved_ids = [
        (chunk["page"], chunk["chunk_index"])
        for chunk in top_chunks
    ]

    # Precision@K
    relevant_found = [
        chunk_id
        for chunk_id in retrieved_ids
        if chunk_id in relevant_set
    ]

    precision = (
        len(relevant_found) / len(top_chunks)
        if top_chunks else 0.0
    )

    # Recall@K
    recall = (
        len(set(relevant_found)) / len(relevant_set)
        if relevant_set else 0.0
    )

    # Mean Reciprocal Rank for this question
    mrr = 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_set:
            mrr = 1 / rank
            break

    return {
        "retrieved_chunks": len(top_chunks),
        "relevant_chunks_found": len(relevant_found),
        "total_relevant_chunks": len(relevant_set),
        "precision_at_k": round(precision, 3),
        "recall_at_k": round(recall, 3),
        "mrr": round(mrr, 3)
    }
