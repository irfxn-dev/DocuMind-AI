
import chromadb
from chromadb.utils import embedding_functions
from uuid import uuid4
from pathlib import Path

from services.settings import settings, validate_chunk_configuration


# Create persistent ChromaDB storage
BACKEND_DIR = Path(__file__).resolve().parent.parent
client = chromadb.PersistentClient(
    path=str(BACKEND_DIR / "chroma_db")
)


# Load local embedding model
embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)


# Create or access collection
collection = client.get_or_create_collection(
    name="document_chunks",
    embedding_function=embedding_function
)


def _discard_new_document(active_collection, document_id):
    """Best-effort cleanup of a newly created, failed document only."""
    delete = getattr(active_collection, "delete", None)
    if not callable(delete):
        return
    try:
        delete(where={"document_id": document_id})
    except Exception:
        pass


def store_chunks(chunks, filename, verify_storage=False):

    if not chunks:
        return 0

    chunk_configurations = {
        validate_chunk_configuration(
            chunk.get("chunk_size", settings.chunk_size),
            chunk.get("chunk_overlap", settings.chunk_overlap),
        )
        for chunk in chunks
    }
    if len(chunk_configurations) != 1:
        raise ValueError(
            "All chunks in one document must use the same chunking configuration"
        )
    chunk_size, chunk_overlap = chunk_configurations.pop()

    ids = []
    documents = []
    metadatas = []

    document_id = str(uuid4())

    for chunk in chunks:
        text = chunk.get("text")
        page = chunk.get("page")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chunk text must not be empty")
        if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
            raise ValueError("Chunk page must be a positive integer")

        ids.append(str(uuid4()))

        documents.append(text)

        metadata = {
            "document_id": document_id,
            "filename": filename,
            "page": page,
            "chunk_index": chunk["chunk_index"],
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }
        notes = chunk.get("extraction_notes")
        if isinstance(notes, (list, tuple)):
            notes = " | ".join(str(note) for note in notes if str(note).strip())
        if isinstance(notes, str) and notes.strip():
            metadata["extraction_notes"] = notes.strip()
        metadatas.append(metadata)

    try:
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )
        if verify_storage:
            stored = collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            stored_ids = stored.get("ids") or []
            stored_metadatas = stored.get("metadatas") or []
            metadata_matches = (
                len(stored_metadatas) == len(ids)
                and all(
                    isinstance(metadata, dict)
                    and metadata.get("document_id") == document_id
                    for metadata in stored_metadatas
                )
            )
            if len(stored_ids) != len(ids) or not metadata_matches:
                raise RuntimeError(
                    "Stored chunk count or metadata did not match the extracted chunks"
                )
    except Exception:
        if verify_storage:
            _discard_new_document(collection, document_id)
        raise

    return {
        "document_id": document_id,
        "stored_chunks": len(documents)
    }
