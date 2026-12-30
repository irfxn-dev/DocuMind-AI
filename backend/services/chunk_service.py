from typing import Any, Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter


from services.settings import settings, validate_chunk_configuration


def split_text_into_chunks(
    pages: Sequence[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict[str, Any]]:
    chunk_size = settings.chunk_size if chunk_size is None else chunk_size
    chunk_overlap = (
        settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    )
    validate_chunk_configuration(chunk_size, chunk_overlap)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    all_chunks = []
    next_chunk_index_by_page: dict[int, int] = {}

    for page in pages:
        page_text = page["text"]
        text_chunks = splitter.split_text(page_text)
        page_number = page["page"]
        first_chunk_index = next_chunk_index_by_page.get(page_number, 0)
        extraction_notes = [
            str(note)
            for note in (page.get("layout_notes") or [])
            if str(note).strip()
        ]

        for offset, chunk in enumerate(text_chunks):
            all_chunks.append({
                "text": chunk,
                "page": page_number,
                "chunk_index": first_chunk_index + offset,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "extraction_notes": list(extraction_notes),
            })
        next_chunk_index_by_page[page_number] = (
            first_chunk_index + len(text_chunks)
        )

    return all_chunks