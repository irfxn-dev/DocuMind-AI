"""Build evidence-preserving answer context from retrieved chunks.

Retrieval returns a small set of diverse chunks (one per page by default).
That is good for ranking, but chunk boundaries often split formulas, tables,
lists, and sentences. This module expands those chunks for answer generation:

* the highest-ranked retrieved page is included in full, because it usually
  contains the answer and related definitions, tables, or footnotes;
* if the retrieved page immediately following that page is also selected,
  its chunks up to and including the retrieved chunk are included, so a
  sentence or table that continues across the page boundary stays intact;
* every other retrieved page contributes its retrieved chunk(s).

Ranking in ``retrieval_service`` is left untouched, and the context is kept
within a character budget so generation stays bounded on local models. Pages
remain in retrieval-priority order in the prompt: the most relevant evidence
must be read first by small local models, while each explicit ``Page N`` label
still preserves citation identity.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence


MAX_CONTEXT_CHARS = 10_000
MIN_OVERLAP_CHARS = 24
MAX_OVERLAP_CHARS = 800

_SUMMARY_FRONT_FOOTNOTE_RE = re.compile(
    r"(?:equal contribution|author(?:s)? contributions?|corresponding author|"
    r"contributed equally|listing order is random|work (?:performed|done) "
    r"while at)",
    flags=re.IGNORECASE,
)
_SUMMARY_LEGAL_NOTICE_RE = re.compile(
    r"(?:^|(?<=[.!?]))\s*[^.!?]{0,180}\b(?:grants?\s+permission|"
    r"permission\s+to\s+reproduce|all\s+rights\s+reserved|"
    r"reproduce\s+the\s+(?:tables?|figures?)|"
    r"journalistic\s+or\s+scholarly\s+works?)\b[^.!?]*[.!?]?",
    flags=re.IGNORECASE,
)
_SUMMARY_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)
_SUMMARY_BACKMATTER_RE = re.compile(
    r"(?:^|(?<=[.!?]))\s*(?:Acknowledg(?:e)?ments?|ACKNOWLEDG(?:E)?MENTS?|"
    r"References|REFERENCES|Bibliography|BIBLIOGRAPHY)\b"
)
_SUMMARY_AUTHOR_FOOTNOTE_RE = re.compile(
    r"(?:^|\s)(?:[∗*†‡]\s*)?(?:Equal contribution|Author(?:s)? contributions?|"
    r"Corresponding author|Contributed equally|Listing order is random|"
    r"Work (?:performed|done) while at)\b",
    flags=re.IGNORECASE,
)
_SUMMARY_FRONT_MARKER_RE = re.compile(r"[∗*†‡]")
_SUMMARY_ABSTRACT_RE = re.compile(r"\b(?:Abstract|ABSTRACT)\b")
_SUMMARY_AFFILIATION_RE = re.compile(
    r"\b(?:University|Universit\w*|Institute|Institut|Department|Laboratory|"
    r"Laboratories|College|School|Center|Centre|Academy|Faculty|Google|"
    r"Microsoft|Facebook|Meta|Amazon|OpenAI|DeepMind|IBM|NVIDIA|Research|"
    r"Brain)\b"
)
_SUMMARY_INLINE_HEADING_RE = re.compile(
    r"(?:^|[.!?]\s+)(\d{1,2}\.?\s+[A-Z][A-Za-z-]*(?:\s+[A-Z][A-Za-z-]*){0,5})"
)


def _is_representative_summary(retrieved: Sequence[dict[str, Any]]) -> bool:
    return any(
        isinstance(chunk, dict)
        and (
            chunk.get("representative") is True
            or chunk.get("retrieval_mode") == "representative_summary"
        )
        for chunk in retrieved
    )


def _strip_summary_first_page_authors(text: str, *, had_email: bool) -> str:
    """Keep the paper title and abstract while dropping the author block.

    First pages of academic PDFs often flatten the title, authors,
    affiliations, and email addresses into one long line between the legal
    notice and the abstract. That metadata is noise for a summary; keep the
    title (when it can be separated) and everything from the abstract on.
    """
    abstract_match = _SUMMARY_ABSTRACT_RE.search(text)
    if abstract_match is None:
        return text
    before_abstract = text[:abstract_match.start()].strip()
    abstract_tail = text[abstract_match.start():]
    if not before_abstract:
        return abstract_tail
    has_author_signal = bool(
        _SUMMARY_FRONT_MARKER_RE.search(before_abstract)
        or had_email
        or _SUMMARY_AFFILIATION_RE.search(before_abstract)
        or len(before_abstract) > 180
    )
    if not has_author_signal:
        return before_abstract + "\n\n" + abstract_tail

    title = ""
    lines = [line.strip() for line in before_abstract.splitlines() if line.strip()]
    if len(lines) > 1 and len(lines[0]) <= 140:
        title = lines[0]
    else:
        marker = _SUMMARY_FRONT_MARKER_RE.search(before_abstract)
        if marker is not None:
            head_words = before_abstract[:marker.start()].strip().split()
            # In flattened text the first superscript marker follows the
            # first author's name, which in turn follows the title.
            if len(head_words) > 4:
                title = " ".join(head_words[:-2])
            elif head_words:
                title = " ".join(head_words)
        elif len(before_abstract) <= 120 and not had_email:
            title = before_abstract
    if title:
        return title + "\n\n" + abstract_tail
    return abstract_tail


def _clean_summary_page_text(text: str, page: int) -> str:
    """Remove legal, author-footnote, and back-matter boilerplate for summaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    cleaned = _SUMMARY_LEGAL_NOTICE_RE.sub(" ", cleaned)
    had_email = bool(_SUMMARY_EMAIL_RE.search(cleaned))
    if had_email:
        cleaned = _SUMMARY_EMAIL_RE.sub(" ", cleaned)
    if page == 1:
        cleaned = _strip_summary_first_page_authors(
            cleaned,
            had_email=had_email,
        )
        footnote = _SUMMARY_AUTHOR_FOOTNOTE_RE.search(cleaned)
        if footnote is not None and footnote.start() > 0:
            cleaned = cleaned[:footnote.start()]
    backmatter = _SUMMARY_BACKMATTER_RE.search(cleaned)
    if backmatter is not None and backmatter.start() > 0:
        cleaned = cleaned[:backmatter.start()]
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(" \n\t∗*†‡")


def _page_number(chunk: dict[str, Any]) -> int | None:
    page = chunk.get("page")
    if isinstance(page, bool) or not isinstance(page, int):
        return None
    return page if page > 0 else None


def _chunk_index(chunk: dict[str, Any]) -> int | None:
    index = chunk.get("chunk_index")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return None
    return index


def _find_overlap(previous: str, current: str) -> int:
    max_size = min(len(previous), len(current), MAX_OVERLAP_CHARS)
    for size in range(max_size, MIN_OVERLAP_CHARS - 1, -1):
        if previous.endswith(current[:size]):
            return size
    return 0


def merge_page_chunks(chunks: Sequence[dict[str, Any]]) -> str:
    """Merge same-page chunk texts in chunk order, removing chunk overlap."""
    ordered = sorted(
        (
            chunk
            for chunk in chunks
            if isinstance(chunk, dict)
            and isinstance(chunk.get("text"), str)
            and chunk["text"].strip()
        ),
        key=lambda chunk: (
            _chunk_index(chunk) if _chunk_index(chunk) is not None else 0
        ),
    )

    merged = ""
    for chunk in ordered:
        text = chunk["text"].strip()
        if not merged:
            merged = text
            continue
        overlap = _find_overlap(merged, text)
        if overlap:
            merged = merged + text[overlap:]
        else:
            merged = merged + "\n" + text
    return merged.strip()


def _get_collection():
    from services import vector_service

    return vector_service.collection


def _load_document_chunks(
    document_id: str,
    selected_pages: set[int],
    collection: Any = None,
) -> dict[int, list[dict[str, Any]]]:
    active_collection = collection if collection is not None else _get_collection()
    stored = active_collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"],
    )
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []

    by_page: dict[int, list[dict[str, Any]]] = {}
    for text, metadata in zip(documents, metadatas):
        if not isinstance(metadata, dict) or not isinstance(text, str):
            continue
        if metadata.get("document_id") != document_id:
            continue
        page = _page_number(metadata)
        if page is None or page not in selected_pages:
            continue
        entry = {
            "text": text,
            "page": page,
            "chunk_index": metadata.get("chunk_index"),
        }
        notes = metadata.get("extraction_notes")
        if isinstance(notes, str) and notes.strip():
            entry["extraction_notes"] = notes.strip()
        by_page.setdefault(page, []).append(entry)
    return by_page


def _page_extraction_notes(chunks: Sequence[dict[str, Any]]) -> list[str]:
    notes: list[str] = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        raw_notes = chunk.get("extraction_notes")
        if isinstance(raw_notes, str):
            raw_notes = [
                part.strip()
                for part in raw_notes.split("|")
                if part.strip()
            ]
        if not isinstance(raw_notes, (list, tuple)):
            continue
        for note in raw_notes:
            text = str(note).strip()
            if text and text not in notes:
                notes.append(text)
    return notes


def _summary_page_evidence_chunks(
    page: int,
    *,
    top_page: int,
    retrieved: list[dict[str, Any]],
    stored: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Choose summary evidence: first page in full, continuations elsewhere."""
    if not stored:
        return list(retrieved)

    by_index: dict[int, dict[str, Any]] = {}
    for chunk in stored:
        index = _chunk_index(chunk)
        if index is not None:
            by_index.setdefault(index, chunk)
    if not by_index:
        return list(stored)

    if page == top_page:
        # Page one is cleaned later (legal notice, author block, footnotes),
        # so start from all of its stored chunks.
        return [by_index[index] for index in sorted(by_index)]

    base_indexes = {
        index
        for index in (_chunk_index(chunk) for chunk in retrieved)
        if index is not None and index in by_index
    }
    extra_indexes: set[int] = set()
    for chunk in retrieved:
        extra = chunk.get("representative_section_indexes")
        if not isinstance(extra, (list, tuple)):
            continue
        for index in extra:
            if (
                isinstance(index, int)
                and not isinstance(index, bool)
                and index in by_index
            ):
                extra_indexes.add(index)
    selected_indexes = base_indexes | extra_indexes
    if not selected_indexes:
        return list(retrieved)

    # Include the chunk immediately after each selected section anchor so
    # sentences, lists, and major sections that cross a chunk boundary stay
    # intact in the representative summary context.
    expanded = set(selected_indexes)
    for index in selected_indexes:
        following = index + 1
        if following in by_index:
            expanded.add(following)

    selected: list[dict[str, Any]] = []
    for index in sorted(expanded):
        chunk = by_index.get(index)
        if chunk is None:
            continue
        if (
            index in extra_indexes
            and index not in base_indexes
            and (index - 1) not in expanded
        ):
            # The extra section anchor starts after an omitted gap; drop
            # the tail of the previous section and start at its heading.
            text = chunk.get("text")
            if isinstance(text, str):
                heading = _SUMMARY_INLINE_HEADING_RE.search(text)
                if heading is not None and heading.start(1) > 0:
                    chunk = dict(chunk)
                    chunk["text"] = text[heading.start(1):]
        selected.append(chunk)
    return selected or list(retrieved)


def _page_evidence_chunks(
    page: int,
    *,
    top_page: int,
    retrieved: list[dict[str, Any]],
    stored: list[dict[str, Any]],
    representative_summary: bool = False,
) -> list[dict[str, Any]]:
    """Choose the chunks of one page that support answer generation."""
    if not stored:
        return list(retrieved)

    if representative_summary:
        return _summary_page_evidence_chunks(
            page,
            top_page=top_page,
            retrieved=retrieved,
            stored=stored,
        )

    by_index: dict[int, dict[str, Any]] = {}
    for chunk in stored:
        index = _chunk_index(chunk)
        if index is not None:
            by_index.setdefault(index, chunk)

    retrieved_indexes = sorted(
        {
            index
            for index in (_chunk_index(chunk) for chunk in retrieved)
            if index is not None
        }
    )

    if page == top_page:
        return list(stored)

    if page == top_page + 1 and retrieved_indexes:
        # The page immediately after the best-matching page may continue a
        # sentence, table, or formula that began on the best-matching page.
        last_needed = max(retrieved_indexes)
        prefix = [
            by_index[index]
            for index in sorted(by_index)
            if index <= last_needed
        ]
        if prefix:
            return prefix

    if not retrieved_indexes:
        return list(retrieved)

    selected = [by_index[index] for index in retrieved_indexes if index in by_index]
    return selected or list(retrieved)


def load_document_pages(
    document_id: str,
    *,
    collection: Any = None,
    max_chars: int = 200_000,
) -> list[dict[str, Any]]:
    """Load same-document page evidence for claim verification.

    The Chroma query is filtered by ``document_id`` and every returned
    metadata record is checked again so a foreign document can never be
    used as evidence even if a collection/filter misbehaves.
    """
    if not isinstance(document_id, str) or not document_id.strip():
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    active_collection = collection if collection is not None else _get_collection()
    stored = active_collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"],
    )
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []
    by_page: dict[int, list[dict[str, Any]]] = {}
    for text, metadata in zip(documents, metadatas):
        if not isinstance(metadata, dict) or not isinstance(text, str):
            continue
        if metadata.get("document_id") != document_id:
            continue
        page = _page_number(metadata)
        if page is None:
            continue
        entry: dict[str, Any] = {
            "text": text,
            "page": page,
            "chunk_index": metadata.get("chunk_index"),
            "document_id": document_id,
        }
        notes = metadata.get("extraction_notes")
        if isinstance(notes, str) and notes.strip():
            entry["extraction_notes"] = notes.strip()
        by_page.setdefault(page, []).append(entry)

    pages: list[dict[str, Any]] = []
    used_chars = 0
    for page in sorted(by_page):
        chunks = by_page[page]
        merged = merge_page_chunks(chunks)
        if not merged:
            continue
        block_size = len(merged) + (2 if pages else 0)
        if used_chars + block_size > max_chars:
            remaining = max_chars - used_chars
            if remaining <= 0:
                break
            merged = merged[:remaining]
            block_size = len(merged) + (2 if pages else 0)
            if not merged.strip():
                break
        entry = {
            "page": page,
            "text": merged,
            "document_id": document_id,
        }
        notes = _page_extraction_notes(chunks)
        if notes:
            entry["extraction_notes"] = notes
        pages.append(entry)
        used_chars += block_size
    return pages


def build_grounded_context(
    document_id: str,
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    collection: Any = None,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> tuple[str, list[dict[str, Any]]]:
    """Expand retrieved chunks into evidence-preserving pages for generation.

    Pages are prioritised by retrieval rank for the character budget, then
    emitted in retrieval-priority order so the answer model reads the strongest
    evidence first. Returns ``(context_text, page_entries)`` where every page entry
    contains the merged page text used as evidence.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    if not document_id or not document_id.strip():
        return "", []

    retrieved = [
        chunk
        for chunk in (retrieved_chunks or [])
        if isinstance(chunk, dict) and isinstance(chunk.get("text"), str)
    ]
    page_order: list[int] = []
    retrieved_by_page: dict[int, list[dict[str, Any]]] = {}
    for chunk in retrieved:
        page = _page_number(chunk)
        if page is None:
            continue
        if page not in retrieved_by_page:
            page_order.append(page)
            retrieved_by_page[page] = []
        retrieved_by_page[page].append(chunk)

    if not page_order:
        return "", []

    selected_pages = set(page_order)
    try:
        loaded_by_page = _load_document_chunks(
            document_id,
            selected_pages,
            collection=collection,
        )
    except Exception:
        loaded_by_page = {}

    top_page = page_order[0]
    representative_summary = _is_representative_summary(retrieved)
    page_texts: dict[int, str] = {}
    page_notes: dict[int, list[str]] = {}
    for page in page_order:
        evidence_chunks = _page_evidence_chunks(
            page,
            top_page=top_page,
            retrieved=retrieved_by_page.get(page, []),
            stored=loaded_by_page.get(page) or [],
            representative_summary=representative_summary,
        )
        merged = merge_page_chunks(evidence_chunks)
        if representative_summary:
            merged = _clean_summary_page_text(merged, page)
        if merged:
            page_texts[page] = merged
            notes = _page_extraction_notes(evidence_chunks)
            if notes:
                page_notes[page] = notes

    included: list[tuple[int, str, list[str]]] = []
    used_chars = 0
    for page in page_order:
        text = page_texts.get(page)
        if not text:
            continue
        header = f"Page {page}:\n"
        block_size = len(header) + len(text)
        separator_size = 2 if included else 0
        if included and used_chars + separator_size + block_size > max_chars:
            continue
        if not included and block_size > max_chars:
            available = max_chars - len(header)
            if available <= 0:
                break
            text = text[:available]
            block_size = len(header) + len(text)
        included.append((page, text, list(page_notes.get(page, []))))
        used_chars += separator_size + block_size

    pages: list[dict[str, Any]] = []
    for page, text, notes in included:
        entry: dict[str, Any] = {"page": page, "text": text}
        if notes:
            entry["extraction_notes"] = notes
        pages.append(entry)
    context = "\n\n".join(
        f"Page {page}:\n{text}" for page, text, _notes in included
    )
    return context, pages


def list_context_pages(pages: Iterable[dict[str, Any]]) -> list[int]:
    """Return sorted positive page numbers from context page entries."""
    return sorted(
        {
            page
            for page in (_page_number(entry) for entry in pages)
            if page is not None
        }
    )
