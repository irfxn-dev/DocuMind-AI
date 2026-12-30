
import math
import re
from typing import Any

from rank_bm25 import BM25Okapi
from services.settings import settings
from services.vector_service import collection


# =====================================================
# STEP 1: STOPWORDS
# =====================================================

STOPWORDS = {
    "the", "a", "an", "and", "or", "but",
    "of", "to", "in", "on", "for", "from",
    "is", "are", "was", "were", "be", "been",
    "being", "what", "does", "do", "did",
    "this", "that", "these", "those",
    "it", "its", "we", "our", "they",
    "their", "you", "your", "about", "say",
    "says", "me", "my", "with", "by",
    "as", "at", "which", "who", "how"
}


# =====================================================
# STEP 2: TOKENIZATION
# =====================================================

def tokenize(text: str):

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return [
        word
        for word in words
        if word not in STOPWORDS
    ]


# =====================================================
# STEP 3: QUERY EXPANSION
# =====================================================

# Generic prompt/document words carry little evidence signal on their own.
# Keeping them out of the sufficiency check prevents a question about an
# absent concept from looking "covered" because the paper happens to say
# "paper", "document", "author", or "explain".
_EVIDENCE_GENERIC_TERMS = {
    "why", "many", "much", "explain", "explanation", "describe", "tell",
    "give", "list", "define", "definition", "mean", "meaning", "please",
    "show", "briefly", "paper", "document", "documents", "pdf", "file",
    "article", "text", "research", "study", "survey", "report", "book",
    "manuscript", "uploaded", "provided", "current", "whole", "entire",
    "overview", "summary", "summarize", "summarise", "about", "content",
    "contents", "information", "author", "authors", "writer", "according",
    "discuss", "discusses", "cover", "covers", "say", "says", "state",
}


_COMPARISON_CUE_RE = re.compile(
    r"\b(?:compare[ds]?|comparing|comparison|contrast(?:s|ed|ing)?|versus|"
    r"vs\.?|difference[s]?|differ(?:s|ed|ing)?|distinguish(?:es|ed|ing)?|"
    r"advantages?|disadvantages?|benefits?|drawbacks?|trade-?offs?)\b",
    flags=re.IGNORECASE,
)
_COMPARATIVE_THAN_RE = re.compile(
    r"\b(?:more|less|fewer|greater|smaller|larger|higher|lower|longer|"
    r"shorter|faster|slower|better|worse)\b[^?]{0,80}\bthan\b",
    flags=re.IGNORECASE,
)
_EFFICIENCY_COMPARISON_RE = re.compile(
    r"\b(?:advantages?|disadvantages?|benefits?|drawbacks?|trade-?offs?|"
    r"efficien\w*|faster|slower|shorter|longer|complexity|computational|"
    r"parallel\w*|sequential|path length|cheaper|cost|performance|"
    r"better|worse)\b",
    flags=re.IGNORECASE,
)
_ARCHITECTURE_COMPARISON_EXPANSION = (
    "comparison",
    "difference",
    "table",
    "complexity per layer",
    "sequential operations",
    "path length",
    "parallel",
    "advantages",
    "benefits",
)


def is_comparison_question(question: str) -> bool:
    """Return True for questions that explicitly compare two things."""
    text = question or ""
    if not text.strip():
        return False
    return bool(
        _COMPARISON_CUE_RE.search(text)
        or _COMPARATIVE_THAN_RE.search(text)
    )


# Focus-term filtering is used only to rank/keep retrieval candidates for
# targeted questions. The generic question/comparison vocabulary below carries
# no document-specific meaning, so it is ignored when measuring how much of a
# question a candidate chunk actually covers.
_FOCUS_GENERIC_TERMS = STOPWORDS | _EVIDENCE_GENERIC_TERMS | {
    "compare", "compared", "compares", "comparing", "comparison",
    "contrast", "versus", "vs", "difference", "differences", "differ",
    "different", "between", "advantage", "advantages", "disadvantage",
    "disadvantages", "benefit", "benefits", "drawback", "drawbacks",
    "tradeoff", "tradeoffs", "main", "key", "major", "primary",
    "three", "two", "four", "five", "one", "first", "second", "third",
    "fourth", "fifth", "have", "has", "had", "does", "do", "did", "can",
    "could", "should", "would", "may", "might", "must", "will", "shall",
    "than", "then", "also", "into", "over", "under", "such", "more",
    "less", "most", "least", "use", "uses", "used", "using", "mean",
    "means", "why", "how", "when", "where", "which", "who", "what",
    "that", "this", "these", "those", "with", "from", "for", "and", "or",
    "explain", "explanation", "describe", "tell", "give", "list", "define",
    "it", "its", "their", "there", "here", "because", "caused", "causes",
}
_FRONT_MATTER_FOOTNOTE_RE = re.compile(
    r"(?:equal contribution|author(?:s)? contributions?|corresponding author|"
    r"contributed equally|listing order is random|work (?:performed|done) "
    r"while at)",
    flags=re.IGNORECASE,
)
_BACK_MATTER_START_RE = re.compile(
    r"^\s*(?:references|bibliography)\b",
    flags=re.IGNORECASE,
)
_METADATA_QUESTION_RE = re.compile(
    r"\b(?:affiliations?|acknowledg\w*|funding|emails?|corresponding author|"
    r"references?|bibliograph\w*|citations?|cite|venue|conference|"
    r"authorship|abstract|title|contributors?|"
    r"author\s+(?:names?|list|contributions?)|"
    r"author\s+contributions?)\b|"
    r"\bwho\s+(?:are|were)\s+the\s+authors?\b|"
    r"\b(?:list|names?)\s+of\s+(?:the\s+)?authors?\b|"
    r"\bwho\s+(?:proposed|designed|developed|introduced|invented|created|"
    r"wrote|contributed)\b",
    flags=re.IGNORECASE,
)
_BIBLIOGRAPHY_ENTRY_RE = re.compile(r"\[\d{1,3}\]\s+[A-Z][a-z]{2,}")
_BIBLIOGRAPHY_VENUE_RE = re.compile(
    r"\b(?:Proceedings|Journal|arXiv|preprint|pp\.|pages)\b"
)


def _stem_focus_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[:-len(suffix)]
    return token


def _focus_content_words(question: str) -> list[str]:
    words = re.findall(r"[a-z][a-z0-9]*", (question or "").lower())
    return [
        word for word in words
        if word not in STOPWORDS
        and word not in _EVIDENCE_GENERIC_TERMS
        and word not in _FOCUS_GENERIC_TERMS
    ]


def _focus_terms(question: str) -> list[str]:
    return sorted({
        _stem_focus_token(word)
        for word in _focus_content_words(question)
        if len(word) > 1
    })


def _focus_phrases(question: str) -> list[tuple[str, ...]]:
    sequence = [
        _stem_focus_token(word)
        for word in _focus_content_words(question)
    ]
    phrases: set[tuple[str, ...]] = set()
    for size in (4, 3, 2):
        for start in range(0, len(sequence) - size + 1):
            phrases.add(tuple(sequence[start:start + size]))
    return sorted(phrases, key=lambda item: (-len(item), item))


def _candidate_focus_profile(
    question: str,
    text: str,
) -> tuple[float, int]:
    """Return (focus-term coverage, weighted adjacent focus-phrase score)."""
    terms = _focus_terms(question)
    tokens = re.findall(r"[a-z][a-z0-9]*", (text or "").lower())
    if not terms or not tokens:
        return 0.0, 0
    token_set = set(tokens)
    stems = {_stem_focus_token(token) for token in tokens}
    prefixes = {token[:5] for token in tokens if len(token) >= 5}
    hits = 0
    for term in terms:
        stem = _stem_focus_token(term)
        if (
            term in token_set
            or stem in stems
            or (
                len(stem) >= 4
                and any(
                    len(candidate) >= 4
                    and (candidate.startswith(stem) or stem.startswith(candidate))
                    for candidate in stems
                )
            )
            or (len(stem) >= 5 and stem[:5] in prefixes)
        ):
            hits += 1
    coverage = hits / len(terms)

    if not _focus_phrases(question):
        return coverage, 0
    stemmed_text = " " + " ".join(
        _stem_focus_token(token) for token in tokens
    ) + " "
    phrase_score = 0
    for phrase in _focus_phrases(question):
        needle = " " + " ".join(phrase) + " "
        if needle in stemmed_text:
            phrase_score += max(1, len(phrase) - 1)
    return coverage, phrase_score


def _looks_like_bibliography_chunk(text: str) -> bool:
    """Detect a references-list chunk without flagging citation-heavy tables.

    A results table can contain many bracketed citation labels while still
    being core evidence. Only treat a reference-heavy chunk as back matter
    when it also has bibliography-entry structure (author-style entries after
    ``[n]`` or venue/preprint words).
    """
    if _BACK_MATTER_START_RE.match(text):
        return True
    if not _is_reference_heavy(text):
        return False
    entries = len(_BIBLIOGRAPHY_ENTRY_RE.findall(text))
    return entries >= 2 or bool(_BIBLIOGRAPHY_VENUE_RE.search(text))


def _is_front_or_back_matter(text: str) -> bool:
    if not text or not text.strip():
        return False
    if _FRONT_MATTER_FOOTNOTE_RE.search(text):
        return True
    return _looks_like_bibliography_chunk(text)


def _filter_targeted_candidates(
    question: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop boilerplate and clearly weak distractors for focused questions.

    Broad summary questions never reach this function. Questions explicitly
    about front/back matter (abstract, title, authors, references, etc.) keep
    the existing ranking untouched. When distance metadata is absent
    (legacy/mocked callers), ranking is left untouched apart from obvious
    front/back-matter boilerplate so old callers keep their behavior.
    """
    if not candidates:
        return []
    asks_metadata = bool(_METADATA_QUESTION_RE.search(question or ""))
    if asks_metadata:
        return list(candidates)
    kept: list[dict[str, Any]] = []
    for candidate in candidates:
        text = str(candidate.get("text") or "")
        if _is_front_or_back_matter(text):
            continue
        kept.append(candidate)
    if not kept:
        return candidates

    profiles = [
        _candidate_focus_profile(question, str(candidate.get("text") or ""))
        for candidate in kept
    ]
    comparison = is_comparison_question(question)

    def _finite_distance(candidate: dict[str, Any]) -> float | None:
        distance = candidate.get("distance")
        if (
            isinstance(distance, (int, float))
            and not isinstance(distance, bool)
            and math.isfinite(float(distance))
        ):
            return float(distance)
        return None

    selected: list[tuple[dict[str, Any], tuple[float, int]]] = []
    if comparison:
        max_coverage = max(item[0] for item in profiles)
        max_phrase = max(item[1] for item in profiles)
        min_coverage = max(0.5, max_coverage - 0.12)
        for candidate, profile in zip(kept, profiles):
            coverage, phrase_score = profile
            if max_coverage >= 0.5 and coverage < min_coverage:
                continue
            if max_phrase >= 2 and phrase_score < max(1, 0.5 * max_phrase):
                continue
            selected.append((candidate, profile))
    else:
        selected = list(zip(kept, profiles))

    if not selected:
        return kept

    # Comparison questions already have strong lexical/structural evidence,
    # so allow a slightly wider semantic margin. Other targeted questions are
    # kept tight around the best semantic match to avoid unrelated pages.
    distances = [
        distance
        for candidate, _profile in selected
        if (distance := _finite_distance(candidate)) is not None
    ]
    if not distances:
        return [candidate for candidate, _profile in selected]
    best_distance = min(distances)
    margin = 0.28 if comparison else 0.138
    bm25_scores = [
        float(score)
        for candidate, _profile in selected
        if (
            isinstance((score := candidate.get("bm25_score")), (int, float))
            and not isinstance(score, bool)
            and math.isfinite(float(score))
        )
    ]
    max_bm25 = max(bm25_scores, default=0.0)

    filtered: list[dict[str, Any]] = []
    for candidate, (coverage, _phrase_score) in selected:
        distance = _finite_distance(candidate)
        if distance is None:
            filtered.append(candidate)
            continue
        if comparison:
            if distance <= best_distance + margin:
                filtered.append(candidate)
            continue
        within_margin = distance <= best_distance + margin
        if within_margin and (
            coverage >= 0.4 or distance <= best_distance + 0.03
        ):
            filtered.append(candidate)
            continue
        # A candidate that is the strongest lexical match for the question
        # can sit slightly beyond the semantic margin when the question mixes
        # several specific terms (for example hardware plus training schedule).
        # Rescue it only when its focus coverage is substantial and its
        # semantic distance is still reasonably close to the best result.
        score = candidate.get("bm25_score")
        if (
            max_bm25 > 0
            and isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(float(score))
            and float(score) >= 0.7 * max_bm25
            and coverage >= 0.4
            and distance <= best_distance + 0.22
        ):
            filtered.append(candidate)
    return filtered or [candidate for candidate, _profile in selected] or kept


def has_sufficient_evidence(
    question: str,
    results: list[dict[str, Any]],
) -> bool:
    """Conservatively reject clearly irrelevant retrieval results.

    This is not a semantic entailment test. It only short-circuits the
    obvious no-evidence case: the question's content terms barely or never
    occur in the retrieved chunks *and* the best semantic distance is poor.
    Chunks without a semantic distance (for example mocked/legacy callers)
    are never rejected, so the normal prompt-level abstention instruction
    remains the fallback whenever confidence metadata is unavailable.
    """
    if not results:
        return False
    if is_broad_summary_question(question):
        return True

    words = re.findall(r"[a-z][a-z0-9]+", (question or "").lower())
    terms = sorted({
        word for word in words
        if word not in STOPWORDS
        and word not in _EVIDENCE_GENERIC_TERMS
    })
    if not terms:
        return True

    combined = "\n".join(
        str(result.get("text") or "")
        for result in results
        if isinstance(result, dict)
    ).lower()
    hits = {
        term for term in terms
        if re.search(rf"\b{re.escape(term)}\b", combined)
    }
    coverage = len(hits) / len(terms)

    distances: list[float] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        distance = result.get("distance")
        if (
            isinstance(distance, (int, float))
            and not isinstance(distance, bool)
            and math.isfinite(float(distance))
        ):
            distances.append(float(distance))
    if not distances:
        return True

    best_distance = min(distances)
    # Heuristics are intentionally conservative and require both weak lexical
    # coverage and a poor semantic match. A question that merely paraphrases
    # the source is not rejected when its semantic distance is reasonable.
    if coverage <= 1 / 3 and best_distance >= 0.70:
        return False
    if not hits and best_distance >= 0.60:
        return False
    if best_distance >= 0.80 and coverage < 0.60:
        return False
    return True


def expand_query(question: str):

    question_lower = question.lower()

    expanded_terms = []

    # Keep expansion concept-level and document-agnostic. Hard-coded
    # assumptions about one particular paper (for example Transformer
    # architecture terms for every question containing "abstract") distort
    # retrieval for every other uploaded document.
    if "attention" in question_lower:

        if is_comparison_question(question):
            # For comparison questions, related attention subtopics dilute
            # the actual compared concepts. Efficiency/architecture
            # comparisons instead benefit from generic comparison-table
            # vocabulary (complexity, operations, path length); other
            # comparisons such as "difference between X and Y" are left
            # unexpanded so the compared terms stay dominant.
            if _EFFICIENCY_COMPARISON_RE.search(question_lower):
                expanded_terms.extend(_ARCHITECTURE_COMPARISON_EXPANSION)
        else:
            expanded_terms.extend([
                "self-attention",
                "encoder self-attention",
                "decoder self-attention",
                "encoder-decoder attention",
                "query key value",
                "scaled dot-product attention",
                "attention heads",
                "multi-head attention"
            ])

    if not expanded_terms:
        return question

    return question + " " + " ".join(expanded_terms)


# =====================================================
# BROAD SUMMARY QUESTION DETECTION AND REPRESENTATIVE SAMPLING
# =====================================================

_DOCUMENT_REFERENCE = (
    r"(?:(?:this|the|that|whole|entire|uploaded|provided|current)\s+)?"
    r"(?:(?:research|scientific|technical|academic)\s+)?"
    r"(?:pdf|document|paper|article|file|survey|report|book|text|manuscript)"
)
_GENERIC_DESCRIPTOR = (
    r"(?:(?:the\s+)?(?:main|overall|general|central|key|primary|basic|broad)\s+)?"
    r"(?:objective|purpose|summary|overview|idea|point|topic|message|"
    r"content|information|contribution|goal|aim|focus|subject|theme|gist|"
    r"takeaway|subject matter)"
)

_BROAD_QUESTION_PATTERNS = (
    rf"^what\s+(?:is|are|was|were)\s+(?:{_GENERIC_DESCRIPTOR}\s+)?"
    rf"(?:of\s+|in\s+|for\s+)?{_DOCUMENT_REFERENCE}$",
    rf"^what\s+(?:is|are|was|were)\s+{_DOCUMENT_REFERENCE}\s+"
    r"(?:all\s+|mainly\s+|primarily\s+|mostly\s+|generally\s+)?about$",
    rf"^(?:what|tell me what)\s+(?:does|do)\s+{_DOCUMENT_REFERENCE}\s+"
    r"(?:say|says|contain|contains|cover|covers|discuss|discusses|"
    r"talk about|talks about|describe|describes|explain|explains|"
    r"focus on|focuses on|present|presents|include|includes)$",
    rf"^(?:what|tell me what)\s+(?:does|do)\s+{_DOCUMENT_REFERENCE}\s+"
    r"(?:say|tell us|write|talk)\s+(?:about it|about itself|in general|overall)$",
    rf"^what\s+(?:information|content|topics?|subjects?|material)\s+"
    rf"(?:is|are)\s+(?:in|contained in|covered in|inside)\s+"
    rf"{_DOCUMENT_REFERENCE}$",
    rf"^(?:what|which)\s+(?:topics?|subjects?|areas?|themes?)\s+"
    rf"(?:does|do)\s+{_DOCUMENT_REFERENCE}\s+"
    r"(?:cover|discuss|address|include|contain)$",
    rf"^(?:what|which)\s+(?:are|is)\s+(?:the\s+)?(?:{_GENERIC_DESCRIPTOR}\s+)?"
    rf"(?:(?:main|key|major|central|primary)\s+)?"
    rf"(?:points?|ideas?|contributions?|topics?|takeaways?|findings|sections?)\s+"
    rf"(?:of\s+|in\s+)?{_DOCUMENT_REFERENCE}$",
    rf"^(?:tell me|explain|describe)\s+(?:about\s+)?{_DOCUMENT_REFERENCE}"
    r"(?:\s+(?:briefly|in summary|overall|in general))?$",
    rf"^(?:give|provide|write|show)\s+(?:me\s+)?(?:a\s+|an\s+)?"
    r"(?:brief\s+|short\s+|concise\s+|quick\s+)?"
    rf"(?:summary|overview|outline|gist)\s+(?:of\s+|about\s+)?"
    rf"{_DOCUMENT_REFERENCE}$",
)

_EXACT_CONTENT_HEADINGS = {
    # Strong single-word structural headings. Generic single words such as
    # "application" or "results" can be figure/axis labels in extracted text.
    "abstract",
    "introduction",
    "conclusion",
    "conclusions",
    "summary",
    "discussion",
    "overview",
    # Multi-word headings are safe enough to match as a standalone line.
    "related work",
    "future work",
    "materials and methods",
    "experimental setup",
    "problem statement",
    "literature review",
}

_SKIP_HEADING_RE = re.compile(
    r"^(?:references|bibliography|acknowledg(?:e)?ments?|appendix\b)",
    flags=re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(
    r"^\d+(?:\.\d+)*\.?\s+([A-Z][A-Za-z0-9][^\n]{0,78})$"
)
_SPECIFIC_LOCATION_RE = re.compile(
    r"\b(?:section|chapter|page|table|figure|appendix)\s+\d",
    flags=re.IGNORECASE,
)
_REFERENCE_MARKER_RE = re.compile(
    r"\[\d{1,4}\]|arXiv[:\s]?\d|preprint|doi[:\s]|https?://|et al\.|\bpp\.\s*\d",
    flags=re.IGNORECASE,
)
_TOP_LEVEL_HEADING_RE = re.compile(r"^\d+\.?\s+[A-Z]")
_STRONG_UNNUMBERED_HEADINGS = {
    "abstract",
    "introduction",
    "conclusion",
    "conclusions",
    "summary",
    "discussion",
    "overview",
    "related work",
    "materials and methods",
}
# Older/legacy PDF extraction and some PyMuPDF blocks flatten a whole section
# onto one line (for example "1 Introduction Recurrent ... 2 Background ...").
# These patterns recover numbered headings at real line/sentence boundaries so
# section structure and broad-summary sampling also work for already-indexed
# documents and for others whose extraction flattens headings inline.
_HEADING_TITLE_WORD = (
    r"(?:[A-Z][A-Za-z0-9-]*|of|and|for|in|on|with|to|the|a|an|via|using|from|by)"
)
_INLINE_NUMBERED_HEADING_RE = re.compile(
    r"(?:^|(?<=[\n.!?]))\s*(?<!\d\.)"
    rf"(?P<number>\d{{1,2}}(?:\.\d{{1,2}}){{0,3}}\.?)\s+"
    rf"(?P<title>{_HEADING_TITLE_WORD}(?:\s+{_HEADING_TITLE_WORD}){{0,10}})",
    flags=re.MULTILINE,
)
_INLINE_BACKMATTER_RE = re.compile(
    r"(?:^|(?<=[\n.!?]))\s*(?:references|bibliography)\b",
    flags=re.IGNORECASE | re.MULTILINE,
)
# A heading at the very end of a chunk gives no supporting content. When its
# chunk has less body text than this, the next chunk on the same page is used
# so the representative excerpt actually contains the section's opening text.
_MIN_HEADING_BODY_CHARS = 40


def _is_reference_heavy(text: str) -> bool:
    if not text:
        return False
    markers = len(_REFERENCE_MARKER_RE.findall(text))
    return markers >= 15 and markers / max(1, len(text)) >= 0.008


def _normalize_question(question: str) -> str:
    text = (question or "").strip().lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"\bwhat's\b", "what is", text)
    text = re.sub(r"\bwhats\b", "what is", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_broad_summary_question(question: str) -> bool:
    """Return True for whole-document overview/summary questions.

    Targeted questions such as "What does this PDF say about attention?" or
    "Summarize section 3 of this document" are deliberately excluded so normal
    relevance ranking remains in charge for them.
    """
    normalized = _normalize_question(question)
    if not normalized:
        return False
    if _SPECIFIC_LOCATION_RE.search(normalized):
        return False
    if any(
        re.match(pattern, normalized)
        for pattern in _BROAD_QUESTION_PATTERNS
    ):
        return True

    has_summary_term = bool(re.search(
        r"\b(?:summari[sz]e|summary|overview|gist|tldr|tl dr|outline)\b",
        normalized,
    ))
    has_document_reference = bool(re.search(
        rf"\b{_DOCUMENT_REFERENCE}\b",
        normalized,
    ))
    return has_summary_term and has_document_reference


def _page_number(entry: dict[str, Any]) -> int | None:
    page = entry.get("page")
    if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
        return None
    return page


def _chunk_index(entry: dict[str, Any]) -> int:
    index = entry.get("chunk_index")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return 10**9
    return index


def _ordered_chunk_ids(document_data: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(
        document_data,
        key=lambda chunk_id: (
            _page_number(document_data[chunk_id]) or 10**9,
            _chunk_index(document_data[chunk_id]),
            chunk_id,
        ),
    )


def _clean_heading_line(raw_line: str) -> str:
    return re.sub(r"\s+", " ", raw_line).strip()


def _is_content_heading(line: str) -> bool:
    if not line or len(line) > 100:
        return False
    if _SKIP_HEADING_RE.match(line):
        return False
    lowered = line.lower().strip(" :")
    if lowered in _EXACT_CONTENT_HEADINGS:
        return True
    match = _NUMBERED_HEADING_RE.match(line)
    if not match:
        return False
    title = match.group(1).strip()
    if len(title.split()) > 12:
        return False
    if line.endswith((".", ";", ",")):
        return False
    lowered_line = line.lower()
    if any(token in lowered_line for token in ("http", "arxiv", "doi")):
        return False
    return True


def _anchor_chunk_with_body(
    document_data: dict[str, dict[str, Any]],
    ordered_ids: list[str],
    position: int,
    heading_index: int,
    lines: list[str],
) -> str:
    """Return the chunk to sample for a heading, preferring following body."""
    current_id = ordered_ids[position]
    current_page = _page_number(document_data[current_id])
    remaining = "\n".join(lines[heading_index + 1:]).strip()
    if len(remaining) >= _MIN_HEADING_BODY_CHARS:
        return current_id

    # The heading may end its chunk while the section body starts in the very
    # next chunk on the same page (common in PDF extraction). Keep the excerpt
    # on the same page and pick that following chunk when it has real text.
    for next_position in range(position + 1, len(ordered_ids)):
        next_id = ordered_ids[next_position]
        next_entry = document_data[next_id]
        if _page_number(next_entry) != current_page:
            break
        next_text = next_entry.get("text")
        if isinstance(next_text, str) and len(next_text.strip()) >= _MIN_HEADING_BODY_CHARS:
            return next_id
    return current_id


def _is_top_level_heading(line: str) -> bool:
    lowered = line.lower().strip(" :")
    return bool(_TOP_LEVEL_HEADING_RE.match(line)) or (
        lowered in _STRONG_UNNUMBERED_HEADINGS
    )


def _heading_events(text: str) -> list[tuple[int, str, str | None]]:
    """Return ordered ``(offset, kind, heading)`` events inside one chunk."""
    events: list[tuple[int, str, str | None]] = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        line = _clean_heading_line(raw_line)
        lowered = line.lower().strip(" :")
        if lowered in {"references", "bibliography"}:
            events.append((offset, "backmatter", None))
        elif line and not _SKIP_HEADING_RE.match(line) and _is_content_heading(line):
            events.append((offset, "heading", line))
        offset += len(raw_line)

    for match in _INLINE_BACKMATTER_RE.finditer(text):
        events.append((match.start(), "backmatter", None))
    for match in _INLINE_NUMBERED_HEADING_RE.finditer(text):
        number = match.group("number").strip()
        title = _clean_heading_line(match.group("title"))
        candidate = f"{number} {title}".strip()
        if len(candidate) <= 100:
            events.append((match.start(), "heading", candidate))

    # Deduplicate a line heading that is also found by the inline scanner and
    # keep back-matter detection first at the same offset.
    unique: dict[tuple[int, str, str | None], None] = {}
    for event in sorted(
        events,
        key=lambda item: (item[0], 0 if item[1] == "backmatter" else 1),
    ):
        unique.setdefault(event, None)
    return list(unique)


def _find_section_structure(
    document_data: dict[str, dict[str, Any]],
    ordered_ids: list[str],
) -> tuple[dict[int, str], set[int]]:
    """Map page -> heading anchor chunk, plus pages with top-level headings.

    A page can contain more than one heading (for example a sub-section that
    starts at the top of a page and a new major section later in the same
    page). Its anchor prefers the first top-level heading on that page while
    the first heading remains the fallback for pages with only sub-headings.
    """
    first_anchor: dict[int, str] = {}
    top_anchor: dict[int, str] = {}
    top_level_pages: set[int] = set()
    stop_scan = False
    for position, chunk_id in enumerate(ordered_ids):
        if stop_scan:
            break
        entry = document_data[chunk_id]
        page = _page_number(entry)
        if page is None:
            continue
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        lines = text.splitlines()
        for _event_offset, kind, heading in _heading_events(text):
            if kind == "backmatter":
                # Everything after the references heading is back matter. Ignore
                # an early match (for example in a contents table) until at
                # least one content section has been anchored.
                if first_anchor or top_anchor or top_level_pages:
                    stop_scan = True
                    break
                continue
            if not heading:
                continue
            if not _is_content_heading(heading):
                continue

            # Locate the line that contains this heading so a heading at the
            # very end of a chunk can borrow body text from the next chunk on
            # the same page. Flattened inline headings already carry body text.
            normalized_heading = _clean_heading_line(heading)
            line_index = next(
                (
                    index
                    for index, raw_line in enumerate(lines)
                    if normalized_heading in _clean_heading_line(raw_line)
                ),
                0,
            )
            heading_line = _clean_heading_line(lines[line_index]) if lines else ""
            inline_tail = (
                len(heading_line) - len(normalized_heading)
                if normalized_heading in heading_line
                else 0
            )
            has_following_lines = any(
                _clean_heading_line(raw_line)
                for raw_line in lines[line_index + 1:]
            )
            if inline_tail >= _MIN_HEADING_BODY_CHARS or has_following_lines:
                anchor_id = chunk_id
            else:
                anchor_id = _anchor_chunk_with_body(
                    document_data,
                    ordered_ids,
                    position,
                    line_index,
                    lines,
                )
            anchor_page = _page_number(document_data[anchor_id]) or page
            first_anchor.setdefault(anchor_page, anchor_id)
            is_top_level = _is_top_level_heading(heading)
            if is_top_level:
                top_level_pages.add(anchor_page)
                top_anchor.setdefault(anchor_page, anchor_id)

    anchors = dict(first_anchor)
    anchors.update(top_anchor)
    return anchors, top_level_pages


def _find_section_anchors(
    document_data: dict[str, dict[str, Any]],
    ordered_ids: list[str],
) -> dict[int, str]:
    """Map page number -> chunk containing the page's first content heading."""
    anchors, _top_level_pages = _find_section_structure(document_data, ordered_ids)
    return anchors


def _should_use_representative_retrieval(
    question: str,
    selected: list[dict[str, Any]],
    document_data: dict[str, dict[str, Any]],
) -> bool:
    if not is_broad_summary_question(question):
        return False

    ordered_ids = _ordered_chunk_ids(document_data)
    pages = {
        page
        for page in (_page_number(document_data[chunk_id]) for chunk_id in ordered_ids)
        if page is not None
    }
    if not pages:
        return False

    first_page = min(pages)
    selected_pages = {
        page
        for page in (_page_number(candidate) for candidate in selected)
        if page is not None
    }
    if first_page not in selected_pages:
        return True

    section_anchors, top_level_pages = _find_section_structure(
        document_data,
        ordered_ids,
    )
    if len(section_anchors) > 1 or len(top_level_pages) > 1:
        # For a whole-document question on a structured document, a handful
        # of semantic neighbours is not enough; representative sampling
        # guarantees front matter plus major sections across the document.
        return True
    return False


def _top_level_anchor_indexes_by_page(
    document_data: dict[str, dict[str, Any]],
    ordered_ids: list[str],
) -> dict[int, list[int]]:
    """Map page -> chunk indexes of distinct top-level section headings.

    A page can start more than one major section (for example a short paper
    where section 3 begins near the bottom of page 2). Representative summary
    context uses this map to include the major section anchor that starts
    latest on an already selected page.
    """
    anchors: dict[int, list[int]] = {}
    seen_keys: set[str] = set()
    for chunk_id in ordered_ids:
        entry = document_data[chunk_id]
        page = _page_number(entry)
        if page is None:
            continue
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        chunk_index = _chunk_index(entry)
        if chunk_index >= 10**9:
            continue
        for _offset, kind, heading in _heading_events(text):
            if kind != "heading" or not heading:
                continue
            if not _is_top_level_heading(heading):
                continue
            number_match = re.match(r"^(\d+)\.?\s", heading.strip())
            if number_match:
                key = f"number:{number_match.group(1)}"
            else:
                key = "title:" + _clean_heading_line(heading).lower()
            if key in seen_keys:
                continue
            seen_keys.add(key)
            page_indexes = anchors.setdefault(page, [])
            if chunk_index not in page_indexes:
                page_indexes.append(chunk_index)
    return anchors


def _evenly_spaced_indices(count: int, slots: int) -> list[int]:
    if count <= 0 or slots <= 0:
        return []
    if slots >= count:
        return list(range(count))
    if slots == 1:
        return [count - 1]
    return sorted({
        round(index * (count - 1) / (slots - 1))
        for index in range(slots)
    })


def select_representative_chunks(
    document_data: dict[str, dict[str, Any]],
    final_top_k: int,
    *,
    rrf_constant: int = 60,
    rrf_scores: dict[str, float] | None = None,
    distance_map: dict[str, float] | None = None,
    bm25_score_map: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Select document-order representative chunks for broad questions.

    The first content page (title/abstract/introduction) is always included
    and expanded in full by ``answer_context``. Remaining slots are sampled
    from detected section-start pages across the document, then filled with
    evenly spaced pages when a document has no detectable headings. Reference
    pages after the last content section are not sampled.
    """
    if final_top_k <= 0:
        return []

    ordered_ids = _ordered_chunk_ids(document_data)
    pages: dict[int, list[str]] = {}
    for chunk_id in ordered_ids:
        page = _page_number(document_data[chunk_id])
        if page is None:
            continue
        pages.setdefault(page, []).append(chunk_id)
    if not pages:
        return []

    ordered_pages = sorted(pages)
    first_page = ordered_pages[0]
    section_anchors, top_level_pages = _find_section_structure(
        document_data,
        ordered_ids,
    )
    if len(section_anchors) < 2:
        content_pages = [
            page for page in ordered_pages
            if not _is_reference_heavy(
                "\n".join(
                    document_data[chunk_id].get("text", "")
                    for chunk_id in pages[page]
                )
            )
        ]
        if first_page not in content_pages:
            content_pages.insert(0, first_page)
        if not content_pages:
            content_pages = ordered_pages
    else:
        last_content_page = max(section_anchors)
        content_pages = [
            page for page in ordered_pages if page <= last_content_page
        ]
        if first_page not in content_pages:
            content_pages.insert(0, first_page)
    target = min(final_top_k, len(content_pages))

    selected_chunk_by_page: dict[int, str] = {}
    selected_chunk_by_page[first_page] = section_anchors.get(
        first_page,
        pages[first_page][0],
    )

    if target > 1:
        content_page_set = set(content_pages)
        all_heading_pages = [
            page
            for page in sorted(section_anchors)
            if page != first_page and page in content_page_set
        ]
        top_level_heading_pages = [
            page for page in all_heading_pages if page in top_level_pages
        ]
        # Prefer major numbered sections when enough exist; otherwise use all
        # detected headings, then page-quantile fallback below.
        heading_pages = (
            top_level_heading_pages
            if len(top_level_heading_pages) >= 2
            else all_heading_pages
        )
        heading_entries = [
            (page, section_anchors[page]) for page in heading_pages
        ]
        slots = target - len(selected_chunk_by_page)
        if heading_entries and slots > 0:
            indices = _evenly_spaced_indices(len(heading_entries), slots)
            for index in indices:
                page, chunk_id = heading_entries[index]
                if page not in selected_chunk_by_page and len(selected_chunk_by_page) < target:
                    selected_chunk_by_page[page] = chunk_id

        candidate_pages = [
            page for page in content_pages
            if page not in selected_chunk_by_page
        ]
        missing = target - len(selected_chunk_by_page)
        if candidate_pages and missing > 0:
            indices = _evenly_spaced_indices(len(candidate_pages), missing)
            for index in indices:
                page = candidate_pages[index]
                if page not in selected_chunk_by_page and len(selected_chunk_by_page) < target:
                    selected_chunk_by_page[page] = pages[page][0]

    final_pages = [first_page] + sorted(
        page for page in selected_chunk_by_page if page != first_page
    )
    top_level_indexes = _top_level_anchor_indexes_by_page(
        document_data,
        ordered_ids,
    )
    results: list[dict[str, Any]] = []
    for rank, page in enumerate(final_pages, start=1):
        chunk_id = selected_chunk_by_page[page]
        candidate = dict(document_data[chunk_id])
        candidate["distance"] = (
            distance_map.get(chunk_id) if distance_map else None
        )
        candidate["bm25_score"] = (
            bm25_score_map.get(chunk_id, 0.0) if bm25_score_map else 0.0
        )
        candidate["rrf_score"] = (
            rrf_scores.get(chunk_id)
            if rrf_scores and chunk_id in rrf_scores
            else 1 / (rrf_constant + rank)
        )
        candidate["rrf_rank"] = rank
        candidate["candidate_pool_size"] = len(final_pages)
        candidate["selected_rank"] = rank
        candidate["page_diversity_relaxed"] = False
        candidate["representative"] = True
        candidate["retrieval_mode"] = "representative_summary"
        selected_index = _chunk_index(document_data[chunk_id])
        if page != first_page and selected_index < 10**9:
            later_section_indexes = [
                index
                for index in top_level_indexes.get(page, [])
                if index != selected_index
            ]
            if later_section_indexes:
                candidate["representative_section_indexes"] = sorted({
                    selected_index,
                    later_section_indexes[-1],
                })
        results.append(candidate)
    return results


def select_final_candidates(
    ranked_candidates: list[dict[str, Any]],
    final_top_k: int,
    page_diversity_enabled: bool,
    max_chunks_per_page: int,
) -> list[dict[str, Any]]:
    if final_top_k <= 0:
        raise ValueError("final_top_k must be greater than zero")
    if max_chunks_per_page <= 0:
        raise ValueError("max_chunks_per_page must be greater than zero")

    remaining = [dict(candidate) for candidate in ranked_candidates]
    if not page_diversity_enabled:
        selected = remaining[:final_top_k]
        for rank, candidate in enumerate(selected, start=1):
            candidate["selected_rank"] = rank
            candidate["page_diversity_relaxed"] = False
        return selected

    selected: list[dict[str, Any]] = []
    page_counts: dict[Any, int] = {}
    while remaining and len(selected) < final_top_k:
        eligible_index = next(
            (
                index
                for index, candidate in enumerate(remaining)
                if page_counts.get(candidate["page"], 0) < max_chunks_per_page
            ),
            None,
        )
        diversity_relaxed = eligible_index is None
        candidate_index = 0 if eligible_index is None else eligible_index
        candidate = remaining.pop(candidate_index)
        page = candidate["page"]
        page_counts[page] = page_counts.get(page, 0) + 1
        candidate["selected_rank"] = len(selected) + 1
        candidate["page_diversity_relaxed"] = diversity_relaxed
        selected.append(candidate)
    return selected


# =====================================================
# STEP 4: DOCUMENT RETRIEVAL
# =====================================================

def document_exists(document_id: str) -> bool:
    """Return whether Chroma contains at least one chunk for this document."""
    if not isinstance(document_id, str) or not document_id.strip():
        return False
    stored = collection.get(
        where={"document_id": document_id},
        include=["metadatas"],
    )
    return any(
        isinstance(metadata, dict)
        and metadata.get("document_id") == document_id
        for metadata in (stored.get("metadatas") or [])
    )

def search_documents(
    question: str,
    document_id: str,
    top_k: int | None = None,
):

    if not question or not question.strip():
        return []

    if not document_id or not document_id.strip():
        return []

    final_top_k = (
        settings.final_top_k
        if top_k is None
        else max(1, min(top_k, 10))
    )
    rrf_candidate_k = max(settings.candidate_k, final_top_k)

    expanded_question = expand_query(question)

    # =================================================
    # STEP 5: GET DOCUMENT CHUNKS
    # =================================================

    stored = collection.get(
        where={"document_id": document_id},
        include=[
            "documents",
            "metadatas"
        ]
    )

    ids = stored.get("ids") or []
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []

    if not ids or not documents:
        return []

    document_data = {}
    valid_ids: list[str] = []
    valid_documents: list[str] = []

    for chunk_id, text, metadata in zip(
        ids,
        documents,
        metadatas
    ):
        # Defense in depth: never let a chunk from another document enter
        # BM25, vector fusion, or answer context even if a collection/filter
        # unexpectedly returns foreign records.
        if not isinstance(metadata, dict):
            continue
        if metadata.get("document_id") != document_id:
            continue
        if not isinstance(text, str) or not text.strip():
            continue

        valid_ids.append(chunk_id)
        valid_documents.append(text)
        document_data[chunk_id] = {
            "text": text,
            "page": metadata.get("page"),
            "filename": metadata.get("filename"),
            "chunk_index": metadata.get("chunk_index"),
            "chunk_size": metadata.get("chunk_size"),
            "chunk_overlap": metadata.get("chunk_overlap"),
            "chunking_config": (
                f"{metadata['chunk_size']}/{metadata['chunk_overlap']}"
                if metadata.get("chunk_size") is not None
                and metadata.get("chunk_overlap") is not None
                else "unknown"
            ),
        }
        extraction_notes = metadata.get("extraction_notes")
        if isinstance(extraction_notes, str) and extraction_notes.strip():
            document_data[chunk_id]["extraction_notes"] = extraction_notes.strip()

    if not valid_ids:
        return []

    ids = valid_ids
    documents = valid_documents


    # =================================================
    # STEP 6: BM25 KEYWORD SEARCH
    # =================================================

    tokenized_corpus = [
        tokenize(text)
        for text in documents
    ]

    query_tokens = tokenize(expanded_question)

    bm25_ranked: list[tuple[str, float]] = []
    if query_tokens:
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(query_tokens)
        bm25_ranked = sorted(
            [
                (ids[i], float(score))
                for i, score in enumerate(bm25_scores)
                if score > 0
            ],
            key=lambda item: item[1],
            reverse=True
        )


    # =================================================
    # STEP 7: SEMANTIC VECTOR SEARCH
    # =================================================

    semantic_candidate_k = min(
        len(ids),
        max(final_top_k * 4, 10),
    )

    vector_results = collection.query(
        query_texts=[expanded_question],
        n_results=semantic_candidate_k,
        where={"document_id": document_id},
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    vector_ids = vector_results.get("ids") or [[]]

    vector_distances = (
        vector_results.get("distances") or [[]]
    )

    semantic_ranked = []

    if vector_ids and vector_ids[0]:

        for chunk_id, distance in zip(
            vector_ids[0],
            vector_distances[0]
        ):
            if chunk_id not in document_data:
                continue
            semantic_ranked.append(
                (chunk_id, float(distance))
            )


    # =================================================
    # STEP 10: RECIPROCAL RANK FUSION
    # =================================================

    rrf_scores = {}

    bm25_score_map = {}
    distance_map = {}

    rrf_constant = 60

    # BM25 ranking contribution

    for rank, (chunk_id, score) in enumerate(
        bm25_ranked,
        start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_constant + rank)
        )

        bm25_score_map[chunk_id] = score


    # Semantic ranking contribution

    for rank, (chunk_id, distance) in enumerate(
        semantic_ranked,
        start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_constant + rank)
        )

        distance_map[chunk_id] = distance


    # =================================================
    # STEP 11: FINAL RANKING
    # =================================================

    ranked_ids = sorted(
        rrf_scores,
        key=lambda chunk_id: rrf_scores[chunk_id],
        reverse=True
    )


    # =================================================
    # STEP 13: RETURN TOP-K CHUNKS
    # =================================================

    ranked_candidates = []
    for rrf_rank, chunk_id in enumerate(
        ranked_ids[:rrf_candidate_k],
        start=1,
    ):
        candidate = document_data[chunk_id].copy()
        candidate["distance"] = distance_map.get(chunk_id)
        candidate["bm25_score"] = bm25_score_map.get(chunk_id, 0.0)
        candidate["rrf_score"] = rrf_scores[chunk_id]
        candidate["rrf_rank"] = rrf_rank
        candidate["candidate_pool_size"] = min(
            rrf_candidate_k,
            len(ranked_ids),
        )
        ranked_candidates.append(candidate)

    if not is_broad_summary_question(question):
        ranked_candidates = _filter_targeted_candidates(
            question,
            ranked_candidates,
        )

    selected = select_final_candidates(
        ranked_candidates=ranked_candidates,
        final_top_k=final_top_k,
        page_diversity_enabled=settings.page_diversity_enabled,
        max_chunks_per_page=settings.max_chunks_per_page,
    )

    if _should_use_representative_retrieval(
        question,
        selected,
        document_data,
    ):
        return select_representative_chunks(
            document_data=document_data,
            final_top_k=final_top_k,
            rrf_constant=rrf_constant,
            rrf_scores=rrf_scores,
            distance_map=distance_map,
            bm25_score_map=bm25_score_map,
        )

    return selected
