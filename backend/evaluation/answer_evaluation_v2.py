"""Lexical answer-evaluation utilities.

The overlap metrics in this module are intentionally lexical. They measure
token-set overlap and must not be interpreted as semantic relevance or
semantic faithfulness. They cannot detect paraphrases, contradictions,
partial support, or unsupported claims.

The citation helper is deterministic and checks only page availability and
whether a cited page has nonempty evidence. It does not prove semantic support.

Claim-level semantic faithfulness is not implemented here. A future,
separate LLM-backed evaluator would require this input schema:

{
    "question": str,
    "generated_answer": str,
    "retrieved_chunks": [{"page": int, "text": str}]
}

It would return:

{
    "claims": [{
        "claim": str,
        "cited_pages": [int],
        "status": "supported | partially_supported | unsupported | contradictory",
        "supporting_evidence": [str],
        "confidence": float
    }]
}

That evaluator remains disabled until separately approved.
"""

import re
from typing import Any


_CITATION_PREFIX_RE = re.compile(r"(?i)(?<![\w.])(?:page|p\.)")
_VALID_CITATION_RE = re.compile(
    r"(?i)(?<![\w.])(?:page|p\.)\s*(?:(?:\:|\#)\s*)?"
    r"([1-9]\d*)(?![\w]|\.\d)"
)
_PROSE_AFTER_PAGE = {
    "appears",
    "can",
    "contains",
    "could",
    "describes",
    "discusses",
    "does",
    "explains",
    "has",
    "includes",
    "is",
    "lists",
    "mentions",
    "may",
    "offers",
    "outlines",
    "presents",
    "provides",
    "refers",
    "reports",
    "seems",
    "shows",
    "should",
    "states",
    "uses",
    "was",
    "will",
    "would",
}
_PROSE_PAGE_NOUNS = {
    "content",
    "information",
    "number",
    "numbers",
    "range",
    "count",
}


STOPWORDS = {
    "the", "a", "an", "and", "or", "but",
    "is", "are", "was", "were", "be", "been",
    "being", "of", "to", "in", "on", "for",
    "from", "with", "by", "as", "at",
    "it", "its", "this", "that", "these",
    "those", "what", "which", "who", "how",
    "does", "do", "did", "can", "could",
    "would", "should", "will", "shall",
    "has", "have", "had", "their", "they",
    "them", "we", "our", "you", "your"
}


def tokenize(text: str):
    """Convert text into normalized meaningful tokens."""

    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    return [
        word for word in words
        if word not in STOPWORDS
    ]


def calculate_overlap_components(
    reference: str,
    candidate: str,
) -> dict[str, Any]:
    """Return lexical TP, FP, and FN token sets and their metrics.

    TP is the intersection of reference and candidate tokens. FP contains
    candidate-only tokens, and FN contains reference-only tokens. Tokens are
    de-duplicated by sets, so repeated tokens do not affect the result.
    """

    reference_tokens = set(tokenize(reference))
    candidate_tokens = set(tokenize(candidate))
    true_positives = reference_tokens.intersection(candidate_tokens)
    false_positives = candidate_tokens - reference_tokens
    false_negatives = reference_tokens - candidate_tokens

    tp_count = len(true_positives)
    fp_count = len(false_positives)
    fn_count = len(false_negatives)
    precision = (
        tp_count / (tp_count + fp_count)
        if tp_count + fp_count
        else 0.0
    )
    recall = (
        tp_count / (tp_count + fn_count)
        if tp_count + fn_count
        else 0.0
    )

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    return {
        "true_positives": sorted(true_positives),
        "false_positives": sorted(false_positives),
        "false_negatives": sorted(false_negatives),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3)
    }


def calculate_overlap(reference: str, candidate: str) -> dict[str, float]:
    """Return the compatibility lexical-overlap metric output."""
    components = calculate_overlap_components(reference, candidate)
    return {
        "precision": components["precision"],
        "recall": components["recall"],
        "f1": components["f1"],
    }


def extract_cited_pages(answer: str) -> set[int]:
    """Extract positive integer page citations from an answer.

    Accepted labels are ``Page 3``, ``Page: 3``, ``Page #3``, and ``P. 3``.
    A label is malformed rather than valid when it has zero, a sign, a
    decimal/alphanumeric suffix, or another unsupported delimiter.
    """
    return {
        int(page)
        for page in _VALID_CITATION_RE.findall(answer)
    }


def extract_invalid_citations(answer: str) -> list[str]:
    """Extract malformed page labels without interpreting them as valid pages.

    Each returned value is the label token following ``Page`` or ``P.``.
    A page-like prefix followed by ordinary prose is ignored when the next
    word is a common prose verb; otherwise, the next token is classified as
    malformed. This keeps labels such as ``Page unavailable`` visible without
    treating phrases such as ``the page discusses...`` as citations.
    """
    invalid_labels = set()
    valid_matches = list(_VALID_CITATION_RE.finditer(answer))

    for prefix in _CITATION_PREFIX_RE.finditer(answer):
        if any(
            match.start() <= prefix.start() and prefix.end() <= match.end()
            for match in valid_matches
        ):
            continue

        remainder = answer[prefix.end():]
        label_match = re.match(
            r"\s*((?:\:|\#)\s*)?([^\s;)\]}]+)",
            remainder,
        )
        if not label_match:
            if _is_citation_context(
                answer,
                prefix.start(),
                valid_matches,
            ):
                invalid_labels.add("missing")
            continue

        separator = label_match.group(1)
        label = label_match.group(2).rstrip(".,!?;:")
        if not label:
            if separator:
                invalid_labels.add(separator.strip())
            elif _is_citation_context(
                answer,
                prefix.start(),
                valid_matches,
            ):
                invalid_labels.add("missing")
            continue
        if label.casefold() in _PROSE_AFTER_PAGE | _PROSE_PAGE_NOUNS:
            continue
        missing_page_clause = _has_missing_page_clause(
            answer,
            prefix.start(),
            prefix.end() + label_match.end(),
        )
        if (
            not prefix.group(0)[0].isupper()
            and label[0].isalpha()
            and not missing_page_clause
            and not _is_citation_context(
                answer,
                prefix.start(),
                valid_matches,
            )
        ):
            continue

        invalid_labels.add(label.casefold() if missing_page_clause else label)

    return sorted(invalid_labels)


def _has_missing_page_clause(
    answer: str,
    prefix_start: int,
    label_end: int,
) -> bool:
    """Detect an explicit missing-page statement after a label."""
    preceding = answer[:prefix_start].rstrip()
    remainder = answer[label_end:]
    return (
        bool(re.search(r"(?i)\bsays\s*$", preceding))
        and bool(
            re.match(
                r"(?i)\s*,?\s*without\s+giving\s+(?:a\s+)?page\s+number\b",
                remainder,
            )
        )
    )


def _is_citation_context(
    answer: str,
    prefix_start: int,
    valid_matches: list[re.Match[str]],
) -> bool:
    """Classify a page label using delimiters and nearby valid citations."""
    preceding = answer[:prefix_start].rstrip()
    if not preceding:
        return True

    if preceding[-1] in "([{;:.":
        return True

    preceding_word = re.search(r"([A-Za-z]+)\s*$", preceding)
    if preceding_word and preceding_word.group(1).casefold() in {"a", "answer"}:
        return True

    for match in reversed(valid_matches):
        if match.end() > prefix_start:
            continue
        intervening = answer[match.end():prefix_start]
        return not re.search(r"[.!?]\s*$|\n", intervening)

    return False


def validate_citations(
    generated_answer: str,
    retrieved_chunks: list[dict[str, Any]],
    expected_pages: list[int] | None = None,
) -> dict[str, Any]:
    """Validate citation syntax, page existence, and evidence availability.

    This helper does not establish semantic support. A page is considered to
    have evidence only when a retrieved chunk has that page and nonempty text.
    The result is true only when at least one valid citation exists, every
    citation is syntactically valid, and every cited page has evidence.
    """
    cited_pages = extract_cited_pages(generated_answer)
    invalid_citations = extract_invalid_citations(generated_answer)
    evidence_by_page: dict[int, list[str]] = {}
    for chunk in retrieved_chunks:
        page = chunk.get("page")
        text = chunk.get("text")
        if (
            isinstance(page, int)
            and not isinstance(page, bool)
            and isinstance(text, str)
            and text.strip()
        ):
            evidence_by_page.setdefault(page, []).append(text.strip())

    available_pages = set(evidence_by_page)
    expected = set(expected_pages or [])
    missing_from_context = cited_pages - available_pages
    unexpected_pages = cited_pages - expected if expected_pages is not None else set()

    return {
        "cited_pages": sorted(cited_pages),
        "invalid_citations": invalid_citations,
        "has_citations": bool(cited_pages or invalid_citations),
        "available_pages": sorted(available_pages),
        "missing_from_context": sorted(missing_from_context),
        "expected_pages": sorted(expected),
        "unexpected_pages": sorted(unexpected_pages),
        "evidence_by_page": {
            page: evidence_by_page[page]
            for page in sorted(cited_pages & available_pages)
        },
        "all_citations_have_evidence": (
            bool(cited_pages)
            and not invalid_citations
            and not missing_from_context
        ),
    }


def evaluate_correctness(
    generated_answer: str,
    expected_answer: str
):
    return calculate_overlap(
        expected_answer,
        generated_answer
    )


def evaluate_relevance(
    question: str,
    generated_answer: str
):
    return calculate_overlap(
        question,
        generated_answer
    )


def evaluate_faithfulness(
    generated_answer: str,
    context: str
):
    return calculate_overlap(
        context,
        generated_answer
    )


def evaluate_citations(
    generated_answer: str,
    expected_pages: list
):
    cited_pages = {
        int(page)
        for page in re.findall(
            r"\bpage\s+(\d+)\b",
            generated_answer.lower()
        )
    }

    expected_pages = set(expected_pages)

    if not cited_pages or not expected_pages:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0
        }

    matched = cited_pages.intersection(expected_pages)

    precision = len(matched) / len(cited_pages)
    recall = len(matched) / len(expected_pages)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3)
    }


def evaluate_answer(
    question: str,
    generated_answer: str,
    expected_answer: str,
    context: str,
    expected_pages: list
):
    return {
        "correctness": evaluate_correctness(
            generated_answer,
            expected_answer
        ),
        "relevance": evaluate_relevance(
            question,
            generated_answer
        ),
        "faithfulness": evaluate_faithfulness(
            generated_answer,
            context
        ),
        "citation_accuracy": evaluate_citations(
            generated_answer,
            expected_pages
        )
    }
