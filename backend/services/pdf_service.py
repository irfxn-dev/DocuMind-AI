"""PDF text extraction with conservative reading-order and script handling.

PyMuPDF's ``get_text("text", sort=True)`` reorders blocks geometrically and
flattens inline superscripts/subscripts into plain characters.  This module
keeps the PDF content-stream block order (which preserves the source reading
order for ordinary documents) and annotates clearly raised/lowered small spans
as ``^{...}``/``_{...}`` using span geometry.

Stacked fractions and multi-block equations cannot be reconstructed reliably
from plain span coordinates without document-specific rules.  When isolated
math fragment blocks are detected, the source representation is preserved and
a page-level extraction note is returned so callers can surface the limitation
instead of presenting a guessed reconstruction as exact.
"""

from __future__ import annotations

import re
import statistics
from typing import Any

import pymupdf


BODY_FONT_RATIO = 0.82
SCRIPT_BASELINE_RATIO = 0.045
INLINE_FRACTION_OFFSET_RATIO = 0.25
SPACE_GAP_RATIO = 0.16
PUNCTUATION_NO_SPACE_BEFORE = set(".,;:!?)]}%")
PUNCTUATION_NO_SPACE_AFTER = set("([{")
_OPERATOR_GLYPHS = set("√∑∏∫−+-=±×·*/()[]{}|<>≤≥^_")
_STRONG_MATH_GLYPHS = set("√∑∏∫−=±×·*/^_<>≤≥")
_SCRIPT_TOLERANCE_RATIO = 0.05


def clean_pdf_text(text: str) -> str:
    """Legacy single-line cleaner kept for compatibility with earlier callers."""
    # Remove common special tokens from extracted text
    text = re.sub(r"<(?:EOS|pad)>", " ", text, flags=re.IGNORECASE)

    # Join words split by PDF line wrapping
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)

    # Convert line breaks and repeated spaces into normal spaces
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _clean_block_text(text: str) -> str:
    text = re.sub(r"<(?:EOS|pad)>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _is_operator_only(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and all(
        character in _OPERATOR_GLYPHS or character.isspace()
        for character in stripped
    )


def _is_radical_only(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and all(
        character in "√∑∏∫" or character.isspace()
        for character in stripped
    )


def _is_punctuation_only(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and all(
        character in PUNCTUATION_NO_SPACE_BEFORE
        or character in PUNCTUATION_NO_SPACE_AFTER
        for character in stripped
    )


def _span_text(span: dict[str, Any]) -> str:
    text = span.get("text", "")
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _line_reference_metrics(
    spans: list[dict[str, Any]],
) -> tuple[float, float]:
    """Return the dominant font size and baseline for one visual line."""
    usable = [span for span in spans if _span_text(span) and span["size"] > 0]
    if not usable:
        return 0.0, 0.0
    reference_candidates = [
        span
        for span in usable
        if not _is_operator_only(_span_text(span))
        and not _is_punctuation_only(_span_text(span))
    ]
    reference_size = max(
        (span["size"] for span in reference_candidates),
        default=max(span["size"] for span in usable),
    )
    normal = [
        span
        for span in usable
        if span["size"] >= BODY_FONT_RATIO * reference_size
        and not _is_operator_only(_span_text(span))
        and not _is_punctuation_only(_span_text(span))
    ]
    baseline_source = normal or usable
    reference_baseline = statistics.median(
        span["y"] for span in baseline_source
    )
    return reference_size, reference_baseline


def _classify_scripts(
    spans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Mark clearly raised/lowered small spans within a single PDF line.

    Detection is intentionally local to a line: a smaller font is only treated
    as a script when its baseline is measurably above or below the dominant
    line baseline.  Small standalone lines (footnotes, captions, table cells)
    have no dominant normal-sized reference and are therefore left untouched.
    """
    reference_size, reference_baseline = _line_reference_metrics(spans)
    if reference_size <= 0:
        return []

    normal = [
        span
        for span in spans
        if _span_text(span)
        and span["size"] >= BODY_FONT_RATIO * reference_size
        and not _is_operator_only(_span_text(span))
        and not _is_punctuation_only(_span_text(span))
    ]
    normal.sort(key=lambda span: span["x0"])

    classified: list[dict[str, Any]] = []
    threshold = SCRIPT_BASELINE_RATIO * reference_size
    inline_fraction_offset = INLINE_FRACTION_OFFSET_RATIO * reference_size
    pending_small_radical = False
    for span in sorted(spans, key=lambda item: (item["x0"], item["y"])):
        text = _span_text(span)
        if not text:
            # Preserve whitespace-only spans as explicit word boundaries.
            classified.append({**span, "text": "", "script": None, "is_space": True})
            continue
        piece = {**span, "text": text, "script": None}
        is_small = span["size"] < BODY_FONT_RATIO * reference_size
        if is_small and not _is_radical_only(text):
            preceding = [
                base
                for base in normal
                if base["x0"] < span["x0"] + _SCRIPT_TOLERANCE_RATIO * reference_size
            ]
            if preceding:
                reference = preceding[-1]
            elif normal:
                reference = min(normal, key=lambda base: abs(base["x0"] - span["x0"]))
            else:
                reference = None
            reference_y = (
                reference["y"] if reference is not None else reference_baseline
            )
            difference = span["y"] - reference_y
            if (
                pending_small_radical
                and abs(difference) >= inline_fraction_offset
            ):
                # A small radical followed by a strongly lowered/raised small
                # span is typically an inline stacked fraction (1/sqrt(d_k)).
                # Keep the source span as plain text instead of inventing a
                # superscript/subscript around the radical.
                pending_small_radical = False
            elif difference < -threshold:
                piece["script"] = "sup"
            elif difference > threshold:
                piece["script"] = "sub"
        if is_small and _is_radical_only(text):
            pending_small_radical = True
        elif not is_small:
            pending_small_radical = False
        classified.append(piece)
    return classified


def _join_line_spans(spans: list[dict[str, Any]], reference_size: float) -> str:
    """Join one line's spans left-to-right while keeping inline scripts."""
    if not spans:
        return ""

    output = ""
    previous_x1: float | None = None
    active_script: str | None = None
    pending_space = False

    for span in spans:
        text = span["text"]
        if not text:
            if output:
                pending_space = True
            continue
        script = span.get("script")

        if script:
            if active_script == script and output.endswith("}"):
                # Merge adjacent small spans belonging to the same script.
                output = output[:-1] + text + "}"
            else:
                marker = "^" if script == "sup" else "_"
                output += f"{marker}{{{text}}}"
                active_script = script
            previous_x1 = span["x1"]
            pending_space = bool(span.get("trailing_space"))
            continue

        active_script = None
        if output:
            needs_space = pending_space or bool(span.get("leading_space"))
            if (
                not needs_space
                and previous_x1 is not None
                and span["x0"] - previous_x1
                >= SPACE_GAP_RATIO * reference_size
            ):
                needs_space = True
            if text[0] in PUNCTUATION_NO_SPACE_BEFORE and not span.get(
                "leading_space"
            ):
                needs_space = False
            if output[-1] in PUNCTUATION_NO_SPACE_AFTER:
                needs_space = False
            if needs_space and not output.endswith(" "):
                output += " "
        output += text
        previous_x1 = span["x1"]
        pending_space = bool(span.get("trailing_space"))

    return _clean_block_text(output)


def _join_block_lines(lines: list[str]) -> str:
    merged = ""
    for raw_line in lines:
        line = _clean_block_text(raw_line)
        if not line:
            continue
        if not merged:
            merged = line
            continue
        # Join words hyphenated across PDF line wraps without leaving a space.
        if merged.endswith("-") and line[:1].islower():
            merged = merged[:-1] + line
        else:
            merged = f"{merged} {line}"
    return _clean_block_text(merged)


def _looks_like_isolated_math_fragment(text: str) -> bool:
    """Heuristic for a short, symbol-bearing block that may be stacked math."""
    stripped = _clean_block_text(text)
    if not stripped or len(stripped) > 24:
        return False
    # Reject ordinary words (including short lowercase words in figure text).
    if re.search(r"[a-z]{2,}", stripped):
        return False
    # Require a strong math symbol so isolated tiny prose words/number labels
    # in figures are not reported as stacked equations.
    return any(character in _STRONG_MATH_GLYPHS for character in stripped)


def _count_isolated_math_fragments(
    blocks: list[dict[str, Any]],
    body_size: float,
) -> int:
    """Count short math blocks nested horizontally between adjacent blocks.

    A stacked fraction/denominator is commonly emitted as a separate short
    block sitting between the left and right parts of an equation on the same
    visual band.  Such blocks are preserved in source order rather than
    reconstructed; callers receive a note when any are detected.
    """
    count = 0
    for index, block in enumerate(blocks):
        if not _looks_like_isolated_math_fragment(block["text"]):
            continue
        y0, y1 = block["y0"], block["y1"]
        x0, x1 = block["x0"], block["x1"]
        height = max(y1 - y0, 1.0)
        has_left = False
        has_right = False
        for other_index, other in enumerate(blocks):
            if other_index == index:
                continue
            overlap = min(y1, other["y1"]) - max(y0, other["y0"])
            if overlap < 0.35 * min(height, max(other["y1"] - other["y0"], 1.0)):
                continue
            horizontal_reach = 2.5 * body_size
            if (
                other["x0"] < x0
                and x0 - other["x1"] <= horizontal_reach
                and other["x1"] > other["x0"]
            ):
                has_left = True
            if (
                other["x1"] > x1
                and other["x0"] - x1 <= horizontal_reach
                and other["x1"] > other["x0"]
            ):
                has_right = True
            if has_left and has_right:
                count += 1
                break
    return count


def _extract_blocks(page: Any) -> list[dict[str, Any]]:
    raw = page.get_text("dict", sort=False)
    blocks: list[dict[str, Any]] = []
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        block_lines: list[list[dict[str, Any]]] = []
        for line in block.get("lines", []):
            spans: list[dict[str, Any]] = []
            for span in line.get("spans", []):
                text = span.get("text", "")
                if not isinstance(text, str) or not text.strip():
                    continue
                bbox = span.get("bbox")
                origin = span.get("origin")
                if not bbox:
                    continue
                spans.append(
                    {
                        "text": text,
                        "x0": float(bbox[0]),
                        "y0": float(bbox[1]),
                        "x1": float(bbox[2]),
                        "y1": float(bbox[3]),
                        "y": float(origin[1]) if origin else float(bbox[1]),
                        "size": float(span.get("size", 0.0)),
                        "font": span.get("font", ""),
                        "leading_space": bool(text[:1].isspace()),
                        "trailing_space": bool(text[-1:].isspace()),
                    }
                )
            if spans:
                block_lines.append(spans)
        if not block_lines:
            continue

        sizes = [
            span["size"]
            for line in block_lines
            for span in line
            if span["text"].strip() and span["size"] > 0
        ]
        block_size = statistics.median(sizes) if sizes else 0.0
        rendered_lines: list[str] = []
        for line_spans in block_lines:
            line_ref_size, _ = _line_reference_metrics(line_spans)
            line_size = line_ref_size or block_size or 1.0
            rendered_lines.append(
                _join_line_spans(_classify_scripts(line_spans), line_size)
            )
        text = _join_block_lines(rendered_lines)
        if not text:
            continue
        bbox = block.get("bbox") or (
            min(span["x0"] for line in block_lines for span in line),
            min(span["y0"] for line in block_lines for span in line),
            max(span["x1"] for line in block_lines for span in line),
            max(span["y1"] for line in block_lines for span in line),
        )
        blocks.append(
            {
                "text": text,
                "x0": float(bbox[0]),
                "y0": float(bbox[1]),
                "x1": float(bbox[2]),
                "y1": float(bbox[3]),
                "size": block_size,
            }
        )
    return blocks


def _extract_page(page: Any) -> dict[str, Any]:
    blocks = _extract_blocks(page)
    if not blocks:
        return {"page": page.number + 1, "text": "", "layout_notes": []}

    sized_sizes = [block["size"] for block in blocks if block["size"] > 0]
    body_size = statistics.median(sized_sizes) if sized_sizes else 10.0
    isolated_fragments = _count_isolated_math_fragments(blocks, body_size)

    text = "\n".join(block["text"] for block in blocks)
    layout_notes: list[str] = []
    if isolated_fragments:
        layout_notes.append(
            "Possible stacked fraction or multi-block equation detected "
            f"({isolated_fragments} isolated math fragment block(s)); text is "
            "kept in source block order without reconstructing layout, so "
            "verify complex equations against the original PDF."
        )
    return {
        "page": page.number + 1,
        "text": text,
        "layout_notes": layout_notes,
    }


def extract_text_from_pdf(file_path: str):
    extracted_pages = []

    document = pymupdf.open(file_path)

    try:
        for page in document:
            extracted_pages.append(_extract_page(page))
    finally:
        document.close()

    return extracted_pages
