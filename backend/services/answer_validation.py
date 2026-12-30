"""Deterministic, model-free checks for grounded answers.

The checks are lexical/structural heuristics, not semantic entailment:

* citations must refer to pages present in the supplied context;
* Big-O expressions must appear in the context (with LaTeX normalization);
* answer equations matching a source equation should preserve source symbols
  and super/subscripts (detecting substitutions such as ``Q^K`` for ``QK^T``);
* requested item counts, duplicate/split items, and alignment with an explicit
  source enumeration are checked when the question asks for N items;
* each cited claim should share some lexical/formula support with the cited
  page, and comparisons/strong qualifiers should appear in the context;
* named invention, authorship, discovery, or proposal attributions should be
  explicitly supported by the excerpts rather than inferred from a name that
  merely appears in a reference list or unrelated passage.

``semantic_validation_performed`` remains ``False``; warnings are advisory
evidence signals, not proof that a claim is semantically true or false.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable


_SUPERSCRIPT_CHARS = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b\u207a"
_SUPERSCRIPT_TRANSLATION = str.maketrans(
    _SUPERSCRIPT_CHARS,
    "0123456789-+",
)
_SUPERSCRIPT_GROUP_PATTERN = re.compile(
    r"(?P<base>[A-Za-z0-9)\]]+)"
    rf"(?P<sup>[{_SUPERSCRIPT_CHARS}]+)"
)
_PAREN_CITATIONS = re.compile(
    r"[\(\[]\s*(?:Pages?|pp?\.)\s*([^\)\]]+)[\)\]]",
    flags=re.IGNORECASE,
)
_BARE_CITATIONS = re.compile(
    r"\b(?:Pages?|pp?\.)\s*#?(\d+)\b(?!\.\d)",
    flags=re.IGNORECASE,
)
_BIG_O_PATTERN = re.compile(
    r"\bO\s*\(((?:[^()]|\([^()]*\))*)\)",
)
_INSUFFICIENT_PATTERN = re.compile(
    r"\b("
    r"insufficient|"
    r"not enough (?:information|evidence|context)|"
    r"not (?:provided|available|mentioned|specified|addressed|discussed|stated) "
    r"in the (?:provided )?(?:context|excerpts|document)|"
    r"cannot (?:be )?(?:answer(?:ed)?|determined|found)|"
    r"(?:does|do|did) not (?:directly |explicitly |clearly )?"
    r"(?:contain|provide|mention|specify|address|discuss|answer|state|include)|"
    r"no (?:information|evidence|mention) (?:about|of|on|regarding)"
    r")\b",
    flags=re.IGNORECASE,
)
_LATEX_TIMES_PATTERN = re.compile(r"\\(?:cdot|times|ast|star)\b")
_PAGE_MARKER_PATTERN = re.compile(r"(?im)(?<![A-Za-z])Page\s+(\d+)\s*:")
# Numeric claims cover signed values, decimals, percentages, attached
# units/suffixes (``6ms``, ``20GB``, ``3x``, ``6th``) and spaced units
# (``3.5 mm``). Unicode superscripts in a formula (for example ``n²``) are
# masked as mathematical notation before this pattern runs.
_NUMERIC_LITERAL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9.])"
    r"(?P<sign>[+\-\u2212])?"
    r"(?P<number>"
    r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
    r"(?:[eE][+\-]?[0-9]+)?"
    r")"
    r"(?P<suffix>"
    r"(?:st|nd|rd|th)\b|"
    r"[x\u00d7](?![A-Za-z])|"
    r"%|"
    r"[A-Za-z\u00b5\u03bc]+(?:/[A-Za-z]+)?"
    r")?"
    r"(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_MONTH_NAME_PATTERN = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DATE_ORDINAL_BEFORE_RE = re.compile(
    rf"(?i)\b{_MONTH_NAME_PATTERN}\.?\s+$"
)
_DATE_ORDINAL_MONTH_RE = re.compile(
    rf"(?i)^\s+(?:of\s+)?{_MONTH_NAME_PATTERN}\b"
)
_DATE_ORDINAL_YEAR_RE = re.compile(r"^\s*,\s*\d{4}\b")
_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9]*")

# Canonical measurement/percentage unit aliases. Attributes such as
# ``layers`` stay in the associated context tokens rather than the unit key.
_NUMERIC_UNIT_ALIASES = {
    "%": "%",
    "percent": "%",
    "percentage": "%",
    "pct": "%",
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "ms": "ms",
    "msec": "ms",
    "msecs": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "b": "b",
    "byte": "b",
    "bytes": "b",
    "kb": "kb",
    "kilobyte": "kb",
    "kilobytes": "kb",
    "mb": "mb",
    "megabyte": "mb",
    "megabytes": "mb",
    "gb": "gb",
    "gigabyte": "gb",
    "gigabytes": "gb",
    "tb": "tb",
    "terabyte": "tb",
    "terabytes": "tb",
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "km/h": "km/h",
    "kmh": "km/h",
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "hz": "hz",
    "khz": "khz",
    "mhz": "mhz",
    "ghz": "ghz",
    "w": "w",
    "kw": "kw",
    "mw": "mw",
    "v": "v",
    "mv": "mv",
    "a": "a",
    "ma": "ma",
    "x": "x",
}

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "from", "by", "with", "as", "at", "is", "are", "was", "were", "be",
    "been", "being", "that", "this", "these", "those", "it", "its", "their",
    "there", "which", "who", "whom", "whose", "what", "when", "where", "why",
    "how", "has", "have", "had", "do", "does", "did", "can", "could",
    "should", "would", "may", "might", "must", "will", "shall", "than",
    "then", "also", "into", "over", "under", "about", "between", "among",
    "after", "before", "while", "during", "through", "per", "each", "any",
    "all", "both", "some", "such", "no", "not", "only", "more", "most",
    "one", "two", "first", "second", "another", "third", "page", "pages",
    "excerpt", "excerpts", "context", "passage", "passages", "document",
    "text", "answer", "question", "mention", "mentions", "mentioned", "say",
    "says", "said", "provide", "provides", "provided", "use", "uses", "used",
    "using", "based", "according", "claim", "claims", "source", "sources",
    "evidence", "result", "results", "found", "show", "shows", "shown",
    "thereof", "here", "these", "those", "same", "other", "into", "onto",
}
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_ENUMERATION_NOUNS = {
    "advantages", "disadvantages", "benefits", "drawbacks", "reasons",
    "types", "kinds", "steps", "stages", "phases", "goals", "objectives",
    "desiderata", "examples", "methods", "approaches", "components",
    "parts", "elements", "differences", "similarities", "properties",
    "characteristics", "features", "factors", "challenges", "limitations",
    "requirements", "rules", "criteria", "principles", "assumptions",
    "conditions", "purposes", "uses", "applications", "ways", "roles",
    "functions", "operations", "tasks", "points", "items", "questions",
    "problems", "solutions", "techniques", "models", "layers",
}


def extract_cited_pages(answer: str) -> list[int]:
    """Extract positive page numbers from citations in an answer."""
    if not isinstance(answer, str):
        return []
    pages: set[int] = set()
    for match in _PAREN_CITATIONS.finditer(answer):
        for number in re.findall(r"\d+", match.group(1)):
            value = int(number)
            if value > 0:
                pages.add(value)
    for match in _BARE_CITATIONS.finditer(answer):
        value = int(match.group(1))
        if value > 0:
            pages.add(value)
    return sorted(pages)


def extract_big_o_expressions(text: str) -> list[str]:
    """Return Big-O expressions in their original readable form."""
    if not isinstance(text, str):
        return []
    return [match.group(0) for match in _BIG_O_PATTERN.finditer(text)]


def _translate_superscripts_to_caret(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        superscript = match.group("sup").translate(_SUPERSCRIPT_TRANSLATION)
        return f"{match.group('base')}^{superscript}"

    return _SUPERSCRIPT_GROUP_PATTERN.sub(replace, text)


def _normalize_complexity(inner: str) -> str:
    """Canonicalize Big-O notation without discarding math operators.

    Equivalent Unicode/LaTeX/ASCII spellings of the same expression normalize
    to the same form (``n² · d`` == ``n^2 \\cdot d``). Operators, parentheses,
    exponents, and subscripts are preserved so ``O(n^2 + d)``, ``O(n^2 - d)``,
    ``O(n^2 / d)``, and ``O(n^2 * d)`` remain distinct.
    """
    value = _translate_superscripts_to_caret(inner)
    value = (
        value.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00b7", "*")
        .replace("\u22c5", "*")
        .replace("\u00d7", "*")
        .replace("\u2217", "*")
        .replace("\u00f7", "/")
    )
    value = re.sub(r"\\(?:cdot|times|ast|star)\b", "*", value)
    value = re.sub(
        r"\\(?:left|right|displaystyle|textstyle|limits)\b",
        "",
        value,
    )
    value = re.sub(r"\\[,;:!]", "", value)
    value = value.replace("\\{", "{").replace("\\}", "}")
    for _ in range(20):
        unwrapped = re.sub(
            r"\\(?:text|mathrm|mathbf|mathit|operatorname|mathcal|mathsf|"
            r"mathtt|textrm|rm|bf|it)\s*\{([^{}]*)\}",
            r"\1",
            value,
        )
        if unwrapped == value:
            break
        value = unwrapped
    value = re.sub(r"([_^])\s*\{([^{}]*)\}", r"\1\2", value)
    value = value.replace("{", "").replace("}", "")
    value = value.replace("**", "^")
    # PDF/text extraction often flattens a single-variable exponent to ``n2``.
    # Treat that as ``n^2`` for equivalence with ``n²``/``n^2``. Multi-letter
    # function names such as ``log2`` are not matched because the base must be
    # a standalone single letter.
    value = re.sub(
        r"(?<![a-z\u03b1-\u03c90-9])([a-z\u03b1-\u03c9])([0-9]+)(?![0-9])",
        r"\1^\2",
        value.lower(),
    )
    value = re.sub(r"\s+", "", value)
    value = re.sub(
        r"[^a-z0-9\u03b1-\u03c9^_*/+\-().<>=\u2264\u2265\u2260,%\[\]]",
        "",
        value,
    )
    return value


def find_unsupported_expressions(answer: str, context: str) -> list[str]:
    """Return answer Big-O expressions absent from the supplied context."""
    available = {
        _normalize_complexity(match.group(1))
        for match in _BIG_O_PATTERN.finditer(context or "")
    }
    unsupported: list[str] = []
    for match in _BIG_O_PATTERN.finditer(answer or ""):
        normalized = _normalize_complexity(match.group(1))
        original = match.group(0)
        if (
            normalized
            and normalized not in available
            and original not in unsupported
        ):
            unsupported.append(original)
    return unsupported


def split_context_pages(context: str) -> dict[int, str]:
    """Split ``Page N:``-annotated context into page text segments."""
    if not isinstance(context, str) or not context.strip():
        return {}
    matches = list(_PAGE_MARKER_PATTERN.finditer(context))
    if not matches:
        return {}
    pages: dict[int, list[str]] = {}
    for index, match in enumerate(matches):
        page = int(match.group(1))
        end = matches[index + 1].start() if index + 1 < len(matches) else len(context)
        segment = context[match.end():end].strip()
        if segment:
            pages.setdefault(page, []).append(segment)
    return {page: "\n".join(parts) for page, parts in pages.items()}


def _strip_citations(text: str) -> str:
    text = _PAREN_CITATIONS.sub(" ", text)
    return _BARE_CITATIONS.sub(" ", text)


def _read_latex_argument(text: str, position: int) -> tuple[str, int] | None:
    while position < len(text) and text[position].isspace():
        position += 1
    if position >= len(text):
        return None
    if text[position] == "{":
        return _read_braced_group(text, position)
    match = re.match(r"[A-Za-z0-9]", text[position:])
    if match is None:
        return None
    return match.group(0), position + match.end()


def _strip_math_notation(text: str) -> str:
    """Mask mathematical notation before extracting asserted numeric claims.

    Numbers that are part of a formula -- fractions, superscripts,
    subscripts, exponents, and their bases -- are notation rather than
    measurements or statistics. Prose numbers such as ``95%``, ``12 layers``,
    dates, and measurements are left intact for support checking.
    """
    if not isinstance(text, str) or not text:
        return ""
    value = text.replace(r"\%", "%")

    # Big-O expressions are complexity notation, not measurements.
    value = _BIG_O_PATTERN.sub(" ", value)

    # Remove LaTeX fractions (including nested braces) as mathematical
    # expressions instead of treating numerator/denominator as claims.
    fraction_re = re.compile(r"\\[dt]?frac\b")
    for _ in range(60):
        match = fraction_re.search(value)
        if match is None:
            break
        numerator = _read_latex_argument(value, match.end())
        if numerator is None:
            value = value[:match.start()] + " " + value[match.end():]
            continue
        _numerator_text, end = numerator
        denominator = _read_latex_argument(value, end)
        if denominator is None:
            value = value[:match.start()] + " " + value[end:]
            continue
        _denominator_text, final_end = denominator
        value = value[:match.start()] + " " + value[final_end:]

    # Root expressions (for example \sqrt{2} or \sqrt[3]{x}) are notation too.
    root_re = re.compile(r"\\sqrt\b")
    for _ in range(60):
        match = root_re.search(value)
        if match is None:
            break
        position = match.end()
        while position < len(value) and value[position].isspace():
            position += 1
        if position < len(value) and value[position] == "[":
            closing = value.find("]", position + 1)
            if closing == -1:
                value = value[:match.start()] + " " + value[match.end():]
                continue
            position = closing + 1
            while position < len(value) and value[position].isspace():
                position += 1
        if position < len(value) and value[position] == "{":
            group = _read_braced_group(value, position)
            if group is None:
                value = value[:match.start()] + " " + value[match.end():]
                continue
            _radicand, end = group
        else:
            argument = re.match(r"[A-Za-z0-9]", value[position:])
            if argument is None:
                value = value[:match.start()] + " " + value[match.end():]
                continue
            end = position + argument.end()
        value = value[:match.start()] + " " + value[end:]

    # A numeric base and its exponent are a single mathematical token:
    # 2^10, 10^{-3}, 2^{n}, and 2^3 must not be read as separate claims.
    value = re.sub(
        r"(?<![A-Za-z0-9])[0-9]+(?:\.[0-9]+)?\s*\^\s*"
        r"(?:\{[^{}]*\}|[+-]?[0-9]+|[A-Za-z])",
        " ",
        value,
    )
    # Plain scripts on variables/symbols: n^2, x_2, d_{k}, e^{-3}.
    value = re.sub(
        r"[_^]\s*(?:\{[^{}]*\}|[+-]?[0-9]+|[A-Za-z])",
        " ",
        value,
    )
    # Unicode superscripts attached to a base (for example 2², 10⁻³, n²⁺¹).
    value = _SUPERSCRIPT_GROUP_PATTERN.sub(" ", value)
    # Plain slash fractions (for example 1/2) are formula notation and are
    # checked by the math-expression layer instead of numeric grounding.
    # Calendar dates such as 6/5/2024 have more than two slash-separated
    # components and are factual numbers, not fractions.
    value = re.sub(
        r"(?<![A-Za-z0-9./])\d+(?:\.\d+)?/\d+(?:\.\d+)?(?![A-Za-z0-9./])",
        " ",
        value,
    )
    return value


def _canonical_number_literal(raw: str) -> str:
    """Canonicalize one unsigned numeric literal.

    Trailing zeros and scientific notation are the same value: ``2.50`` and
    ``2.5`` share a key, and ``2.5e-3`` shares a key with ``0.0025``. The
    caller still attaches sign, unit, percent, ordinal, and multiplier
    suffixes, so ``6`` and ``6th`` stay distinct.
    """
    value = raw.replace(",", "").strip()
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        return value.lower()
    if not number.is_finite():
        return value.lower()
    text = format(number, "f")
    if "." in text:
        whole, fraction = text.split(".", 1)
        fraction = fraction.rstrip("0")
        negative = whole.startswith("-")
        if negative:
            whole = whole[1:]
        whole = whole.lstrip("0") or "0"
        text = f"{whole}.{fraction}" if fraction else whole
        if negative and text != "0":
            text = f"-{text}"
    else:
        negative = text.startswith("-")
        if negative:
            text = text[1:]
        text = text.lstrip("0") or "0"
        if negative and text != "0":
            text = f"-{text}"
    return "0" if text in {"-0", "+0"} else text


def _canonical_numeric_unit(raw: str) -> str:
    lowered = raw.strip().lower()
    return _NUMERIC_UNIT_ALIASES.get(lowered, lowered)


def extract_numeric_claims(
    text: str,
    *,
    strip_math: bool = True,
) -> list[dict[str, Any]]:
    """Return signed/unit-aware numeric claims with canonical keys.

    Keys separate values that differ by sign, magnitude, percentage, ordinal,
    multiplier, or measurement unit (``-5%`` vs ``5%``, ``6ms`` vs ``5ms``,
    ``3x`` vs ``2x``, ``6th`` vs ``5th``, ``3.5 mm`` vs ``3.5 cm``). Equivalent
    notation such as ``90%``/``90 percent`` and ``3.5mm``/``3.5 mm`` shares a
    key. Formula notation is masked before extraction unless the caller has
    already masked it.
    """
    if not isinstance(text, str) or not text:
        return []
    masked = _strip_math_notation(text) if strip_math else text
    masked = masked.replace(r"\%", "%")
    results: list[dict[str, Any]] = []
    for match in _NUMERIC_LITERAL_PATTERN.finditer(masked):
        sign = "-" if match.group("sign") in {"-", "\u2212"} else ""
        raw_number = match.group("number")
        raw_suffix = match.group("suffix") or ""
        suffix = ""
        if raw_suffix:
            lowered_suffix = raw_suffix.lower()
            if lowered_suffix in {"st", "nd", "rd", "th"}:
                before = masked[:match.start()]
                after = masked[match.end():]
                is_date_ordinal = bool(
                    _DATE_ORDINAL_BEFORE_RE.search(before)
                    or _DATE_ORDINAL_MONTH_RE.match(after)
                    or _DATE_ORDINAL_YEAR_RE.match(after)
                )
                # "January 6th, 2024", "6th January 2024", and
                # "6 January 2024" assert the same date, while "6th layer"
                # remains distinct from "6 layers".
                suffix = "" if is_date_ordinal else lowered_suffix
            elif raw_suffix in {"\u00d7"} or lowered_suffix == "x":
                suffix = "x"
            elif raw_suffix == "%":
                suffix = "%"
            else:
                suffix = _canonical_numeric_unit(raw_suffix)
        display_end = match.end()
        if not suffix:
            following = masked[match.end():]
            spaced_percent = re.match(r"\s*%", following)
            if spaced_percent:
                suffix = "%"
                display_end = match.end() + spaced_percent.end()
            else:
                unit_match = re.match(
                    r"\s+([A-Za-z\u00b5\u03bc]+(?:/[A-Za-z]+)?)\b",
                    following,
                )
                if (
                    unit_match
                    and unit_match.group(1).lower() in _NUMERIC_UNIT_ALIASES
                ):
                    suffix = _canonical_numeric_unit(unit_match.group(1))
                    display_end = match.end() + unit_match.end()
        number = sign + _canonical_number_literal(raw_number)
        key = number + suffix
        display = masked[match.start():display_end].strip()
        results.append({
            "key": key,
            "raw": display or match.group(0),
            "number": number,
            "unit": suffix,
            "start": match.start(),
            "end": display_end,
        })
    return results


def _number_appears_in_text(number: str, text: str) -> bool:
    """Match one complete numeric claim key, including unit/percent aliases."""
    if not isinstance(text, str) or not text:
        return False
    parsed = extract_numeric_claims(number)
    target = parsed[0]["key"] if parsed else number.strip().lower()
    return any(
        item["key"] == target for item in extract_numeric_claims(text)
    )


def _relevant_numeric_pages(claim: str, page_texts: dict[int, str]) -> list[int]:
    """Return the best lexically matching pages for an uncited numeric claim."""
    claim_tokens = set(_content_tokens(claim))
    if not claim_tokens:
        return []
    scored: list[tuple[int, int]] = []
    for page, page_text in page_texts.items():
        shared = _shared_token_count(
            claim_tokens, set(_content_tokens(page_text))
        )
        if shared > 0:
            scored.append((shared, page))
    if not scored:
        return []
    best_score = max(score for score, _page in scored)
    return sorted(page for score, page in scored if score == best_score)


_MARKDOWN_TABLE_SEPARATOR_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)


def _expand_markdown_table_rows(answer: str) -> str:
    """Combine Markdown table rows with their headers for numeric checking."""
    lines = answer.replace("\r\n", "\n").split("\n")
    expanded: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not (stripped.startswith("|") and stripped.count("|") >= 2):
            expanded.append(lines[index])
            index += 1
            continue
        table_lines: list[str] = []
        while index < len(lines):
            candidate = lines[index].strip()
            if not (candidate.startswith("|") and candidate.count("|") >= 2):
                break
            table_lines.append(candidate)
            index += 1
        headers: list[str] = []
        if len(table_lines) >= 2 and _MARKDOWN_TABLE_SEPARATOR_RE.match(table_lines[1]):
            headers = [
                cell.strip()
                for cell in table_lines[0].strip("|").split("|")
            ]
        for row_index, line in enumerate(table_lines):
            if _MARKDOWN_TABLE_SEPARATOR_RE.match(line):
                continue
            if headers and row_index == 0:
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if headers and len(headers) == len(cells):
                expanded.append(
                    ", ".join(
                        f"{header} {cell}".strip()
                        for header, cell in zip(headers, cells)
                        if header or cell
                    )
                )
            else:
                expanded.append(", ".join(cell for cell in cells if cell))
    return "\n".join(expanded)


def find_numeric_support_warnings(answer: str, context: str) -> list[str]:
    """Flag numeric claims absent from their cited or relevant evidence pages.

    Cited claims are checked only against their cited pages. Uncited factual
    claims are checked against the context pages that best match the claim's
    wording, so an unrelated occurrence elsewhere in the document cannot
    support a fabricated number. Mathematical notation is masked before
    literal extraction and is not treated as a factual numeric claim.

    This is deliberately document-agnostic. It prevents a model from changing
    a reported measurement while still citing the source page, without trying
    to infer or hardcode what the correct number should be.
    """
    page_texts = {
        page: text.replace(r"\%", "%")
        for page, text in split_context_pages(context).items()
    }
    if not page_texts:
        return []
    warnings: list[str] = []
    expanded_answer = _expand_markdown_table_rows(answer)
    for sentence in _split_sentences(expanded_answer):
        if _INSUFFICIENT_PATTERN.search(sentence):
            continue
        cited_pages = extract_cited_pages(sentence)
        claim = _strip_math_notation(_strip_citations(sentence))
        numeric_tokens = extract_numeric_claims(claim, strip_math=False)
        if not numeric_tokens:
            continue
        numbers: list[str] = []
        display_by_key: dict[str, str] = {}
        for token in numeric_tokens:
            key = token["key"]
            if key not in display_by_key:
                display_by_key[key] = token["raw"]
            if key not in numbers:
                numbers.append(key)
        if cited_pages:
            scope_pages = cited_pages
            unsupported_message = (
                "Numeric value '{number}' in the cited claim is not present "
                "on cited Page(s) {pages}."
            )
        else:
            # Bare list markers and numeric fragments (for example "1." split
            # from a numbered list item) are not factual numerical claims.
            if not _content_tokens(claim):
                continue
            scope_pages = _relevant_numeric_pages(claim, page_texts)
            if scope_pages:
                unsupported_message = (
                    "Numeric value '{number}' in the uncited claim is not "
                    "present on relevant Page(s) {pages}."
                )
            else:
                unsupported_message = (
                    "Numeric value '{number}' in the uncited claim is not "
                    "supported by relevant context."
                )
        for number in numbers:
            supported = any(
                _number_appears_in_text(number, page_texts.get(page, ""))
                for page in scope_pages
            )
            if supported:
                continue
            message = unsupported_message.format(
                number=display_by_key.get(number, number),
                pages=", ".join(str(page) for page in scope_pages),
            )
            if message not in warnings:
                warnings.append(message)
    return warnings


_ABBREVIATION_ENDING_RE = re.compile(
    r"(?:\b[A-Z]|\bet\s+al|\be\.g|\bi\.e|\bvs|\bFig|\bEq)\.$"
)
_STANDALONE_CITATION_RE = re.compile(
    r"^[\(\[]\s*(?:Pages?|pp?\.)\s*\d+"
    r"(?:\s*(?:,|and|&|[-–])\s*\d+)*\s*[\)\]](?:\.)?$",
    flags=re.IGNORECASE,
)


def _split_sentences(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    normalized = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n"))
    chunks: list[str] = []
    for line in normalized.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$(\[])", line)
            if part.strip()
        ]
        merged: list[str] = []
        for part in parts:
            if merged and _ABBREVIATION_ENDING_RE.search(merged[-1]):
                merged[-1] = f"{merged[-1]} {part}"
            elif merged and _STANDALONE_CITATION_RE.match(part):
                # ``Fact. (Page 2)`` is a single cited claim; keep a citation
                # that follows a sentence break attached to the preceding claim
                # so citation and numeric checks validate the right page.
                merged[-1] = f"{merged[-1]} {part}"
            else:
                merged.append(part)
        chunks.extend(merged)
    return chunks


def _stem(token: str) -> str:
    word = token.lower()
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("es") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _content_tokens(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    tokens: list[str] = []
    for raw in _WORD_PATTERN.findall(text):
        lowered = raw.lower()
        if len(lowered) < 2 or lowered in _STOPWORDS:
            continue
        tokens.append(_stem(lowered))
    return tokens


def _tokens_match(left: str, right: str) -> bool:
    if left == right:
        return True
    if min(len(left), len(right)) >= 5:
        return left[:5] == right[:5]
    return False


def _shared_token_count(left_tokens: Iterable[str], right_tokens: Iterable[str]) -> int:
    left = set(left_tokens)
    right = set(right_tokens)
    if not left or not right:
        return 0
    shared = 0
    for token in left:
        if any(_tokens_match(token, candidate) for candidate in right):
            shared += 1
    return shared


def _read_braced_group(text: str, position: int) -> tuple[str, int] | None:
    if position >= len(text) or text[position] != "{":
        return None
    depth = 0
    for index in range(position, len(text)):
        character = text[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[position + 1:index], index + 1
    return text[position + 1:], len(text)


def _linearize_latex(text: str) -> str:
    """Convert common LaTeX math markup into a linear text representation."""
    if not isinstance(text, str):
        return ""
    value = text.replace("$", " ")
    for token in ("\\[", "\\]", "\\(", "\\)"):
        value = value.replace(token, " ")

    # Expand innermost \frac{...}{...} first.
    for _ in range(60):
        index = value.rfind("\\frac")
        if index == -1:
            break
        position = index + len("\\frac")
        while position < len(value) and value[position].isspace():
            position += 1
        numerator_group = _read_braced_group(value, position)
        if numerator_group is None:
            value = value[:index] + " " + value[index + len("\\frac"):]
            continue
        numerator, position = numerator_group
        while position < len(value) and value[position].isspace():
            position += 1
        denominator_group = _read_braced_group(value, position)
        if denominator_group is None:
            value = value[:index] + f"({numerator})" + value[position:]
            continue
        denominator, end = denominator_group
        value = value[:index] + f"({numerator})/({denominator})" + value[end:]

    for _ in range(60):
        index = value.rfind("\\sqrt")
        if index == -1:
            break
        position = index + len("\\sqrt")
        while position < len(value) and value[position].isspace():
            position += 1
        if position < len(value) and value[position] == "[":
            closing = value.find("]", position)
            if closing != -1:
                position = closing + 1
                while position < len(value) and value[position].isspace():
                    position += 1
        group = _read_braced_group(value, position)
        if group is not None:
            inner, end = group
            value = value[:index] + f"√({inner})" + value[end:]
        else:
            match = re.match(r"\s*([A-Za-z0-9])", value[position:])
            if match:
                value = (
                    value[:index]
                    + f"√({match.group(1)})"
                    + value[position + match.end():]
                )
            else:
                value = value[:index] + "√" + value[position:]

    for _ in range(60):
        match = re.search(
            r"\\(?:text|mathrm|mathbf|mathit|operatorname|mathcal|mathsf|mathtt|textrm)\s*\{",
            value,
        )
        if match is None:
            break
        brace = value.find("{", match.start())
        group = _read_braced_group(value, brace)
        if group is None:
            break
        inner, end = group
        value = value[:match.start()] + inner + value[end:]

    replacements = (
        ("\\left", ""), ("\\right", ""), ("\\,", " "), ("\\;", " "),
        ("\\!", " "), ("\\quad", " "), ("\\qquad", " "), ("\\cdot", "·"),
        ("\\times", "·"), ("\\ast", "·"), ("\\star", "·"), ("\\leq", "≤"),
        ("\\le", "≤"), ("\\geq", "≥"), ("\\ge", "≥"), ("\\neq", "≠"),
        ("\\ne", "≠"), ("\\infty", "∞"), ("\\sqrt", "√"), ("\\{", "{"),
        ("\\}", "}"), ("\\|", "|"),
    )
    for old, new in replacements:
        value = value.replace(old, new)
    value = re.sub(r"\\([A-Za-z]+)", r"\1", value)
    value = value.replace("\\", " ")
    value = re.sub(r"[ \t]+", " ", value)
    return value


_EQUATION_LHS_PATTERN = re.compile(
    r"(?P<lhs>[A-Za-z][A-Za-z0-9]*"
    r"(?:\s*(?:_|\^)\s*\{[^{}]{0,30}\})?"
    r"(?:\s*\([^()\n]{0,80}\))?)\s*="
)


def _equation_rhs(text: str, start: int) -> str:
    tail = text[start:start + 280]
    lines = tail.split("\n")
    kept: list[str] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if index == 0:
            kept.append(line)
            continue
        if not stripped:
            break
        if (
            re.match(r"^[A-Za-z][a-z]{2,}\b", stripped)
            and not re.match(
                r"^(?:softmax|sqrt|sin|cos|tan|log|max|min|exp)\b",
                stripped,
                flags=re.IGNORECASE,
            )
        ):
            break
        kept.append(stripped)
    rhs = " ".join(part.strip() for part in kept if part.strip())
    rhs_parts = re.split(r"\s\(\d+\)", rhs, maxsplit=1)
    rhs = rhs_parts[0]
    if len(rhs_parts) > 1:
        # Old/extracted equations sometimes flatten a stacked fraction into
        # "numerator (equation_number) denominator" order. Keep a trailing
        # radical/denominator token with the equation instead of discarding it
        # after the equation number.
        trailing_math = re.match(
            r"\s*(√\s*(?:\([^()]*\)|\{[^{}]*\}|[A-Za-z0-9_]+))",
            rhs_parts[1],
        )
        if trailing_math:
            rhs = f"{rhs} {trailing_math.group(1)}"
    for pattern in (
        r"\(Page\s*\d+",
        r"\bwhere\b",
        r"\s+(?:This|These|That|Those)\s+"
        r"(?:formula|equation|expression|value|values|result|results|"
        r"relationship|relation)\b",
        r"\.\s+[A-Z]",
        r"\s;\s",
    ):
        match = re.search(pattern, rhs)
        if match:
            rhs = rhs[:match.start()]
    return re.sub(r"\s+", " ", rhs).strip(" .,;:")


def extract_equations(text: str) -> dict[str, str]:
    """Extract ``lhs = rhs`` equations keyed by normalized left-hand side."""
    linear = _linearize_latex(text)
    equations: dict[str, str] = {}
    for match in _EQUATION_LHS_PATTERN.finditer(linear):
        lhs = match.group("lhs").strip()
        rhs = _equation_rhs(linear, match.end())
        if not rhs:
            continue
        key = re.sub(r"\s+", "", lhs).lower()
        if key and key not in equations:
            equations[key] = rhs
    return equations


_SCRIPT_BRACED_PATTERN = re.compile(
    r"([A-Za-z0-9])\s*([_^])\s*\{([^{}]{1,24})\}"
)
_SCRIPT_PLAIN_PATTERN = re.compile(
    r"([A-Za-z0-9])\s*(?:_\s*([A-Za-z0-9]+)|\^\s*([+-]?[0-9]+|[A-Za-z]))"
)


def _math_signature(expression: str) -> dict[str, Any]:
    scripts: set[tuple[str, str, str]] = set()
    for match in _SCRIPT_BRACED_PATTERN.finditer(expression):
        base, kind, value = match.groups()
        scripts.add((base.lower(), kind, value.lower().replace(" ", "")))
    for match in _SCRIPT_PLAIN_PATTERN.finditer(expression):
        base, subscript, superscript = match.groups()
        if subscript is not None:
            scripts.add((base.lower(), "_", subscript.lower()))
        elif superscript is not None:
            scripts.add((base.lower(), "^", superscript.lower()))
    upper_order = "".join(
        character
        for word in re.findall(r"[A-Za-z]+", expression)
        for character in word
        if character.isupper()
    )
    upper = set(upper_order)
    return {
        "scripts": scripts,
        "upper": upper,
        "upper_order": upper_order,
    }


_RADICAL_PATTERN = re.compile(
    r"√\s*(?:\(([^()]*)\)|\{([^{}]*)\}|"
    r"([A-Za-z0-9]+(?:_(?:\{[^{}]*\}|[A-Za-z0-9]+))?))"
)


def _radical_signatures(expression: str) -> set[str]:
    signatures: set[str] = set()
    for match in _RADICAL_PATTERN.finditer(expression):
        inner = next(
            (group for group in match.groups() if group is not None),
            "",
        )
        normalized = re.sub(r"[^a-z0-9]", "", inner.lower())
        if normalized:
            signatures.add(normalized)
    return signatures


def _format_equation_key(key: str) -> str:
    return key or "equation"


def find_math_warnings(answer: str, context: str) -> list[str]:
    """Flag structural symbol/script mismatches in shared equations."""
    answer_equations = extract_equations(answer)
    if not answer_equations:
        return []
    context_equations = extract_equations(context)
    if not context_equations:
        return []

    warnings: list[str] = []
    for key, answer_rhs in answer_equations.items():
        context_rhs = context_equations.get(key)
        if context_rhs is None:
            continue
        name = _format_equation_key(key)
        answer_signature = _math_signature(answer_rhs)
        context_signature = _math_signature(context_rhs)

        missing_symbols = sorted(context_signature["upper"] - answer_signature["upper"])
        if missing_symbols:
            warnings.append(
                f"Equation {name}: answer omits or changes source symbol(s) "
                f"{', '.join(missing_symbols)} present in the matched excerpt."
            )

        context_order = context_signature["upper_order"]
        answer_order = answer_signature["upper_order"]
        if (
            len(context_order) >= 2
            and answer_order
            and answer_order != context_order
        ):
            warnings.append(
                f"Equation {name}: answer symbol order '{answer_order}' "
                f"does not match source symbol order '{context_order}'."
            )

        source_radicals = _radical_signatures(context_rhs)
        answer_radicals = _radical_signatures(answer_rhs)
        for radical in sorted(source_radicals - answer_radicals):
            warnings.append(
                f"Equation {name}: answer omits source radical/scaling term "
                f"'√{radical}' present in the matched excerpt."
            )
        if source_radicals and re.search(
            r"(?:divide|dividing|divides|scal(?:e|es|ed|ing)|fraction|"
            r"denominator|reciprocal)[^.\n]{0,100}√",
            context or "",
            flags=re.IGNORECASE,
        ):
            if not re.search(r"(?:/|÷)\s*\(*\s*√", answer_rhs):
                warnings.append(
                    f"Equation {name}: source applies a square-root scaling "
                    "factor as a divisor, but the answer equation does not "
                    "divide by the radical."
                )

        context_scripts = context_signature["scripts"]
        answer_scripts = answer_signature["scripts"]
        if not context_scripts:
            continue

        context_superscripts = {
            (base, value)
            for base, kind, value in context_scripts
            if kind == "^"
        }
        context_subscripts_by_base: dict[str, set[str]] = {}
        for base, kind, value in context_scripts:
            if kind == "_":
                context_subscripts_by_base.setdefault(base, set()).add(value)

        for base, kind, value in sorted(answer_scripts):
            if kind == "^":
                if context_superscripts and (base, value) not in context_superscripts:
                    warnings.append(
                        f"Equation {name}: superscript {base}^{{{value}}} does "
                        "not match the source equation superscripts."
                    )
            elif kind == "_":
                source_values = context_subscripts_by_base.get(base)
                if source_values and value not in source_values:
                    warnings.append(
                        f"Equation {name}: subscript {base}_{{{value}}} does "
                        "not match the source equation subscript(s)."
                    )

        answer_superscripts = {
            (base, value)
            for base, kind, value in answer_scripts
            if kind == "^"
        }
        for base, value in sorted(context_superscripts - answer_superscripts):
            warnings.append(
                f"Equation {name}: source superscript {base}^{{{value}}} "
                "is missing from the answer equation."
            )

    deduped: list[str] = []
    for warning in warnings:
        if warning not in deduped:
            deduped.append(warning)
    return deduped


def extract_requested_item_count(question: str) -> int | None:
    """Return N when the question explicitly asks for N list-like items."""
    if not isinstance(question, str) or not question.strip():
        return None
    lowered = question.lower()
    if not re.search(
        r"\b(?:what\s+(?:are|were)|list|name|give|state|describe|mention|"
        r"identify|enumerate|explain|provide|outline)\b",
        lowered,
    ):
        return None
    count_pattern = r"(?:\d+|" + "|".join(_NUMBER_WORDS) + r")"
    for match in re.finditer(rf"\b({count_pattern})\b", lowered):
        raw_count = match.group(1)
        count = int(raw_count) if raw_count.isdigit() else _NUMBER_WORDS[raw_count]
        if not 1 <= count <= 10:
            continue
        following_words = re.findall(r"[a-z][a-z-]*", lowered[match.end():])[:4]
        for word in following_words:
            if word in _STOPWORDS:
                break
            if word in _ENUMERATION_NOUNS or (
                word.endswith("s")
                and len(word) > 3
                and not word.endswith(("ss", "us", "is"))
            ):
                return count
    return None


def _extract_answer_items(answer: str) -> list[str]:
    """Extract explicitly enumerated items (numbered, bullet, ordinal prose)."""
    if not isinstance(answer, str) or not answer.strip():
        return []

    items: list[str] = []
    current: str | None = None
    marker_re = re.compile(r"^(?:\(?(\d+)[\.\)\:]|([-*•]))\s+(.*)$")
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line:
            if current is not None:
                items.append(current)
                current = None
            continue
        match = marker_re.match(line)
        if match:
            if current is not None:
                items.append(current)
            current = match.group(3).strip()
        elif current is not None:
            current = f"{current} {line}".strip()
    if current is not None:
        items.append(current)
    if len(items) >= 2:
        return [item for item in items if item]

    inline_markers = list(
        re.finditer(r"(?:^|\s)(?:\((\d+)\)|(\d+)[\.\)])\s+(?=\S)", answer)
    )
    inline_items: list[str] = []
    if len(inline_markers) >= 2:
        numbers = [
            int(match.group(1) or match.group(2)) for match in inline_markers
        ]
        if numbers == list(range(1, len(numbers) + 1)):
            for index, match in enumerate(inline_markers):
                end = (
                    inline_markers[index + 1].start()
                    if index + 1 < len(inline_markers)
                    else len(answer)
                )
                inline_items.append(answer[match.end():end].strip())
    if len(inline_items) >= 2:
        return [item for item in inline_items if item]

    ordinal_markers = list(
        re.finditer(
            r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
            r"tenth)\b[,:]\s*",
            answer,
            flags=re.IGNORECASE,
        )
    )
    ordinal_items: list[str] = []
    if len(ordinal_markers) >= 2:
        for index, match in enumerate(ordinal_markers):
            end = (
                ordinal_markers[index + 1].start()
                if index + 1 < len(ordinal_markers)
                else len(answer)
            )
            ordinal_items.append(answer[match.end():end].strip())
    return [item for item in ordinal_items if item]


def _extract_source_enumeration(context: str, expected_count: int) -> list[str]:
    """Find an explicit source enumeration (One/Another/The third, ...)."""
    if expected_count <= 1:
        return []
    sentences = _split_sentences(context)
    ordinal_map = {
        "one": 1, "first": 1, "another": 2, "second": 2, "next": 2,
        "third": 3, "three": 3, "fourth": 4, "four": 4, "fifth": 5,
        "fifthly": 5, "sixth": 6, "seventh": 7, "eighth": 8,
    }
    markers: list[tuple[int, int, str]] = []
    for index, sentence in enumerate(sentences):
        clean = re.sub(r"^Page\s+\d+\s*:\s*", "", sentence).strip()
        match = re.match(
            r"^(?:the\s+)?(one|first|another|second|next|third|three|fourth|"
            r"four|fifth|sixth|seventh|eighth)\b",
            clean,
            flags=re.IGNORECASE,
        )
        if match is None:
            continue
        ordinal = ordinal_map.get(match.group(1).lower())
        if ordinal is not None:
            markers.append((index, ordinal, clean))
    for start_index, (_, ordinal, _) in enumerate(markers):
        if ordinal != 1:
            continue
        chosen = [markers[start_index][2]]
        wanted = 2
        for candidate_index, candidate_ordinal, sentence in markers[start_index + 1:]:
            if candidate_ordinal == wanted:
                chosen.append(sentence)
                wanted += 1
            if wanted > expected_count:
                break
        if len(chosen) == expected_count:
            return chosen
    return []


def _maximum_item_assignment(
    answer_items: list[str],
    source_items: list[str],
) -> tuple[dict[int, int], list[list[int]]]:
    """Return max-weight one-to-one item matching and the weight matrix."""
    answer_tokens = [_content_tokens(item) for item in answer_items]
    source_tokens = [_content_tokens(item) for item in source_items]
    weights = [
        [_shared_token_count(left, right) for right in source_tokens]
        for left in answer_tokens
    ]
    minimum_shared = 2 if len(source_items) > 1 else 1
    count = len(answer_items)

    def search(index: int, used_mask: int) -> tuple[int, list[tuple[int, int]]]:
        if index == count:
            return 0, []
        best_score, best_pairs = search(index + 1, used_mask)
        for source_index, score in enumerate(weights[index]):
            if used_mask & (1 << source_index):
                continue
            if score < minimum_shared:
                continue
            remaining_score, remaining_pairs = search(
                index + 1, used_mask | (1 << source_index)
            )
            candidate_score = score + remaining_score
            if candidate_score > best_score:
                best_score = candidate_score
                best_pairs = [(index, source_index)] + remaining_pairs
        return best_score, best_pairs

    _, pairs = search(0, 0)
    return dict(pairs), weights


def _enumeration_warnings(
    answer: str,
    context: str,
    question: str,
) -> tuple[int | None, int | None, list[str]]:
    requested = extract_requested_item_count(question)
    items = _extract_answer_items(answer)
    if requested is None:
        return None, (len(items) if len(items) >= 2 else None), []

    warnings: list[str] = []
    if not items:
        warnings.append(
            f"Question requests {requested} item(s), but no explicit "
            "enumerated list was found in the answer."
        )
        return requested, 0, warnings

    if len(items) < requested:
        warnings.append(
            f"Question requests {requested} item(s), but only {len(items)} "
            "were listed."
        )
    elif len(items) > requested:
        warnings.append(
            f"Question requests {requested} item(s), but {len(items)} were listed."
        )

    seen_tokens: list[tuple[int, set[str]]] = []
    for index, item in enumerate(items, start=1):
        tokens = set(_content_tokens(item))
        for previous_index, previous_tokens in seen_tokens:
            union = tokens | previous_tokens
            overlap = len(tokens & previous_tokens)
            if union and overlap / len(union) >= 0.8:
                warnings.append(
                    f"Items {previous_index} and {index} appear to repeat the "
                    "same content rather than distinct items."
                )
                break
        seen_tokens.append((index, tokens))

    context_tokens = _content_tokens(context)
    for index, item in enumerate(items, start=1):
        item_tokens = set(_content_tokens(item))
        if not item_tokens:
            continue
        shared = _shared_token_count(item_tokens, context_tokens)
        required = 2 if len(item_tokens) >= 4 else 1
        if shared < required:
            warnings.append(
                f"Item {index} has little or no lexical support in the "
                "provided excerpts (possible unsupported or substituted item)."
            )

    source_items = _extract_source_enumeration(context, requested)
    if len(source_items) == requested and len(items) >= 1:
        assignment, weights = _maximum_item_assignment(items, source_items)
        matched_sources = set(assignment.values())
        for source_index, source_item in enumerate(source_items, start=1):
            if source_index - 1 not in matched_sources:
                excerpt = re.sub(r"\s+", " ", source_item).strip()[:140]
                warnings.append(
                    f"Source item {source_index} ('{excerpt}') is not distinctly "
                    "covered by the answer items (possible omission or split idea)."
                )
        for item_index, item in enumerate(items, start=1):
            if item_index - 1 not in assignment:
                excerpt = re.sub(r"\s+", " ", item).strip()[:100]
                warnings.append(
                    f"Answer item {item_index} ('{excerpt}') does not match a "
                    "distinct source item (possible substitution or split idea)."
                )
        if len(source_items) > 1:
            best_sources: dict[int, int] = {}
            for item_index, row in enumerate(weights):
                best_score = max(row) if row else 0
                if best_score < 2:
                    continue
                best_sources[item_index] = row.index(best_score)
            for source_index in range(len(source_items)):
                tied = [
                    item_index for item_index, best in best_sources.items()
                    if best == source_index
                ]
                assigned = [
                    item_index for item_index, chosen in assignment.items()
                    if chosen == source_index
                ]
                if len(tied) > 1 and assigned and source_index not in {
                    source for source in range(len(source_items)) if source not in matched_sources
                }:
                    warnings.append(
                        "Multiple answer items align mainly with source item "
                        f"{source_index + 1}, suggesting one idea was split "
                        "across items."
                    )
    return requested, len(items), warnings


_OP_DIRECTION = {
    "<": "low", "≤": "low", "<=": "low",
    ">": "high", "≥": "high", ">=": "high",
}
_OPPOSITE_DIRECTION = {
    "low": "high", "high": "low", "fast": "slow", "slow": "fast",
    "good": "bad", "bad": "good",
}
_COMPARATOR_DIRECTION = {
    "smaller": "low", "less": "low", "fewer": "low", "shorter": "low",
    "lower": "low", "larger": "high", "greater": "high", "bigger": "high",
    "more": "high", "longer": "high", "higher": "high", "faster": "fast",
    "slower": "slow", "better": "good", "worse": "bad",
}
_SYMBOLIC_COMPARISON_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_^{}]{0,12})\s*"
    r"(<=|>=|≤|≥|<|>)\s*([A-Za-z][A-Za-z0-9_^{}]{0,12})(?![A-Za-z0-9_])"
)
_WORD_COMPARISON_PATTERN = re.compile(
    r"(?=\b(?P<left>[A-Za-z][A-Za-z0-9-]*"
    r"(?:\s+[A-Za-z][A-Za-z0-9-]*){0,3})\s+(?:is|are|was|were)\s+"
    r"(?:(?:generally|usually|typically|often|commonly|significantly|"
    r"substantially|considerably|much|far|always|never)\s+)*"
    r"(?P<comp>smaller|less|fewer|larger|greater|bigger|more|shorter|"
    r"longer|higher|lower|faster|slower|better|worse)"
    r"(?P<degree>(?:\s+[A-Za-z][A-Za-z-]*){0,2})\s+than\s+"
    r"(?P<right>[A-Za-z][A-Za-z0-9-]*"
    r"(?:\s+[A-Za-z][A-Za-z0-9-]*){0,3}))",
    flags=re.IGNORECASE,
)
_QUALIFIER_GROUPS = {
    "only": ("only", "solely", "exclusively"),
    "always": ("always",),
    "never": ("never",),
    "exclusively": ("exclusively", "only", "solely"),
}
_QUALIFIER_PATTERN = re.compile(r"\b(only|always|never|exclusively)\b", re.IGNORECASE)


def _entities_from_text(text: str) -> set[str]:
    entities = set(_content_tokens(text))
    for variable in re.findall(r"(?<![A-Za-z])[a-z](?![A-Za-z])", text.lower()):
        entities.add(variable)
    return entities


def _normalize_operand(operand: str) -> str:
    return re.sub(r"[^a-z0-9]", "", operand.lower())


def _extract_comparisons(text: str) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for match in _SYMBOLIC_COMPARISON_PATTERN.finditer(text):
        left, operator, right = match.groups()
        left_key = _normalize_operand(left)
        right_key = _normalize_operand(right)
        if not left_key or not right_key or left_key == right_key:
            continue
        comparisons.append(
            {
                "kind": "symbolic",
                "description": f"{left} {operator} {right}",
                "direction": _OP_DIRECTION[operator],
                "left": left_key,
                "right": right_key,
            }
        )
    for match in _WORD_COMPARISON_PATTERN.finditer(text):
        left = match.group("left")
        comparator = match.group("comp").lower()
        degree = re.sub(r"\s+", " ", match.group("degree") or "").strip()
        right = match.group("right")
        left_entities = _entities_from_text(left)
        right_entities = _entities_from_text(right)
        if not left_entities or not right_entities:
            continue
        phrase = f"{comparator} {degree} than" if degree else f"{comparator} than"
        comparisons.append(
            {
                "kind": "word",
                "description": phrase,
                "direction": _COMPARATOR_DIRECTION[comparator],
                "left": left_entities,
                "right": right_entities,
            }
        )
    return comparisons


def _entity_operand_matches(answer: set[str], context: set[str]) -> bool:
    if not answer or not context:
        return False
    required = min(2, len(answer))
    return len(answer & context) >= required


def _comparison_operands(
    comparison: dict[str, Any],
) -> tuple[set[str], set[str]]:
    if comparison["kind"] == "symbolic":
        return {comparison["left"]}, {comparison["right"]}
    return comparison["left"], comparison["right"]


def _comparison_orientation(
    answer_comparison: dict[str, Any],
    context_comparison: dict[str, Any],
) -> str | None:
    """Return ``aligned``/``swapped`` when operands match, else ``None``."""
    answer_left, answer_right = _comparison_operands(answer_comparison)
    context_left, context_right = _comparison_operands(context_comparison)
    if (
        _entity_operand_matches(answer_left, context_left)
        and _entity_operand_matches(answer_right, context_right)
    ):
        return "aligned"
    if (
        _entity_operand_matches(answer_left, context_right)
        and _entity_operand_matches(answer_right, context_left)
    ):
        return "swapped"
    return None


def _comparison_consistency(
    answer_comparison: dict[str, Any],
    context_comparison: dict[str, Any],
) -> str | None:
    """Return ``consistent``/``conflict`` for a matched pair, else ``None``."""
    orientation = _comparison_orientation(answer_comparison, context_comparison)
    if orientation is None:
        return None
    same_direction = (
        context_comparison["direction"] == answer_comparison["direction"]
    )
    opposite_direction = (
        context_comparison["direction"]
        == _OPPOSITE_DIRECTION.get(answer_comparison["direction"])
    )
    if same_direction:
        return "consistent" if orientation == "aligned" else "conflict"
    if opposite_direction:
        return "consistent" if orientation == "swapped" else "conflict"
    return None


def find_comparison_and_qualifier_warnings(
    answer: str,
    context: str,
) -> tuple[list[str], list[str]]:
    """Check comparison direction and strong qualifiers against context."""
    comparison_warnings: list[str] = []
    context_comparisons: list[dict[str, Any]] = []
    for sentence in _split_sentences(context):
        context_comparisons.extend(_extract_comparisons(sentence))

    for sentence in _split_sentences(answer):
        for comparison in _extract_comparisons(sentence):
            outcomes = {
                _comparison_consistency(comparison, candidate)
                for candidate in context_comparisons
            }
            outcomes.discard(None)
            if "consistent" in outcomes:
                continue
            if "conflict" in outcomes:
                message = (
                    f"Comparison/qualification '{comparison['description']}' "
                    "appears to conflict with the direction stated in the excerpts."
                )
            else:
                message = (
                    f"Comparison/qualification '{comparison['description']}' "
                    "could not be matched to the provided excerpts."
                )
            if message not in comparison_warnings:
                comparison_warnings.append(message)

    qualifier_warnings: list[str] = []
    page_texts = split_context_pages(context)
    if not page_texts:
        return comparison_warnings, qualifier_warnings
    for sentence in _split_sentences(answer):
        cited_pages = extract_cited_pages(sentence)
        if not cited_pages:
            continue
        qualifiers = {
            match.group(1).lower()
            for match in _QUALIFIER_PATTERN.finditer(sentence)
        }
        if not qualifiers:
            continue
        for qualifier in sorted(qualifiers):
            equivalents = _QUALIFIER_GROUPS.get(qualifier, (qualifier,))
            for page in cited_pages:
                page_text = page_texts.get(page)
                if page_text is None:
                    continue
                if not any(
                    re.search(rf"\b{re.escape(word)}\b", page_text, flags=re.IGNORECASE)
                    for word in equivalents
                ):
                    message = (
                        f"Qualifier '{qualifier}' in the claim is not present "
                        f"in the cited Page {page} excerpt."
                    )
                    if message not in qualifier_warnings:
                        qualifier_warnings.append(message)
    return comparison_warnings, qualifier_warnings


def find_citation_support_warnings(
    answer: str,
    context: str,
    available_pages: Iterable[int],
) -> list[str]:
    """Flag cited claims with no lexical/formula overlap on the cited page."""
    page_texts = split_context_pages(context)
    if not page_texts:
        return []
    page_tokens = {
        page: set(_content_tokens(text)) for page, text in page_texts.items()
    }
    page_big_o = {
        page: {
            _normalize_complexity(match.group(1))
            for match in _BIG_O_PATTERN.finditer(text)
        }
        for page, text in page_texts.items()
    }
    page_equations = {
        page: set(extract_equations(text)) for page, text in page_texts.items()
    }
    available = sorted({
        page for page in available_pages
        if isinstance(page, int) and not isinstance(page, bool) and page > 0
    })

    def support_metrics(sentence_tokens: set[str], big_os: set[str],
                        equations: set[str], page: int) -> tuple[int, int]:
        if page not in page_texts:
            return 0, 0
        shared_tokens = _shared_token_count(
            sentence_tokens, page_tokens.get(page, set())
        )
        formula_matches = len(big_os & page_big_o.get(page, set())) + len(
            equations & page_equations.get(page, set())
        )
        return shared_tokens, formula_matches

    def support_score(sentence_tokens: set[str], big_os: set[str],
                      equations: set[str], page: int) -> int:
        shared_tokens, formula_matches = support_metrics(
            sentence_tokens, big_os, equations, page
        )
        return shared_tokens + 2 * formula_matches

    warnings: list[str] = []
    for sentence in _split_sentences(answer):
        cited_pages = extract_cited_pages(sentence)
        if not cited_pages or _INSUFFICIENT_PATTERN.search(sentence):
            continue
        claim = _strip_citations(sentence)
        claim_tokens = set(_content_tokens(claim))
        claim_big_os = {
            _normalize_complexity(match.group(1))
            for match in _BIG_O_PATTERN.finditer(claim)
        }
        claim_equations = set(extract_equations(claim))
        if not claim_tokens and not claim_big_os and not claim_equations:
            continue
        # Short claims commonly contain one meaningful term plus a harmless
        # qualifier (for example, "Attention uses softmax"). Requiring two
        # shared tokens for those claims creates false citation failures when
        # the excerpt is concise. Longer claims still require proportionate
        # lexical support.
        required_overlap = (
            1 if len(claim_tokens) <= 4
            else max(2, (len(claim_tokens) + 4) // 5)
        )
        for page in cited_pages:
            if page not in available or page not in page_texts:
                continue
            shared_tokens, formula_matches = support_metrics(
                claim_tokens, claim_big_os, claim_equations, page
            )
            if formula_matches > 0 or shared_tokens >= required_overlap:
                continue
            best_other = None
            best_score = 0
            for candidate in available:
                if candidate == page or candidate not in page_texts:
                    continue
                score = support_score(
                    claim_tokens, claim_big_os, claim_equations, candidate
                )
                if score > best_score:
                    best_score = score
                    best_other = candidate
            if best_other is not None and best_score >= 2:
                message = (
                    f"Claim cites Page {page}, but its wording/formula matches "
                    f"Page {best_other} better; verify the citation supports the claim."
                )
            elif shared_tokens == 0 and formula_matches == 0:
                excerpt = re.sub(r"\s+", " ", claim).strip()[:100]
                message = (
                    f"Citation (Page {page}) has no lexical or formula overlap "
                    f"with its claim: '{excerpt}'."
                )
            else:
                excerpt = re.sub(r"\s+", " ", claim).strip()[:100]
                message = (
                    f"Citation (Page {page}) has only weak lexical overlap "
                    f"with its claim (verify the reference): '{excerpt}'."
                )
            if message not in warnings:
                warnings.append(message)
    return warnings


_ATTRIBUTION_CUES = (
    r"introduced|invented|discovered|proposed|created|developed|designed|"
    r"authored|written|wrote|originated|pioneered|founded|"
    r"first\s+(?:described|proposed|introduced|presented|demonstrated|"
    r"created|discovered)"
)
_AGENT_PHRASE_PATTERN = (
    r"(?:[A-Z]\.\s*){0,4}[A-Za-z][^.;!?\n()\[\]]{0,120}"
)
_PASSIVE_ATTRIBUTION_RE = re.compile(
    rf"\b(?P<cue>{_ATTRIBUTION_CUES})\b"
    r"(?P<between>[^.;!?\n]{0,80}?)\bby\s+"
    rf"(?P<agent>{_AGENT_PHRASE_PATTERN})",
    flags=re.IGNORECASE,
)
_TO_ATTRIBUTION_RE = re.compile(
    r"\b(?P<cue>attributed|credited|ascribed)\b"
    r"(?P<between>[^.;!?\n]{0,40}?)\b(?:to|with)\s+"
    rf"(?P<agent>{_AGENT_PHRASE_PATTERN})",
    flags=re.IGNORECASE,
)
_ACTIVE_ATTRIBUTION_RE = re.compile(
    rf"(?<![A-Za-z])(?P<agent>"
    rf"(?:[A-Z]\.\s*){{1,3}}[A-Z][A-Za-z'’-]+"
    rf"|[A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){{0,3}})"
    rf"(?:\s+et\s+al\.?)?"
    rf"(?:\s+and\s+(?:colleagues|others|coworkers))?"
    rf"\s+(?P<cue>{_ATTRIBUTION_CUES})\b"
)
_ATTRIBUTION_PHRASE_RE = re.compile(
    rf"\b(?P<cue>{_ATTRIBUTION_CUES})\b"
    r"(?P<between>[^.;!?\n]{0,40}?)\bby\b"
    r"|\b(?P<tcue>attributed|credited|ascribed)\b"
    r"(?P<tbetween>[^.;!?\n]{0,30}?)\b(?:to|with)\b",
    flags=re.IGNORECASE,
)
_NEGATION_BEFORE_ATTRIBUTION_RE = re.compile(
    r"\b(?:not|never|no|neither|nor|incorrectly|falsely|wrongly|mistakenly)\b"
    r"(?:\s+[A-Za-z'’-]+){0,3}\s*$",
    flags=re.IGNORECASE,
)
_SELF_ATTRIBUTION_RE = re.compile(
    r"\b(?:we|the authors|this paper|our (?:paper|work|team|study))\b"
    r"[^.\n]{0,80}\b(?:propose|introduce|present|develop|describe|design|"
    r"study|report|show)\b",
    flags=re.IGNORECASE,
)
_NAME_SPAN_PATTERN = re.compile(
    r"(?:[A-Z]\.\s*){1,3}[A-Z][A-Za-z'’.-]+"
    r"|[A-Z][A-Za-z'’.-]+(?:\s+(?:(?:[A-Z]\.\s*){1,3})?"
    r"[A-Z][A-Za-z'’.-]+)+"
    r"|[A-Z][A-Za-z'’.-]+"
)
_NON_AGENT_NAME_TOKENS = {
    "a", "an", "the", "this", "these", "those", "that", "it", "its", "they",
    "their", "he", "she", "his", "her", "we", "our", "i", "you", "your",
    "in", "on", "at", "by", "from", "with", "for", "of", "to", "and", "or",
    "but", "as", "into", "during", "after", "before", "while", "when",
    "where", "which", "who", "whom", "whose", "what", "how", "why", "if",
    "then", "than", "also", "however", "although", "though", "therefore",
    "thus", "overall", "finally", "first", "second", "third", "one", "two",
    "three", "some", "many", "most", "all", "both", "each", "such", "no",
    "not", "only", "new", "novel", "page", "pages", "figure", "table",
    "section", "paper", "document", "excerpt", "excerpts", "author",
    "authors", "researcher", "researchers", "team", "teams", "work", "works",
    "method", "methods", "model", "models", "approach", "approaches",
    "architecture", "architectures", "network", "networks", "transformer",
    "transformers", "attention", "abstract", "introduction", "conclusion",
    "example", "examples", "study", "article", "text", "context", "evidence",
    "et", "al", "colleagues", "others", "coworkers", "jr", "sr",
}
_NAME_MATCH_IGNORE = {
    "de", "del", "della", "der", "den", "di", "da", "du", "la", "le", "van",
    "von", "bin", "ibn", "al", "el", "et", "jr", "sr", "ii", "iii", "iv",
    "dr", "prof", "at", "by", "in", "on", "of", "to",
}


def _fold_for_name_matching(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    ).lower()


def _name_match_terms(name: str) -> list[str]:
    folded = _fold_for_name_matching(name)
    terms: list[str] = []
    for token in re.findall(r"[a-z0-9]+", folded):
        if (
            len(token) >= 2
            and token not in _NAME_MATCH_IGNORE
            and token not in terms
        ):
            terms.append(token)
    return terms


def _find_name_occurrences(text: str, terms: list[str]) -> list[int]:
    if not terms:
        return []
    folded = _fold_for_name_matching(text)
    positions_by_term: list[list[int]] = []
    for term in terms:
        positions = [
            match.start()
            for match in re.finditer(
                rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])",
                folded,
            )
        ]
        if not positions:
            return []
        positions_by_term.append(positions)
    occurrences: list[int] = []
    for position in positions_by_term[0]:
        if all(
            any(abs(position - other) <= 70 for other in positions)
            for positions in positions_by_term[1:]
        ):
            if not any(
                abs(position - existing) <= 20 for existing in occurrences
            ):
                occurrences.append(position)
    return occurrences


def _looks_like_reference_passage(page_text: str, position: int) -> bool:
    line_start = page_text.rfind("\n", 0, position) + 1
    line_end = page_text.find("\n", position)
    if line_end == -1:
        line_end = len(page_text)
    line = page_text[line_start:line_end]
    if re.match(r"\s*\[\d+\]", line):
        return True
    window = page_text[
        max(0, position - 220):min(len(page_text), position + 260)
    ]
    if re.search(
        r"\barXiv\b|\bpreprint\b|\bdoi\b|\bProc\.\s|\bProceedings\b|"
        r"\bJournal\b",
        window,
        flags=re.IGNORECASE,
    ):
        nearby = page_text[
            max(0, position - 120):min(len(page_text), position + 180)
        ]
        if re.search(
            r"\[\d+\]|\b(?:19|20)\d{2}\b|,\s*[A-Z]\.\s*[A-Z]",
            nearby,
        ):
            return True
    heading = page_text[max(0, position - 800):position]
    if re.search(
        r"(?im)^\s*(?:references|bibliography|works\s+cited)\s*$",
        heading,
    ):
        if re.search(
            r"\[\d+\]|\barXiv\b|\bpreprint\b|\b(?:19|20)\d{2}\b",
            window,
            flags=re.IGNORECASE,
        ):
            return True
    return False


def _has_positive_attribution_phrase(text: str) -> bool:
    for match in _ATTRIBUTION_PHRASE_RE.finditer(text):
        before = text[max(0, match.start() - 30):match.start()]
        if _NEGATION_BEFORE_ATTRIBUTION_RE.search(before):
            continue
        groups = match.groupdict()
        between = groups.get("between") or groups.get("tbetween") or ""
        if re.search(r"\b(?:not|never|no)\b", between, flags=re.IGNORECASE):
            continue
        return True
    return False


def _self_attribution_supports(
    page: int,
    page_text: str,
    position: int,
) -> bool:
    if page != 1 or position > 1500:
        return False
    if not _SELF_ATTRIBUTION_RE.search(page_text):
        return False
    return not _looks_like_reference_passage(page_text, position)


def _attribution_status_on_page(
    page: int,
    page_text: str,
    name_terms: list[str],
) -> str:
    occurrences = _find_name_occurrences(page_text, name_terms)
    if not occurrences:
        return "absent"
    non_reference = False
    for position in occurrences:
        if _looks_like_reference_passage(page_text, position):
            continue
        non_reference = True
        window = page_text[
            max(0, position - 260):min(len(page_text), position + 260)
        ]
        if _has_positive_attribution_phrase(window):
            return "supported"
        for match in _ACTIVE_ATTRIBUTION_RE.finditer(window):
            agent_terms = _name_match_terms(match.group("agent"))
            if name_terms[-1] in agent_terms:
                return "supported"
        if _self_attribution_supports(page, page_text, position):
            return "supported"
    if not non_reference:
        return "reference_only"
    return "name_only"


def _agent_names(agent: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", agent).strip(" ,.;:")
    cleaned = re.sub(r"\bet\s+al\.?", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(?:and\s+)?(?:colleagues|others|coworkers)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:who|which|that|whose|where|when|while)\b.*$",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:in|during|around|since)\s+(?:1[5-9]\d{2}|20\d{2})\b.*$",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    names: list[str] = []
    for part in re.split(
        r"\s*(?:,|;|&|\band\b)\s*",
        cleaned,
        flags=re.IGNORECASE,
    ):
        part = part.strip(" .,;:")
        part = re.sub(
            r"^(?:the|a|an|this|that|these|those)\s+",
            "",
            part,
            flags=re.IGNORECASE,
        )
        if not part:
            continue
        for match in _NAME_SPAN_PATTERN.finditer(part):
            candidate = match.group(0).strip(" .,;:-")
            candidate = re.sub(r"['’]s$", "", candidate)
            if not candidate:
                continue
            tokens = [
                token.lower().strip(".")
                for token in candidate.split()
            ]
            if not tokens or all(
                token in _NON_AGENT_NAME_TOKENS for token in tokens
            ):
                continue
            if candidate not in names:
                names.append(candidate)
    return names


def _extract_attribution_records(
    sentence: str,
) -> list[tuple[str, str, list[str]]]:
    records: list[tuple[str, str, list[str]]] = []
    for pattern in (
        _PASSIVE_ATTRIBUTION_RE,
        _TO_ATTRIBUTION_RE,
        _ACTIVE_ATTRIBUTION_RE,
    ):
        for match in pattern.finditer(sentence):
            groups = match.groupdict()
            cue = groups.get("cue") or ""
            start = match.start("cue")
            preceding = sentence[max(0, start - 45):start]
            if _NEGATION_BEFORE_ATTRIBUTION_RE.search(preceding):
                continue
            between = groups.get("between") or ""
            if re.search(
                r"\b(?:not|never|no)\b", between, flags=re.IGNORECASE
            ):
                continue
            agent = (groups.get("agent") or "").strip(" ,.;:")
            records.append(
                (
                    re.sub(r"\s+", " ", cue).lower(),
                    agent,
                    _agent_names(agent),
                )
            )
    return records


def find_attribution_warnings(
    answer: str,
    context: str,
    available_pages: Iterable[int] | None = None,
) -> list[str]:
    """Flag unsupported named invention, authorship, or historical claims."""
    if not isinstance(answer, str) or not answer.strip():
        return []
    page_texts = split_context_pages(context)
    if not page_texts:
        return []
    if available_pages is None:
        available = sorted(page_texts)
    else:
        available = sorted({
            page
            for page in available_pages
            if isinstance(page, int)
            and not isinstance(page, bool)
            and page > 0
        })
    warnings: list[str] = []

    def add(message: str) -> None:
        if message not in warnings:
            warnings.append(message)

    for sentence in _split_sentences(answer):
        if _INSUFFICIENT_PATTERN.search(sentence):
            continue
        records = _extract_attribution_records(sentence)
        if not records:
            continue
        cited_pages = [
            page for page in extract_cited_pages(sentence)
            if page in available and page in page_texts
        ]
        scope_pages = cited_pages or [
            page for page in available if page in page_texts
        ]
        if not scope_pages:
            continue
        for cue, _agent, names in records:
            for name in names:
                terms = _name_match_terms(name)
                if not terms:
                    continue
                statuses = {
                    page: _attribution_status_on_page(
                        page, page_texts[page], terms
                    )
                    for page in scope_pages
                }
                if any(status == "supported" for status in statuses.values()):
                    continue
                global_statuses = {
                    page: _attribution_status_on_page(
                        page, page_texts[page], terms
                    )
                    for page in sorted(page_texts)
                    if page in available
                }
                present_pages = [
                    page for page, status in global_statuses.items()
                    if status != "absent"
                ]
                if not present_pages:
                    add(
                        f"Attribution to '{name}' ({cue}) is not supported: "
                        "the name does not appear in the provided excerpts."
                    )
                    continue
                if cited_pages and not any(
                    page in present_pages for page in cited_pages
                ):
                    cited_label = ", ".join(
                        str(page) for page in cited_pages
                    )
                    present_label = ", ".join(
                        str(page) for page in present_pages
                    )
                    add(
                        f"Attribution to '{name}' ({cue}) is not supported by "
                        f"cited Page(s) {cited_label}; the name appears on "
                        f"Page(s) {present_label}, not in the cited excerpt."
                    )
                    continue
                if all(
                    global_statuses[page] == "reference_only"
                    for page in present_pages
                ):
                    pages_label = ", ".join(
                        str(page) for page in present_pages
                    )
                    add(
                        f"Attribution to '{name}' ({cue}) is not supported: "
                        "the name appears only in a reference/bibliography "
                        f"passage (Page(s) {pages_label}), which does not "
                        "establish authorship or invention."
                    )
                    continue
                pages_label = ", ".join(
                    str(page) for page in present_pages
                )
                add(
                    f"Attribution to '{name}' ({cue}) is not explicitly "
                    "supported: the name appears on "
                    f"Page(s) {pages_label}, but the excerpt does not state "
                    "that this person or group introduced, invented, "
                    "proposed, or wrote the claimed work."
                )
        clean_sentence = _strip_citations(sentence)
        for year in sorted(set(re.findall(
            r"\b(?:1[5-9]\d{2}|20[0-4]\d)\b",
            clean_sentence,
        ))):
            if not any(
                re.search(rf"\b{year}\b", page_texts[page])
                for page in scope_pages
            ):
                add(
                    f"Year '{year}' in an attribution/historical claim is "
                    "not present in the cited excerpt(s)."
                )
    return warnings


def find_uncited_claim_warnings(
    answer: str,
    context: str,
) -> list[str]:
    """Flag substantial factual sentences that have no page citation.

    Short transitions, headings, explicit abstentions, and sentences that do
    carry a page citation are left alone. The check is deliberately lexical:
    it catches answers that hide fabricated or extra claims in uncited
    sentences next to a cited sentence.
    """
    if not isinstance(answer, str) or not answer.strip():
        return []
    if not split_context_pages(context):
        return []
    warnings: list[str] = []
    for sentence in _split_sentences(answer):
        if extract_cited_pages(sentence):
            continue
        if _INSUFFICIENT_PATTERN.search(sentence):
            continue
        stripped = sentence.strip()
        if stripped.endswith(":"):
            continue
        claim = _strip_citations(stripped)
        tokens = set(_content_tokens(claim))
        if len(tokens) < 6:
            continue
        excerpt = re.sub(r"\s+", " ", claim).strip()[:100]
        message = (
            "Uncited factual claim (add a supporting (Page N) citation or "
            f"state that the evidence is insufficient): '{excerpt}'."
        )
        if message not in warnings:
            warnings.append(message)
    return warnings


def select_answer_sources(
    answer: str,
    page_entries: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep cited evidence pages plus uncited pages supporting the answer.

    Expanded context can legitimately include more pages than the answer
    explicitly cites, so those pages must remain visible as sources when they
    share substantive terms, formulas, or equations with the answer. Uncited
    pages with no such support (for example an unrelated author page or a
    different formula) are omitted from the response metadata.
    """
    entries = [
        entry
        for entry in page_entries
        if isinstance(entry, dict)
        and isinstance(entry.get("page"), int)
        and not isinstance(entry.get("page"), bool)
        and isinstance(entry.get("text"), str)
    ]
    if not entries:
        return []
    answer_text = answer if isinstance(answer, str) else ""
    cited_pages = set(extract_cited_pages(answer_text))
    claim = _strip_citations(answer_text)
    answer_tokens = set(_content_tokens(claim))
    answer_big_os = {
        _normalize_complexity(match.group(1))
        for match in _BIG_O_PATTERN.finditer(claim)
        if _normalize_complexity(match.group(1))
    }
    answer_equations = set(extract_equations(claim))

    selected: list[dict[str, Any]] = []
    for entry in entries:
        page = entry["page"]
        if page in cited_pages:
            selected.append(entry)
            continue
        page_text = entry["text"]
        page_tokens = set(_content_tokens(page_text))
        if answer_tokens & page_tokens:
            selected.append(entry)
            continue
        if answer_big_os:
            page_big_os = {
                _normalize_complexity(match.group(1))
                for match in _BIG_O_PATTERN.finditer(page_text)
                if _normalize_complexity(match.group(1))
            }
            if answer_big_os & page_big_os:
                selected.append(entry)
                continue
        if answer_equations:
            page_equations = set(extract_equations(page_text))
            if answer_equations & page_equations:
                selected.append(entry)
                continue
    return selected


def validate_answer(
    answer: str,
    available_pages: Iterable[int],
    context: str,
    question: str = "",
) -> dict[str, Any]:
    """Run deterministic citation, expression, and enumeration checks."""
    page_set = {
        page
        for page in available_pages
        if isinstance(page, int) and not isinstance(page, bool) and page > 0
    }
    answer_text = answer if isinstance(answer, str) else ""
    context_text = context if isinstance(context, str) else ""
    question_text = question if isinstance(question, str) else ""

    cited_pages = extract_cited_pages(answer_text)
    invalid_citations = sorted(
        page for page in cited_pages if page not in page_set
    )
    insufficient = bool(_INSUFFICIENT_PATTERN.search(answer_text))
    missing_citations = not cited_pages and not insufficient
    unsupported_expressions = find_unsupported_expressions(
        answer_text, context_text
    )
    math_warnings = find_math_warnings(answer_text, context_text)
    citation_warnings = find_citation_support_warnings(
        answer_text, context_text, page_set
    )
    numeric_warnings = find_numeric_support_warnings(
        answer_text, context_text
    )
    uncited_claim_warnings = find_uncited_claim_warnings(
        answer_text, context_text
    )
    requested_item_count, answer_item_count, enumeration_warnings = (
        _enumeration_warnings(answer_text, context_text, question_text)
    )
    comparison_warnings, qualifier_warnings = (
        find_comparison_and_qualifier_warnings(answer_text, context_text)
    )
    attribution_warnings = find_attribution_warnings(
        answer_text, context_text, page_set
    )

    return {
        "cited_pages": cited_pages,
        "has_citations": bool(cited_pages),
        "invalid_citations": invalid_citations,
        "missing_citations": missing_citations,
        "all_citations_available": (
            bool(cited_pages) and not invalid_citations
        ),
        "is_insufficient_context": insufficient,
        "unsupported_expressions": unsupported_expressions,
        "math_warnings": math_warnings,
        "citation_warnings": citation_warnings,
        "numeric_warnings": numeric_warnings,
        "uncited_claim_warnings": uncited_claim_warnings,
        "enumeration_warnings": enumeration_warnings,
        "comparison_warnings": comparison_warnings,
        "qualifier_warnings": qualifier_warnings,
        "attribution_warnings": attribution_warnings,
        "requested_item_count": requested_item_count,
        "answer_item_count": answer_item_count,
        "deterministic_checks_performed": [
            "citation_page_availability",
            "big_o_expression_presence",
            "equation_symbol_and_script_consistency",
            "requested_item_count_and_source_enumeration_alignment",
            "lexical_citation_support",
            "numeric_literal_support",
            "uncited_factual_claim_detection",
            "comparison_direction_and_qualifier_presence",
            "attribution_and_invention_support",
        ],
        "semantic_validation_performed": False,
        "has_warnings": bool(
            invalid_citations
            or missing_citations
            or unsupported_expressions
            or math_warnings
            or citation_warnings
            or numeric_warnings
            or uncited_claim_warnings
            or enumeration_warnings
            or comparison_warnings
            or qualifier_warnings
            or attribution_warnings
        ),
    }




