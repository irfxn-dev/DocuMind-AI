
import re


def normalize_text(text: str) -> str:
    """Normalize text for basic comparison."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def evaluate_correctness(
    generated_answer: str,
    expected_answer: str
):
    generated = normalize_text(generated_answer)
    expected = normalize_text(expected_answer)

    if not generated or not expected:
        return 0.0

    expected_terms = set(expected.split())
    generated_terms = set(generated.split())

    matched_terms = expected_terms.intersection(generated_terms)

    return round(
        len(matched_terms) / len(expected_terms),
        3
    )


def evaluate_relevance(
    question: str,
    generated_answer: str
):
    question_terms = set(normalize_text(question).split())
    answer_terms = set(normalize_text(generated_answer).split())

    if not question_terms or not answer_terms:
        return 0.0

    matched_terms = question_terms.intersection(answer_terms)

    return round(
        len(matched_terms) / len(question_terms),
        3
    )


def evaluate_faithfulness(
    generated_answer: str,
    context: str
):
    answer_terms = set(normalize_text(generated_answer).split())
    context_terms = set(normalize_text(context).split())

    if not answer_terms:
        return 0.0

    matched_terms = answer_terms.intersection(context_terms)

    return round(
        len(matched_terms) / len(answer_terms),
        3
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
        return 0.0

    correct_pages = cited_pages.intersection(expected_pages)

    return round(
        len(correct_pages) / len(expected_pages),
        3
    )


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
