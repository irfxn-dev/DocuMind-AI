import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from services.settings import SHARED_SYSTEM_INSTRUCTION


load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
_client: Any = None


def get_gemini_client() -> Any:
    """Return a lazily initialized Gemini client."""
    global _client

    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing from .env")
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=60_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    return _client


def _response_text(response: Any) -> str | None:
    try:
        text = response.text
    except (AttributeError, ValueError):
        text = None
    if isinstance(text, str) and text.strip():
        return text

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    text_parts = [
        part.text
        for part in parts
        if isinstance(getattr(part, "text", None), str)
        and getattr(part, "text").strip()
    ]
    return "".join(text_parts) if text_parts else None


def _response_diagnostics(response: Any) -> dict[str, Any]:
    candidates = getattr(response, "candidates", None) or []
    finish_reason = (
        getattr(candidates[0], "finish_reason", None)
        if candidates
        else None
    )
    sdk_response = getattr(response, "sdk_http_response", None)
    status_code = getattr(sdk_response, "status_code", None)
    text = _response_text(response)
    diagnostics: dict[str, Any] = {
        "candidate_count": len(candidates),
        "finish_reason": (
            str(finish_reason) if finish_reason is not None else None
        ),
        "content_length": len(text) if text else 0,
        "content_source": "response.text" if text else None,
    }
    if isinstance(status_code, int):
        diagnostics["http_status"] = status_code
    return diagnostics


def generate_answer(question: str, context: str) -> str:
    client = get_gemini_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=(
            "DOCUMENT EXCERPTS:\n"
            f"{context}\n\n"
            "USER QUESTION:\n"
            f"{question}\n\n"
            "Answer the question using the document excerpts."
        ),
        config=types.GenerateContentConfig(
            system_instruction=SHARED_SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )
    return _response_text(response) or "No answer was generated."


def generate_judge_response(
    prompt: str,
    client: Any = None,
) -> tuple[str | None, dict[str, Any]]:
    active_client = client or get_gemini_client()
    response = active_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a strict evidence-grounded answer evaluator. "
                "Return only a valid JSON object."
            ),
            temperature=0.0,
            max_output_tokens=1600,
            response_mime_type="application/json",
        ),
    )
    return _response_text(response), _response_diagnostics(response)
