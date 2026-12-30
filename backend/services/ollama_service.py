import math
import os
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

from services.settings import SHARED_SYSTEM_INSTRUCTION


load_dotenv()

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:1.7b"
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5.0
# /api/generate is called with stream=False, so Ollama sends the response only
# after it has loaded the model, evaluated the prompt and generated every
# token. This read timeout therefore spans the whole CPU inference window.
# Keep it finite, but generous enough for slow CPU-only generation.
DEFAULT_READ_TIMEOUT_SECONDS = 600.0
DEFAULT_WRITE_TIMEOUT_SECONDS = 30.0
DEFAULT_POOL_TIMEOUT_SECONDS = 5.0
DEFAULT_NUM_CTX = 8192
DEFAULT_NUM_PREDICT = 600
ANSWER_TEMPERATURE = 0.0

SYSTEM_INSTRUCTION = SHARED_SYSTEM_INSTRUCTION
JUDGE_SYSTEM_INSTRUCTION = (
    "You are a strict evidence-grounded answer evaluator. "
    "Return only a valid JSON object."
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_client: httpx.Client | None = None


class OllamaServiceError(RuntimeError):
    """Base error for failures communicating with the local Ollama server."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OllamaUnavailableError(OllamaServiceError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaServiceError):
    """Raised when a request to the local Ollama server times out."""


def _read_positive_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive number") from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def _get_base_url() -> str:
    raw_url = (
        os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
    ).strip().rstrip("/")
    parsed = urlparse(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            "OLLAMA_BASE_URL must be a valid http or https URL"
        )
    return raw_url


def _get_model() -> str:
    model = (os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
    if not model:
        raise ValueError("OLLAMA_MODEL must not be empty")
    return model


def _read_positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _get_timeout() -> httpx.Timeout:
    connect_timeout = _read_positive_float(
        "OLLAMA_CONNECT_TIMEOUT",
        DEFAULT_CONNECT_TIMEOUT_SECONDS,
    )
    read_timeout = _read_positive_float(
        "OLLAMA_READ_TIMEOUT",
        DEFAULT_READ_TIMEOUT_SECONDS,
    )
    return httpx.Timeout(
        connect=connect_timeout,
        read=read_timeout,
        write=DEFAULT_WRITE_TIMEOUT_SECONDS,
        pool=DEFAULT_POOL_TIMEOUT_SECONDS,
    )


def _get_think_option() -> bool | None:
    raw_value = os.getenv("OLLAMA_THINK")
    if raw_value is None or not raw_value.strip():
        return False
    normalized = raw_value.strip().lower()
    if normalized in {"auto", "default", "omit"}:
        return None
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        "OLLAMA_THINK must be a boolean value or 'auto'"
    )


def get_ollama_client() -> httpx.Client:
    """Return a lazily initialized HTTP client configured for Ollama."""
    global _client

    if _client is None or _client.is_closed:
        _client = httpx.Client(timeout=_get_timeout())

    return _client


def _extract_response_text(payload: dict[str, Any]) -> str | None:
    raw_text = payload.get("response")
    if not isinstance(raw_text, str):
        return None
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    return cleaned if cleaned else None


def _response_diagnostics(
    payload: dict[str, Any],
    status_code: int,
    text: str | None,
) -> dict[str, Any]:
    done_reason = payload.get("done_reason")
    return {
        "candidate_count": 1 if text else 0,
        "finish_reason": (
            str(done_reason) if done_reason is not None else None
        ),
        "content_length": len(text) if text else 0,
        "content_source": "response" if text else None,
        "http_status": status_code,
    }


def _extract_http_error_detail(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, dict) and isinstance(body.get("error"), str):
        error_text = body["error"].strip()
        if error_text:
            return error_text[:200]
    return None


def _post_generate(
    payload: dict[str, Any],
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any], int]:
    base_url = _get_base_url()
    endpoint = f"{base_url}/api/generate"
    active_client = client if client is not None else get_ollama_client()
    timeout = _get_timeout()

    try:
        response = active_client.post(
            endpoint,
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
    except httpx.TimeoutException as error:
        raise OllamaTimeoutError(
            "Ollama request timed out while waiting for the model to "
            f"load, the prompt to be evaluated, or generation to finish "
            f"at {base_url} (read timeout: {timeout.read:g}s)"
        ) from error
    except httpx.ConnectError as error:
        raise OllamaUnavailableError(
            f"Ollama server is unavailable at {base_url}"
        ) from error
    except httpx.HTTPStatusError as error:
        status_code = error.response.status_code
        detail = _extract_http_error_detail(error.response)
        message = f"Ollama API returned HTTP {status_code}"
        if detail:
            message = f"{message}: {detail}"
        raise OllamaServiceError(message, status_code=status_code) from error
    except httpx.RequestError as error:
        raise OllamaServiceError(
            f"Ollama request failed: {type(error).__name__}"
        ) from error

    try:
        data = response.json()
    except ValueError as error:
        raise OllamaServiceError(
            "Ollama returned a non-JSON response"
        ) from error

    if not isinstance(data, dict):
        raise OllamaServiceError(
            "Ollama returned an unexpected response payload"
        )

    return data, response.status_code


def _build_payload(
    *,
    prompt: str,
    system_instruction: str,
    temperature: float,
    response_format: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": _get_model(),
        "prompt": prompt,
        "system": system_instruction,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": _read_positive_int("OLLAMA_NUM_CTX", DEFAULT_NUM_CTX),
            "num_predict": _read_positive_int(
                "OLLAMA_NUM_PREDICT",
                DEFAULT_NUM_PREDICT,
            ),
        },
    }
    think = _get_think_option()
    if think is not None:
        payload["think"] = think
    if response_format is not None:
        payload["format"] = response_format
    return payload


ANSWER_INSTRUCTIONS = (
    "Answer from the excerpts above using only facts explicitly stated there; "
    "never fill gaps with outside knowledge or guess who introduced, invented, "
    "proposed, or wrote something. "
    "Keep every formula and complexity expression exactly as printed, preserving "
    "the same symbols and terms. "
    "Cite each factual claim as (Page N). "
    "If the excerpts are insufficient, say so. "
    "If a specific number of items is requested, list exactly that many "
    "distinct items from the matching excerpt."
)


def build_answer_prompt(question: str, context: str) -> str:
    """Build the user prompt; shared rules live once in the system message."""
    return (
        "DOCUMENT EXCERPTS:\n"
        f"{context}\n\n"
        "USER QUESTION:\n"
        f"{question}\n\n"
        f"{ANSWER_INSTRUCTIONS}"
    )


def estimate_tokens(text: str) -> int:
    """Rough offline token estimate (about four characters per token)."""
    return (len(text) + 3) // 4


def profile_answer_prompt(question: str, context: str) -> dict[str, int]:
    """Return offline character/token sizes for the Ollama answer payload."""
    prompt = build_answer_prompt(question, context)
    system = SYSTEM_INSTRUCTION
    return {
        "context_chars": len(context),
        "question_chars": len(question),
        "system_chars": len(system),
        "prompt_chars": len(prompt),
        "total_prompt_chars": len(system) + len(prompt),
        "estimated_prompt_tokens": estimate_tokens(system + "\n" + prompt),
    }


def generate_answer(
    question: str,
    context: str,
    client: httpx.Client | None = None,
) -> str:
    prompt = build_answer_prompt(question, context)
    payload = _build_payload(
        prompt=prompt,
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=ANSWER_TEMPERATURE,
    )
    data, _ = _post_generate(payload, client=client)
    return _extract_response_text(data) or "No answer was generated."


def generate_judge_response(
    prompt: str,
    client: httpx.Client | None = None,
) -> tuple[str | None, dict[str, Any]]:
    payload = _build_payload(
        prompt=prompt,
        system_instruction=JUDGE_SYSTEM_INSTRUCTION,
        temperature=0.0,
        response_format="json",
    )
    data, status_code = _post_generate(payload, client=client)
    text = _extract_response_text(data)
    return text, _response_diagnostics(data, status_code, text)
