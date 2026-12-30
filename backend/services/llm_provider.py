import os
import re
from typing import Any
from urllib.parse import unquote

from google.genai.errors import APIError

from services import gemini_service, ollama_service


SUPPORTED_PROVIDERS = {"gemini", "ollama"}
MAX_DIAGNOSTIC_MESSAGE_LENGTH = 500

_CREDENTIAL_KEY_PATTERN = (
    r"(?:[a-z0-9]+[_-])*"
    r"(?:authorization|auth(?:entication)?|api[_ -]?key|"
    r"client[_ -]?secret|password|passwd|"
    r"(?:access|refresh|auth|session)[_ -]?token|"
    r"token|credential|secret)"
)
_CREDENTIAL_LIKE_TERMS = (
    "authorization",
    "authentication",
    "auth",
    "api",
    "key",
    "secret",
    "credential",
    "password",
    "passwd",
    "token",
    "signature",
    "session",
)
_QUOTED_CREDENTIAL_PATTERN = re.compile(
    rf"""(?ix)
    (?P<key>
        ["'](?:{_CREDENTIAL_KEY_PATTERN})["']
        |
        \b(?:{_CREDENTIAL_KEY_PATTERN})\b
    )
    \s*[:=]\s*
    (?P<value>
        "(?:\\.|[^"\\])*"
        |
        '(?:\\.|[^'\\])*'
    )
    """
)
_CREDENTIAL_ASSIGNMENT_PATTERN = re.compile(
    rf"""(?ix)
    \b(?:{_CREDENTIAL_KEY_PATTERN})\b
    \s*[:=]\s*
    (?:
        "(?:\\.|[^"\\])*"
        |
        '(?:\\.|[^'\\])*'
        |
        [^\s,'";]+
    )
    """
)
_UNSAFE_CREDENTIAL_PATTERN = re.compile(
    rf"(?i)\b(?:{_CREDENTIAL_KEY_PATTERN})\b\s*[:=]"
)
_CREDENTIAL_ASSIGNMENT_CANDIDATE_PATTERN = re.compile(
    r"""(?ix)
    (?P<label>["']?[a-z0-9_-]+["']?)
    \s*[:=]\s*
    (?P<value>
        "(?:\\.|[^"\\])*"
        |
        '(?:\\.|[^'\\])*'
        |
        [^\s,'";]+
    )
    """
)
_MALFORMED_AUTHORIZATION_PATTERN = re.compile(
    r"(?i)\bauthorization\b\s+(?!(?:failed|denied|error|required|missing)\b)"
    r"[^\s,'\"]+"
)
_BEARER_TOKEN_PATTERN = re.compile(
    r"(?i)\bbearer\s+[^\s,'\"]+"
)
_API_KEY_PREFIX_PATTERN = re.compile(
    r"(?i)\b(?:AIza|AQ\.)[A-Za-z0-9_-]+"
)
_QUERY_CREDENTIAL_PATTERN = re.compile(
    r"(?i)([?&](?:key|token|api_key|access_token|refresh_token)=)"
    r"[^&#\s]+"
)


def get_provider_name(provider: str | None = None) -> str:
    selected = (
        provider or os.getenv("LLM_PROVIDER") or "gemini"
    ).strip().lower()
    if selected not in SUPPORTED_PROVIDERS:
        raise ValueError(
            "LLM_PROVIDER must be one of: "
            + ", ".join(sorted(SUPPORTED_PROVIDERS))
        )
    return selected


def required_api_key_env(provider: str | None = None) -> str | None:
    selected = get_provider_name(provider)
    if selected == "ollama":
        return None
    return "GEMINI_API_KEY"


def get_client(provider: str | None = None, client: Any = None) -> Any:
    if client is not None:
        return client
    selected = get_provider_name(provider)
    if selected == "ollama":
        return ollama_service.get_ollama_client()
    return gemini_service.get_gemini_client()


def generate_answer(
    question: str,
    context: str,
    provider: str | None = None,
) -> str:
    selected = get_provider_name(provider)
    if selected == "ollama":
        return ollama_service.generate_answer(question, context)
    return gemini_service.generate_answer(question, context)


def generate_judge_response(
    prompt: str,
    *,
    provider: str | None = None,
    client: Any = None,
) -> tuple[str | None, dict[str, Any]]:
    selected = get_provider_name(provider)
    active_client = get_client(selected, client)
    if selected == "ollama":
        return ollama_service.generate_judge_response(prompt, active_client)
    return gemini_service.generate_judge_response(prompt, active_client)


def _error_status(error: Exception) -> int | None:
    code = getattr(error, "code", None)
    if _is_plausible_http_status(code):
        return code

    status_code = getattr(error, "status_code", None)
    if _is_plausible_http_status(status_code):
        return status_code

    response = getattr(error, "response", None)
    response_status = getattr(response, "status_code", None)
    return (
        response_status
        if _is_plausible_http_status(response_status)
        else None
    )


def _is_plausible_http_status(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 100 <= value <= 599
    )


def is_rate_limit_error(error: Exception) -> bool:
    if _error_status(error) == 429:
        return True
    return error.__class__.__name__.lower() in {
        "resourceexhausted",
        "rate_limit_error",
    }


def get_retry_after_seconds(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        headers = getattr(error, "headers", None)
    if headers is None:
        return None

    retry_after_ms = _header_value(headers, "retry-after-ms")
    if retry_after_ms is not None:
        try:
            return max(0.0, float(retry_after_ms) / 1000)
        except (TypeError, ValueError):
            pass

    retry_after = _header_value(headers, "retry-after")
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            return None
    return None


def _header_value(headers: Any, name: str) -> Any:
    try:
        value = headers.get(name)
    except (AttributeError, TypeError, ValueError):
        value = None
    if value is not None:
        return value

    try:
        items = headers.items()
    except (AttributeError, TypeError, ValueError):
        return None
    try:
        for key, value in items:
            if isinstance(key, str) and key.casefold() == name:
                return value
    except (TypeError, ValueError):
        return None
    return None


def _sanitize_error_message(message: Any) -> str | None:
    if not isinstance(message, str) or not message.strip():
        return None

    sanitized = message
    configured_key = os.getenv("GEMINI_API_KEY")
    if configured_key:
        sanitized = sanitized.replace(configured_key, "[REDACTED]")
    sanitized = _QUOTED_CREDENTIAL_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _BEARER_TOKEN_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _CREDENTIAL_ASSIGNMENT_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _API_KEY_PREFIX_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _QUERY_CREDENTIAL_PATTERN.sub(r"\1[REDACTED]", sanitized)

    decoded = unquote(sanitized)
    for _ in range(2):
        if decoded == unquote(decoded):
            break
        decoded = unquote(decoded)
    if _has_suspicious_credential_assignment(decoded):
        return None
    if _UNSAFE_CREDENTIAL_PATTERN.search(sanitized):
        return None
    if _MALFORMED_AUTHORIZATION_PATTERN.search(sanitized):
        return None
    return sanitized.strip()[:MAX_DIAGNOSTIC_MESSAGE_LENGTH]


def _has_suspicious_credential_assignment(message: str) -> bool:
    return any(
        match.group("value") != "[REDACTED]"
        and _is_credential_like_label(match.group("label").strip("'\""))
        for match in _CREDENTIAL_ASSIGNMENT_CANDIDATE_PATTERN.finditer(message)
    )


def _is_credential_like_label(label: str) -> bool:
    compact_label = re.sub(r"[^a-z0-9]", "", label.casefold())
    return any(term in compact_label for term in _CREDENTIAL_LIKE_TERMS)


def extract_api_error_diagnostics(error: Exception) -> dict[str, Any]:
    """Return safe, persisted diagnostics for a Gemini API exception."""
    status_code = _error_status(error)

    status_name = getattr(error, "status", None)
    if not isinstance(status_name, str) or not status_name.strip():
        status_name = None

    retry_after = get_retry_after_seconds(error)
    return {
        "exception_type": type(error).__name__,
        "http_status": status_code,
        "status": status_name,
        "message": _sanitize_error_message(getattr(error, "message", None)),
        "retry_after_seconds": retry_after,
        "retry_policy": (
            "terminal_no_retry" if status_code == 429 else "none"
        ),
    }
