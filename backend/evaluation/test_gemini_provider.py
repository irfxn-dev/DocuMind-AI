import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


BASE_DIR = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(BASE_DIR))

from evaluation.llm_judge import evaluate_answer  # noqa: E402
from services import gemini_service, llm_provider  # noqa: E402
from google.genai import errors  # noqa: E402


VALID_RESPONSE = """{
  "scores": {
    "correctness": 5,
    "relevance": 5,
    "faithfulness": 5,
    "citation_accuracy": 5,
    "completeness": 5,
    "evidence_handling": 5
  },
  "explanations": {
    "correctness": "Supported.",
    "relevance": "Direct.",
    "faithfulness": "Grounded.",
    "citation_accuracy": "Correct.",
    "completeness": "Complete.",
    "evidence_handling": "Appropriate."
  },
  "supporting_evidence": ["Page 1: Evidence."],
  "overall_assessment": "Strong.",
  "unsupported_claims": []
}"""


class MockAuthenticationError(Exception):
    code = 401


class MockRateLimitError(Exception):
    code = 429

    def __init__(self):
        super().__init__("Quota exhausted")
        self.response = SimpleNamespace(
            status_code=429,
            headers={"retry-after": "6"},
        )


def gemini_response(text):
    return SimpleNamespace(
        text=text,
        candidates=[
            SimpleNamespace(
                finish_reason="STOP",
                content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
            )
        ],
        sdk_http_response=SimpleNamespace(status_code=200),
    )


def mock_gemini_client(responses=None, error=None):
    calls = []
    response_items = list(responses or [])

    def generate_content(**kwargs):
        calls.append(kwargs)
        if error is not None:
            raise error
        response = response_items.pop(0)
        if isinstance(response, Exception):
            raise response
        return gemini_response(response)

    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )
    client.calls = calls
    return client


class TestGeminiProvider(unittest.TestCase):
    def test_api_error_diagnostics_for_client_statuses(self):
        cases = (
            (400, "INVALID_ARGUMENT"),
            (401, "UNAUTHENTICATED"),
            (403, "PERMISSION_DENIED"),
            (404, "NOT_FOUND"),
        )
        for status_code, status_name in cases:
            with self.subTest(status_code=status_code):
                error = errors.ClientError(
                    status_code,
                    {
                        "error": {
                            "status": status_name,
                            "message": "Request rejected.",
                        }
                    },
                    SimpleNamespace(
                        status_code=status_code,
                        headers={},
                    ),
                )
                diagnostics = (
                    llm_provider.extract_api_error_diagnostics(error)
                )

                self.assertEqual(diagnostics["exception_type"], "ClientError")
                self.assertEqual(diagnostics["http_status"], status_code)
                self.assertEqual(diagnostics["status"], status_name)
                self.assertEqual(diagnostics["message"], "Request rejected.")
                self.assertIsNone(diagnostics["retry_after_seconds"])
                self.assertEqual(diagnostics["retry_policy"], "none")

    def test_api_error_diagnostics_fall_back_to_response_status(self):
        error = errors.APIError(
            0,
            {
                "error": {
                    "status": "UNAUTHENTICATED",
                    "message": "Authentication failed.",
                }
            },
            SimpleNamespace(
                status_code=401,
                headers={},
            ),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertEqual(diagnostics["http_status"], 401)
        self.assertEqual(diagnostics["status"], "UNAUTHENTICATED")

    def test_api_error_diagnostics_extract_retry_after_safely(self):
        error = errors.ClientError(
            429,
            {
                "error": {
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Quota exhausted.",
                }
            },
            SimpleNamespace(
                status_code=429,
                headers={"retry-after": "6"},
            ),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertEqual(diagnostics["http_status"], 429)
        self.assertEqual(diagnostics["retry_after_seconds"], 6.0)
        self.assertEqual(
            diagnostics["retry_policy"],
            "terminal_no_retry",
        )

    def test_malformed_retry_after_is_ignored(self):
        error = errors.ClientError(
            429,
            {
                "error": {
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Quota exhausted.",
                }
            },
            SimpleNamespace(
                status_code=429,
                headers={"retry-after": "not-a-number"},
            ),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertIsNone(diagnostics["retry_after_seconds"])
        self.assertEqual(
            diagnostics["retry_policy"],
            "terminal_no_retry",
        )

    def test_api_error_diagnostics_redact_secrets(self):
        error = errors.ClientError(
            401,
            {
                "error": {
                    "status": "UNAUTHENTICATED",
                    "message": (
                        "api_key=AIzaSecret123 Authorization: Bearer "
                        "secret-token"
                    ),
                }
            },
            SimpleNamespace(
                status_code=401,
                headers={"authorization": "Bearer secret-token"},
            ),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)
        serialized = repr(diagnostics)

        self.assertNotIn("AIzaSecret123", serialized)
        self.assertNotIn("secret-token", serialized)
        self.assertIn("[REDACTED]", diagnostics["message"])
        self.assertNotIn("details", diagnostics)

    def test_api_error_diagnostics_redact_configured_key(self):
        configured_key = "test-only-configured-key"
        error = errors.ClientError(
            401,
            {
                "error": {
                    "status": "UNAUTHENTICATED",
                    "message": f"Rejected key: {configured_key}",
                }
            },
            SimpleNamespace(status_code=401, headers={}),
        )

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": configured_key},
        ):
            diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertNotIn(configured_key, repr(diagnostics))
        self.assertIn("[REDACTED]", diagnostics["message"])

    def test_api_error_diagnostics_redact_quoted_json_credentials(self):
        error = errors.ClientError(
            401,
            {
                "error": {
                    "status": "UNAUTHENTICATED",
                    "message": (
                        '{"authorization":"Bearer json-secret",'
                        '"api_key":"json-api-key"}'
                    ),
                }
            },
            SimpleNamespace(status_code=401, headers={}),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertNotIn("json-secret", repr(diagnostics))
        self.assertNotIn("json-api-key", repr(diagnostics))
        self.assertEqual(diagnostics["message"].count("[REDACTED]"), 2)

    def test_api_error_diagnostics_redact_multiline_quoted_json_credentials(self):
        error = SimpleNamespace(
            code=401,
            status="UNAUTHENTICATED",
            message=(
                '{\n'
                '  "authorization": "Bearer multiline-secret",\n'
                '  "refresh_token": "multiline-refresh-secret"\n'
                '}'
            ),
            response=SimpleNamespace(status_code=401, headers={}),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertNotIn("multiline-secret", repr(diagnostics))
        self.assertNotIn("multiline-refresh-secret", repr(diagnostics))
        self.assertEqual(diagnostics["message"].count("[REDACTED]"), 2)

    def test_api_error_diagnostics_redact_common_secret_assignments(self):
        message = (
            "client_secret=client-secret password='password-secret' "
            "access_token=access-secret refresh_token=refresh-secret "
            "x-goog-api-key=vendor-secret"
        )
        error = SimpleNamespace(
            code=401,
            status="UNAUTHENTICATED",
            message=message,
            response=SimpleNamespace(status_code=401, headers={}),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        for secret in (
            "client-secret",
            "password-secret",
            "access-secret",
            "refresh-secret",
            "vendor-secret",
        ):
            self.assertNotIn(secret, repr(diagnostics))
        self.assertEqual(diagnostics["message"].count("[REDACTED]"), 5)

    def test_api_error_diagnostics_redact_query_credentials(self):
        error = SimpleNamespace(
            code=400,
            status="INVALID_ARGUMENT",
            message=(
                "Request failed: "
                "?key=query-key&token=query-token&api_key=query-api-key"
                "&access_token=query-access"
            ),
            response=SimpleNamespace(status_code=400, headers={}),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        for secret in (
            "query-key",
            "query-token",
            "query-api-key",
            "query-access",
        ):
            self.assertNotIn(secret, repr(diagnostics))
        self.assertIn("?key=[REDACTED]", diagnostics["message"])

    def test_api_error_diagnostics_fail_closed_for_unknown_credentials(self):
        messages = (
            "private_key=unknown-private-secret",
            "secret_key=unknown-secret-key",
            "credential_blob=unknown-credential",
            '{"private_key": "unknown-json-private-secret"}',
            "privateKey=unknown-camel-case-secret",
        )

        for message in messages:
            with self.subTest(message=message):
                error = SimpleNamespace(
                    code=401,
                    status="UNAUTHENTICATED",
                    message=message,
                    response=SimpleNamespace(status_code=401, headers={}),
                )

                diagnostics = llm_provider.extract_api_error_diagnostics(error)

                self.assertIsNone(diagnostics["message"])

    def test_api_error_diagnostics_fail_closed_for_encoded_credentials(self):
        messages = (
            "?api%5Fkey%3Dencoded-api-secret",
            "Authorization%3ABearer%20encoded-bearer-secret",
            "private_key%3Dencoded-private-secret",
        )

        for message in messages:
            with self.subTest(message=message):
                error = SimpleNamespace(
                    code=401,
                    status="UNAUTHENTICATED",
                    message=message,
                    response=SimpleNamespace(status_code=401, headers={}),
                )

                diagnostics = llm_provider.extract_api_error_diagnostics(error)

                self.assertIsNone(diagnostics["message"])

    def test_api_error_diagnostics_limit_message_length_after_sanitization(self):
        error = SimpleNamespace(
            code=400,
            status="INVALID_ARGUMENT",
            message="x" * 600,
            response=SimpleNamespace(status_code=400, headers={}),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertEqual(
            len(diagnostics["message"]),
            llm_provider.MAX_DIAGNOSTIC_MESSAGE_LENGTH,
        )

    def test_api_error_diagnostics_omit_unsafe_unrecognized_credentials(self):
        error = SimpleNamespace(
            code=401,
            status="UNAUTHENTICATED",
            message='x-api-key: "unterminated',
            response=SimpleNamespace(status_code=401, headers={}),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertIsNone(diagnostics["message"])

    def test_api_error_diagnostics_omit_malformed_authorization(self):
        error = SimpleNamespace(
            code=401,
            status="UNAUTHENTICATED",
            message="Authorization malformed-bearer-secret",
            response=SimpleNamespace(status_code=401, headers={}),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertIsNone(diagnostics["message"])

    def test_api_error_diagnostics_fall_back_to_error_status_code(self):
        error = SimpleNamespace(
            code=None,
            status_code=403,
            status="PERMISSION_DENIED",
            message="Denied.",
            response=SimpleNamespace(status_code=401, headers={}),
        )

        diagnostics = llm_provider.extract_api_error_diagnostics(error)

        self.assertEqual(diagnostics["http_status"], 403)

    def test_api_error_diagnostics_reject_invalid_http_statuses(self):
        for invalid_status in (True, 99, 600, "401", 401.0):
            with self.subTest(invalid_status=invalid_status):
                error = SimpleNamespace(
                    code=invalid_status,
                    status_code=invalid_status,
                    status="INVALID",
                    message="Invalid status.",
                    response=SimpleNamespace(
                        status_code=invalid_status,
                        headers={},
                    ),
                )

                diagnostics = llm_provider.extract_api_error_diagnostics(error)

                self.assertIsNone(diagnostics["http_status"])

    def test_api_error_diagnostics_handle_missing_or_malformed_headers(self):
        cases = (
            SimpleNamespace(code=500, message="Failure."),
            SimpleNamespace(
                code=500,
                message="Failure.",
                response=SimpleNamespace(status_code=500, headers=[]),
            ),
            SimpleNamespace(
                code=500,
                message="Failure.",
                response=SimpleNamespace(status_code=500, headers=object()),
            ),
        )

        for error in cases:
            with self.subTest(error=error):
                diagnostics = llm_provider.extract_api_error_diagnostics(error)
                self.assertIsNone(diagnostics["retry_after_seconds"])

    def test_api_error_diagnostics_persist_only_allowlisted_fields(self):
        nested = RuntimeError("nested-secret")
        error = RuntimeError("raw-argument-secret")
        error.message = "Safe message."
        error.code = 401
        error.status = "UNAUTHENTICATED"
        error.response = SimpleNamespace(
            status_code=401,
            headers={"authorization": "Bearer header-secret"},
            body={"api_key": "body-secret"},
        )
        error.__cause__ = nested

        diagnostics = llm_provider.extract_api_error_diagnostics(error)
        serialized = repr(diagnostics)

        self.assertEqual(
            set(diagnostics),
            {
                "exception_type",
                "http_status",
                "status",
                "message",
                "retry_after_seconds",
                "retry_policy",
            },
        )
        for secret in (
            "raw-argument-secret",
            "nested-secret",
            "header-secret",
            "body-secret",
        ):
            self.assertNotIn(secret, serialized)

    def test_successful_answer_generation(self):
        client = mock_gemini_client(["Grounded answer (Page 1)."])
        with patch.object(
            gemini_service,
            "get_gemini_client",
            return_value=client,
        ):
            answer = gemini_service.generate_answer("Question?", "Page 1: Evidence.")

        self.assertEqual(answer, "Grounded answer (Page 1).")
        self.assertEqual(client.calls[0]["model"], gemini_service.GEMINI_MODEL)
        self.assertEqual(
            client.calls[0]["config"].temperature,
            0.2,
        )

    def test_successful_judge_json_response(self):
        client = mock_gemini_client([VALID_RESPONSE])
        result = evaluate_answer(
            "Question?",
            "Answer (Page 1).",
            "Page 1: Evidence.",
            gemini_client=client,
        )

        self.assertIsNone(result["evaluation_error"])
        self.assertEqual(result["scores"]["correctness"], 5)
        self.assertEqual(result["response_diagnostics"]["api_attempt_count"], 1)
        self.assertEqual(
            client.calls[0]["config"].response_mime_type,
            "application/json",
        )

    def test_invalid_json_retries_once_then_fails(self):
        client = mock_gemini_client(["{bad", "{still-bad"])
        result = evaluate_answer(
            "Question?",
            "Answer.",
            "Page 1: Evidence.",
            gemini_client=client,
        )

        self.assertIn("malformed JSON", result["evaluation_error"])
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(result["scores"], {})

    def test_empty_response_retries_once_then_fails(self):
        client = mock_gemini_client(["", ""])
        result = evaluate_answer(
            "Question?",
            "Answer.",
            "Page 1: Evidence.",
            gemini_client=client,
        )

        self.assertEqual(result["evaluation_error"], "Judge response was empty.")
        self.assertEqual(len(client.calls), 2)

    def test_missing_evaluation_fields_retry_once_then_fail(self):
        client = mock_gemini_client([
            '{"scores": {"correctness": 5}}',
            '{"scores": {"correctness": 5}}',
        ])
        result = evaluate_answer(
            "Question?",
            "Answer.",
            "Page 1: Evidence.",
            gemini_client=client,
        )

        self.assertIn("incomplete", result["evaluation_error"])
        self.assertEqual(len(client.calls), 2)

    def test_invalid_score_type_is_rejected(self):
        invalid = VALID_RESPONSE.replace('"correctness": 5', '"correctness": true')
        client = mock_gemini_client([invalid, invalid])
        result = evaluate_answer(
            "Question?",
            "Answer.",
            "Page 1: Evidence.",
            gemini_client=client,
        )

        self.assertIn("scores.correctness", result["evaluation_error"])
        self.assertEqual(result["scores"], {})
        self.assertEqual(len(client.calls), 2)

    def test_authentication_failure_does_not_expose_key(self):
        client = mock_gemini_client(error=MockAuthenticationError("Denied"))
        result = evaluate_answer(
            "Question?",
            "Answer.",
            "Page 1: Evidence.",
            gemini_client=client,
        )

        self.assertIn("GEMINI judge API failure", result["evaluation_error"])
        self.assertNotIn("api_key", result["evaluation_error"].lower())
        self.assertEqual(len(client.calls), 1)

    def test_rate_limit_is_terminal_without_retry(self):
        client = mock_gemini_client(error=MockRateLimitError())
        result = evaluate_answer(
            "Question?",
            "Answer.",
            "Page 1: Evidence.",
            gemini_client=client,
        )

        self.assertIn("HTTP 429", result["evaluation_error"])
        self.assertEqual(result["response_diagnostics"]["http_status"], 429)
        self.assertEqual(
            result["response_diagnostics"]["retry_after_seconds"],
            6.0,
        )
        self.assertEqual(
            result["response_diagnostics"]["retry_policy"],
            "terminal_no_retry",
        )
        self.assertEqual(len(client.calls), 1)

    def test_provider_selection(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}):
            self.assertEqual(llm_provider.get_provider_name(), "gemini")
        with patch.dict(os.environ, {"LLM_PROVIDER": "unsupported"}):
            with self.assertRaisesRegex(ValueError, "LLM_PROVIDER"):
                llm_provider.get_provider_name()
        with patch.dict(os.environ, {"LLM_PROVIDER": "unsupported"}):
            with self.assertRaisesRegex(ValueError, "LLM_PROVIDER"):
                llm_provider.get_provider_name()

    def test_missing_api_key_is_explicit_without_secret_value(self):
        original_client = gemini_service._client
        original_key = os.environ.pop("GEMINI_API_KEY", None)
        gemini_service._client = None
        try:
            with self.assertRaisesRegex(
                ValueError,
                "GEMINI_API_KEY is missing",
            ):
                gemini_service.get_gemini_client()
        finally:
            gemini_service._client = original_client
            if original_key is not None:
                os.environ["GEMINI_API_KEY"] = original_key

    def test_gemini_sdk_retries_are_disabled(self):
        captured = {}

        def fake_client(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace()

        original_client = gemini_service._client
        original_constructor = gemini_service.genai.Client
        original_key = os.environ.get("GEMINI_API_KEY")
        gemini_service._client = None
        gemini_service.genai.Client = fake_client
        os.environ["GEMINI_API_KEY"] = "test-only-not-a-secret"
        try:
            gemini_service.get_gemini_client()
        finally:
            gemini_service._client = original_client
            gemini_service.genai.Client = original_constructor
            if original_key is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = original_key

        retry_options = captured["http_options"].retry_options
        self.assertEqual(retry_options.attempts, 1)


if __name__ == "__main__":
    unittest.main()
