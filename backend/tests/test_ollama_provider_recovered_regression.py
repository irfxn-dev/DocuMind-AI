"""New regression coverage authored after test_ollama_provider.py was damaged.

This is not a recovery of the original source. The original compiled artifact
was inspected for module/class/method names, but exact source reconstruction was
not possible without a compatible Python/decompiler runtime.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from services.ollama_service import (  # noqa: E402
    OllamaTimeoutError,
    OllamaUnavailableError,
)


ABSTENTION = "The provided context is insufficient to answer this."


class TestOllamaProviderRecoveredRegression(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_ask_maps_unavailable_timeout_and_generic_errors(self) -> None:
        # These mocks intentionally include the compatibility members required
        # by the current main.py import/use path.
        fake_retrieval = type(
            "FakeRetrieval",
            (),
            {
                "search_documents": staticmethod(
                    lambda **_: [{"page": 1, "text": "Evidence text."}]
                ),
                "has_sufficient_evidence": staticmethod(lambda *_: True),
                "document_exists": staticmethod(lambda document_id: True),
            },
        )
        fake_vector = type(
            "FakeVector",
            (),
            {"store_chunks": staticmethod(lambda *_, **__: {})},
        )

        for error, status_code, detail in (
            (
                OllamaUnavailableError("offline"),
                503,
                "Local Ollama server is unavailable",
            ),
            (
                OllamaTimeoutError("timed out"),
                504,
                "timed out while generating an answer",
            ),
            (
                RuntimeError("provider failure"),
                502,
                "provider could not generate an answer",
            ),
        ):
            with (
                patch.dict(
                    sys.modules,
                    {
                        "services.retrieval_service": fake_retrieval,
                        "services.vector_service": fake_vector,
                    },
                ),
                patch("main.search_documents", return_value=[{"page": 1, "text": "Evidence text."}]),
                patch("main.has_sufficient_evidence", return_value=True),
                patch("main.generate_answer", side_effect=error),
            ):
                response = self.client.get(
                    "/ask",
                    params={"question": "What does it say?", "document_id": "doc-1"},
                )

            self.assertEqual(response.status_code, status_code)
            self.assertIn(detail, response.json()["detail"])

    def test_existing_document_without_evidence_abstains(self) -> None:
        with (
            patch("main.search_documents", return_value=[]),
            patch("main.document_exists", return_value=True),
            patch("main.generate_answer") as mock_generate,
        ):
            response = self.client.get(
                "/ask",
                params={"question": "What does it say?", "document_id": "doc-1"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], ABSTENTION)
        self.assertTrue(response.json()["insufficient_evidence"])
        mock_generate.assert_not_called()

    def test_unknown_document_returns_404(self) -> None:
        with (
            patch("main.search_documents", return_value=[]),
            patch("main.document_exists", return_value=False),
            patch("main.generate_answer") as mock_generate,
        ):
            response = self.client.get(
                "/ask",
                params={"question": "What does it say?", "document_id": "missing-doc"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertIn("no indexed document", response.json()["detail"])
        mock_generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
