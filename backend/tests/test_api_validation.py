import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from services.settings import SHARED_SYSTEM_INSTRUCTION  # noqa: E402


class TestApiValidationAndSettings(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})

    def test_search_rejects_empty_question_or_document_id(self) -> None:
        resp_q = self.client.get("/search", params={"question": "   ", "document_id": "doc-1"})
        self.assertEqual(resp_q.status_code, 400)
        resp_d = self.client.get("/search", params={"question": "hello", "document_id": "  "})
        self.assertEqual(resp_d.status_code, 400)

    def test_ask_rejects_empty_question_or_document_id(self) -> None:
        resp_q = self.client.get("/ask", params={"question": "", "document_id": "doc-1"})
        self.assertEqual(resp_q.status_code, 400)
        resp_d = self.client.get("/ask", params={"question": "hello", "document_id": ""})
        self.assertEqual(resp_d.status_code, 400)

    def test_system_instruction_preserves_math_and_abstention(self) -> None:
        self.assertIn("verbatim", SHARED_SYSTEM_INSTRUCTION)
        self.assertIn("insufficient", SHARED_SYSTEM_INSTRUCTION)


if __name__ == "__main__":
    unittest.main()
