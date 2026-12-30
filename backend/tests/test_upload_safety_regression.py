"""Regression tests for upload bounds and local development CORS defaults."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from services.settings import Settings  # noqa: E402


class TestUploadSafetyRegression(unittest.TestCase):
    def test_oversized_pdf_is_rejected_before_processing(self) -> None:
        client = TestClient(main.app)
        limited_settings = Settings(max_upload_bytes=32)

        with (
            patch.object(main, "settings", limited_settings),
            patch.object(
                main,
                "extract_text_from_pdf",
                side_effect=AssertionError("extraction must not run"),
            ) as extract,
        ):
            response = client.post(
                "/upload-pdf",
                files={
                    "file": (
                        "large.pdf",
                        b"%PDF-1.4 " + b"x" * 64,
                        "application/pdf",
                    )
                },
            )

        self.assertEqual(response.status_code, 413)
        self.assertIn("maximum upload size", response.json()["detail"])
        extract.assert_not_called()

    def test_localhost_ipv4_origin_is_allowed_by_default(self) -> None:
        client = TestClient(main.app)
        response = client.options(
            "/health",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers.get("access-control-allow-origin"),
            "http://127.0.0.1:5173",
        )

    def test_invalid_upload_size_setting_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Settings(max_upload_bytes=0)


if __name__ == "__main__":
    unittest.main()
