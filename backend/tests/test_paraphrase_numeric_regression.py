"""Regression tests for grounded numeric paraphrases and strict entity binding."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services import claim_verification as cv  # noqa: E402


PAGE_TEXT = (
    "Project Orion is scheduled to launch on 14 March 2025 from the North "
    "Site. The total approved budget is 4200 dollars. The project manager is "
    "Elena Torres."
)


def make_pages(text: str = PAGE_TEXT):
    return [{"page": 1, "text": text}]


class TestParaphraseNumericGrounding(unittest.TestCase):
    def test_lift_off_date_paraphrase_is_supported_locally(self) -> None:
        result = cv.verify_answer_claims(
            "Project Orion will lift off on 14 March 2025 (Page 1).",
            pages=make_pages(),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(result["all_claims_supported"], msg=result["claims"])
        self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)
        self.assertEqual(result["claims"][0]["method"], "local")

    def test_budget_paraphrase_binds_number_to_relevant_context(self) -> None:
        self.assertIsNone(
            cv._numbers_in_scope(
                "The budget for Project Orion is 4200 dollars",
                [1],
                make_pages(),
            )
        )

    def test_budget_paraphrase_passes_judge_with_complete_quote(self) -> None:
        answer = "The budget for Project Orion is 4200 dollars (Page 1)."

        def fake_judge(prompt, **kwargs):
            payload = json.loads(
                prompt.split("CLAIMS_AND_EVIDENCE:\n", 1)[1]
            )
            item = payload[0]
            quote = " ".join(
                evidence["text"] for evidence in item["evidence"]
            )
            return json.dumps({
                "results": [{
                    "id": item["id"],
                    "status": "SUPPORTED",
                    "evidence_page": 1,
                    "evidence_quote": quote,
                    "reason": "The page states the approved budget is 4200 dollars.",
                }]
            })

        with patch.object(
            cv, "generate_judge_response", side_effect=fake_judge
        ):
            result = cv.verify_answer_claims(
                answer=answer,
                pages=make_pages(),
                allow_llm=True,
                embed_fn=False,
            )

        self.assertTrue(result["all_claims_supported"], msg=result["claims"])
        self.assertEqual(result["claims"][0]["method"], "llm_judge")

    def test_swapped_entity_numbers_still_contradicted(self) -> None:
        pages = make_pages(
            "The red model has 8 layers. The blue model has 12 layers."
        )
        result = cv.verify_answer_claims(
            "The red model has 12 layers (Page 1).",
            pages=pages,
            allow_llm=False,
            embed_fn=False,
        )
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.CONTRADICTED)
        self.assertEqual(result["claims"][0]["method"], "deterministic")

    def test_wrong_lift_off_date_still_contradicted(self) -> None:
        result = cv.verify_answer_claims(
            "Project Orion will lift off on 15 March 2025 (Page 1).",
            pages=make_pages(),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(result["claims"][0]["status"], cv.CONTRADICTED)


if __name__ == "__main__":
    unittest.main()
