"""Regression tests for issues found during live Ollama E2E testing.

Each case reproduces a real answer produced by the configured local model
(qwen3:1.7b) and the cleaned page text stored for the two test PDFs. The
tests are deterministic: no live model or embedding calls are made.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services import answer_validation as av  # noqa: E402
from services import claim_verification as cv  # noqa: E402


ORION_PAGE_1 = (
    "Project Orion - Mission Readiness Review Document ID: ORN-2025-01 "
    "Revision: 3.0\n"
    "1. Mission Overview Project Orion is a compact Earth-observation "
    "satellite developed by the Northbridge Space Laboratory. The mission "
    "objective is to monitor coastal erosion and measure sea-surface "
    "temperature.\n"
    "Project Orion is scheduled to launch on 14 March 2025 from the Kourou "
    "launch site in French Guiana. The approved budget for Project Orion is "
    "4200 dollars. The project is funded through the 2025 fiscal year.\n"
    "The Orion payload carries three instruments: a thermal imager, a "
    "magnetometer, and a spectrometer. The thermal imager has an aperture "
    "of 85 millimetres.\n"
)

ORION_PAGE_2 = (
    "Project Orion - Technical Specifications Document ID: ORN-2025-01 "
    "Revision: 3.0\n"
    "2. Spacecraft Specifications The dry mass of Orion is 185 kg. The solar "
    "array output is 420 W at beginning of life. The data downlink rate is "
    "24 Mbps. The primary orbit is a 520 km circular orbit with an "
    "inclination of 97.4 degrees.\n"
    "Table 1: Orion performance metrics Metric | Value Dry mass | 185 kg "
    "Solar array output | 420 W Data downlink rate | 24 Mbps Primary orbit "
    "| 520 km circular Payload power | 310 W\n"
    "3. Communications Link The signal-to-noise ratio of the downlink is "
    "written as: SNR = P_rx / (k_B T B) where P_rx is received power, k_B "
    "is Boltzmann's constant, T is system noise temperature, and B is "
    "bandwidth.\n"
)

ORION_PAGE_3 = (
    "Project Orion - Verification and Schedule Document ID: ORN-2025-01 "
    "Revision: 3.0\n"
    "4. Testing and Schedule The thermal vacuum test was completed on "
    "9 February 2025. The vibration test was completed on 21 February 2025. "
    "Flight software version 4.2 passed the software acceptance review on "
    "28 February 2025.\n"
    "The critical design review was held on 12 September 2024. The flight "
    "readiness review is scheduled for 5 March 2025.\n"
    "5. Risks The main schedule risk is the availability of the ground "
    "station antenna in Toulouse. A secondary risk is the delivery time for "
    "the star tracker unit.\n"
)

HELIOS_PAGE_1 = (
    "Project Helios - Mission Readiness Review Document ID: HEL-2026-02 "
    "Revision: 1.0\n"
    "1. Mission Overview Project Helios is a solar observatory developed by "
    "the Solis Research Center. The mission objective is to study coronal "
    "mass ejections and solar wind.\n"
    "Project Helios is scheduled to launch on 22 August 2026 from the "
    "Kourou launch site in French Guiana. The approved budget for Project "
    "Helios is 9100 dollars.\n"
    "The Helios payload carries three instruments: an ultraviolet "
    "spectrograph, a coronagraph, and a particle detector.\n"
)

HELIOS_PAGE_2 = (
    "Project Helios - Technical Specifications Document ID: HEL-2026-02 "
    "Revision: 1.0\n"
    "2. Spacecraft Specifications The dry mass of Helios is 640 kg. The "
    "solar array output is 1500 W. The data downlink rate is 18 Mbps. The "
    "primary orbit is a 700 km circular orbit.\n"
    "Table 1: Helios performance metrics Metric | Value Dry mass | 640 kg "
    "Solar array output | 1500 W Data downlink rate | 18 Mbps Primary orbit "
    "| 700 km circular\n"
)


def pages(*entries):
    return [{"page": page, "text": text} for page, text in entries]


class TestLiveAnswerRegressions(unittest.TestCase):
    def test_o2_discourse_meta_sentence_skipped_and_answer_supported(self) -> None:
        answer = (
            "The document explicitly states that Project Orion is scheduled "
            "to launch on 14 March 2025 (Page 1). Therefore, the answer is:"
            "\n\nYes, Project Orion will lift off on 14 March 2025. (Page 1)"
        )
        claims = cv.extract_claims(answer)
        claim_texts = [claim["text"] for claim in claims]
        self.assertNotIn("Therefore, the answer is", claim_texts)
        self.assertTrue(
            any("scheduled to launch on 14 March 2025" in text for text in claim_texts)
        )
        self.assertTrue(
            any("will lift off on 14 March 2025" in text for text in claim_texts)
        )
        result = cv.verify_answer_claims(
            answer=answer,
            pages=pages((1, ORION_PAGE_1)),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(result["all_claims_supported"], msg=result["claims"])
        self.assertEqual(len(result["claims"]), 2)
        self.assertEqual(
            {claim["status"] for claim in result["claims"]},
            {cv.SUPPORTED},
        )

    def test_meta_filter_keeps_factual_answer_sentences(self) -> None:
        self.assertTrue(cv.extract_claims("The answer is 42."))
        self.assertFalse(
            cv.extract_claims("This formula is explicitly stated in the document.")
        )
        self.assertFalse(
            cv.extract_claims("These values are explicitly stated in the document.")
        )

    def test_o4_allocated_funding_paraphrase_is_supported_and_quote_covers(self) -> None:
        answer = "The allocated funding for Project Orion is 4200 dollars. (Page 1)"
        claims = cv.extract_claims(answer)
        result = cv.verify_answer_claims(
            answer=answer,
            pages=pages((1, ORION_PAGE_1)),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(result["all_claims_supported"], msg=result["claims"])
        self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)
        self.assertTrue(
            cv._quote_covers_claim(
                claims[0]["text"],
                "The approved budget for Project Orion is 4200 dollars.",
                embed_fn=False,
                evidence_page_text=ORION_PAGE_1,
            )
        )

    def test_o5_project_designation_and_instrument_list_supported(self) -> None:
        answer = (
            "The three instruments on Project Orion are a thermal imager, a "
            "magnetometer, and a spectrometer. (Page 1)"
        )
        claims = cv.extract_claims(answer)
        result = cv.verify_answer_claims(
            answer=answer,
            pages=pages((1, ORION_PAGE_1)),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(result["all_claims_supported"], msg=result["claims"])
        quote = (
            "The Orion payload carries three instruments: a thermal imager, "
            "a magnetometer, and a spectrometer."
        )
        self.assertTrue(
            cv._quote_covers_claim(
                claims[0]["text"],
                quote,
                embed_fn=False,
                evidence_page_text=ORION_PAGE_1,
            )
        )
        self.assertFalse(
            cv._quote_covers_claim(
                claims[0]["text"],
                quote.replace("spectrometer", "camera"),
                embed_fn=False,
                evidence_page_text=ORION_PAGE_1,
            )
        )

    def test_o6_multi_metric_claim_supported_and_swapped_values_rejected(self) -> None:
        answer = (
            "The dry mass of Project Orion is 185 kg, the solar array output "
            "is 420 W, and the data downlink rate is 24 Mbps. These values "
            "are explicitly stated in the document (Page 2)."
        )
        claims = cv.extract_claims(answer)
        self.assertEqual(len(claims), 2)
        self.assertNotIn(
            "These values are explicitly stated in the document",
            [claim["text"] for claim in claims],
        )
        result = cv.verify_answer_claims(
            answer=answer,
            pages=pages((2, ORION_PAGE_2)),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(result["all_claims_supported"], msg=result["claims"])
        self.assertEqual(len(result["claims"]), 2)

        swapped = (
            "The dry mass of Project Orion is 420 W, the solar array output "
            "is 185 kg. (Page 2)"
        )
        swapped_result = cv.verify_answer_claims(
            answer=swapped,
            pages=pages((2, ORION_PAGE_2)),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertFalse(swapped_result["all_claims_supported"])
        self.assertNotEqual(
            swapped_result["claims"][0]["status"], cv.SUPPORTED
        )

    def test_o7_and_h3_quote_may_omit_subject_only_on_matching_page(self) -> None:
        orion_claim = (
            "The primary orbit of Project Orion is a 520 km circular orbit"
        )
        orion_quote = (
            "The primary orbit is a 520 km circular orbit with an inclination "
            "of 97.4 degrees."
        )
        self.assertTrue(
            cv._quote_covers_claim(
                orion_claim,
                orion_quote,
                embed_fn=False,
                evidence_page_text=ORION_PAGE_2,
            )
        )
        self.assertFalse(
            cv._quote_covers_claim(
                orion_claim,
                orion_quote,
                embed_fn=False,
                evidence_page_text=HELIOS_PAGE_2,
            )
        )
        self.assertFalse(
            cv._quote_covers_claim(
                "The primary orbit of Mars is a 520 km circular orbit",
                orion_quote,
                embed_fn=False,
                evidence_page_text=ORION_PAGE_2,
            )
        )

        helios_claim = (
            "The primary orbit of Project Helios is a 700 km circular orbit"
        )
        helios_quote = "The primary orbit is a 700 km circular orbit."
        self.assertTrue(
            cv._quote_covers_claim(
                helios_claim,
                helios_quote,
                embed_fn=False,
                evidence_page_text=HELIOS_PAGE_2,
            )
        )
        self.assertFalse(
            cv._quote_covers_claim(
                helios_claim,
                helios_quote,
                embed_fn=False,
                evidence_page_text=ORION_PAGE_2,
            )
        )

        # A sentence-initial capitalised claim word is not a different entity.
        self.assertTrue(
            cv._quote_covers_claim(
                "The data downlink rate of Project Orion is 24 Mbps",
                "Data downlink rate is 24 Mbps.",
                embed_fn=False,
                evidence_page_text=ORION_PAGE_2,
            )
        )

    def test_o8_result_meta_claim_and_judge_quote_are_supported(self) -> None:
        answer = (
            "The thermal vacuum test was completed on 9 February 2025 "
            "(Page 3). The result of the flight software version 4.2 passing "
            'the software acceptance review is stated as "passed" (Page 3).'
        )
        claims = cv.extract_claims(answer)
        result = cv.verify_answer_claims(
            answer=answer,
            pages=pages((3, ORION_PAGE_3)),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(result["all_claims_supported"], msg=result["claims"])
        self.assertEqual(len(result["claims"]), 2)
        self.assertTrue(
            cv._quote_covers_claim(
                claims[1]["text"],
                "Flight software version 4.2 passed the software acceptance "
                "review on 28 February 2025.",
                embed_fn=False,
                evidence_page_text=ORION_PAGE_3,
            )
        )

    def test_o9_display_formula_with_plain_scripts_and_meta_suffix(self) -> None:
        answer = (
            "The formula for the signal-to-noise ratio of the downlink is "
            "stated as:  \n"
            "$$ \\text{SNR} = \\frac{P_{\\text{rx}}}{k_{\\text{B}} T B} $$  \n"
            "This formula is explicitly stated in the document (Page 2)."
        )
        claims = cv.extract_claims(answer)
        self.assertEqual(len(claims), 1)
        self.assertIn("P_{\\text{rx}}", claims[0]["text"])
        self.assertNotIn("explicitly stated", claims[0]["text"])
        result = cv.verify_answer_claims(
            answer=answer,
            pages=pages((2, ORION_PAGE_2)),
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(result["all_claims_supported"], msg=result["claims"])
        self.assertEqual(av.find_math_warnings(answer, ORION_PAGE_2), [])
        self.assertEqual(av.find_unsupported_expressions(answer, ORION_PAGE_2), [])

        bad = (
            "The formula is: $$ \\text{SNR} = \\frac{P_{\\text{tx}}}"
            "{k_{\\text{B}} T B} $$ (Page 2)."
        )
        self.assertTrue(av.find_math_warnings(bad, ORION_PAGE_2))

    def test_h2_wrong_page_citation_rejected_and_correct_page_supported(self) -> None:
        helios_pages = pages((1, HELIOS_PAGE_1), (2, HELIOS_PAGE_2))
        wrong = (
            "The approved budget for Project Helios is $9100 (Page 1). "
            "The dry mass of Project Helios is 640 kg (Page 1)."
        )
        result = cv.verify_answer_claims(
            answer=wrong,
            pages=helios_pages,
            allow_llm=False,
            embed_fn=False,
        )
        self.assertFalse(result["all_claims_supported"])
        self.assertEqual(len(result["claims"]), 2)
        self.assertEqual(result["claims"][0]["status"], cv.SUPPORTED)
        self.assertNotEqual(result["claims"][1]["status"], cv.SUPPORTED)
        self.assertEqual(result["claims"][1]["cited_pages"], [1])

        correct = (
            "The approved budget for Project Helios is $9100 (Page 1). "
            "The dry mass of Project Helios is 640 kg (Page 2)."
        )
        correct_result = cv.verify_answer_claims(
            answer=correct,
            pages=helios_pages,
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(
            correct_result["all_claims_supported"],
            msg=correct_result["claims"],
        )

    def test_h3_orbit_requires_correct_cited_page(self) -> None:
        helios_pages = pages((1, HELIOS_PAGE_1), (2, HELIOS_PAGE_2))
        wrong = "The primary orbit of Project Helios is a 700 km circular orbit (Page 1)."
        wrong_result = cv.verify_answer_claims(
            answer=wrong,
            pages=helios_pages,
            allow_llm=False,
            embed_fn=False,
        )
        self.assertFalse(wrong_result["all_claims_supported"])
        self.assertNotEqual(
            wrong_result["claims"][0]["status"], cv.SUPPORTED
        )

        correct = "The primary orbit of Project Helios is a 700 km circular orbit (Page 2)."
        correct_result = cv.verify_answer_claims(
            answer=correct,
            pages=helios_pages,
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(
            correct_result["all_claims_supported"],
            msg=correct_result["claims"],
        )

    def test_detached_citation_is_attached_to_preceding_sentence(self) -> None:
        # The local model often emits the citation as a trailing sentence:
        # "Fact sentence. (Page N)". It must still bind to the fact sentence.
        helios_pages = pages((1, HELIOS_PAGE_1), (2, HELIOS_PAGE_2))
        helios_context = "\n\n".join(
            f"Page {entry['page']}:\n{entry['text']}" for entry in helios_pages
        )
        wrong = (
            "The primary orbit of Project Helios is a 700 km circular orbit. "
            "(Page 1)"
        )
        self.assertEqual(
            av._split_sentences(wrong),
            [
                "The primary orbit of Project Helios is a 700 km circular orbit. "
                "(Page 1)"
            ],
        )
        wrong_validation = av.validate_answer(
            wrong, [1, 2], helios_context
        )
        self.assertTrue(wrong_validation["numeric_warnings"])
        wrong_result = cv.verify_answer_claims(
            answer=wrong,
            pages=helios_pages,
            allow_llm=False,
            embed_fn=False,
        )
        self.assertFalse(wrong_result["all_claims_supported"])
        self.assertEqual(cv.extract_claims(wrong)[0]["cited_pages"], [1])

        right = (
            "The primary orbit of Project Helios is a 700 km circular orbit. "
            "(Page 2)"
        )
        right_validation = av.validate_answer(right, [1, 2], helios_context)
        self.assertEqual(right_validation["numeric_warnings"], [])
        self.assertEqual(right_validation["uncited_claim_warnings"], [])
        right_result = cv.verify_answer_claims(
            answer=right,
            pages=helios_pages,
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(
            right_result["all_claims_supported"],
            msg=right_result["claims"],
        )

    def test_o7_detached_citation_supported(self) -> None:
        orion_pages = pages((2, ORION_PAGE_2))
        answer = (
            "The primary orbit of Project Orion is a 520 km circular orbit. "
            "(Page 2)"
        )
        result = cv.verify_answer_claims(
            answer=answer,
            pages=orion_pages,
            allow_llm=False,
            embed_fn=False,
        )
        self.assertTrue(result["all_claims_supported"], msg=result["claims"])


if __name__ == "__main__":
    unittest.main()
