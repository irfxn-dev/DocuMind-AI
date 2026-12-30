import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from services import (  # noqa: E402
    answer_context,
    chunk_service,
    pdf_service,
    retrieval_service,
    vector_service,
)


DOC1_PAGES = [
    {
        "page": 1,
        "text": (
            "ALPHA FIELD GUIDE\n"
            "Abstract\n"
            "This first document explains alpha methods and alpha results."
        ),
        "layout_notes": [],
    },
    {
        "page": 2,
        "text": "Alpha methods continue with calibration steps and safety notes.",
        "layout_notes": [],
    },
]

DOC2_PAGES = [
    {
        "page": 1,
        "text": (
            "BETA SYSTEMS SURVEY\n"
            "Abstract\n"
            "This second document surveys beta pipelines and beta applications."
        ),
        "layout_notes": [],
    },
    {
        "page": 2,
        "text": (
            "1. Introduction\n"
            "Beta systems combine sensors and planning modules."
        ),
        "layout_notes": [],
    },
    {
        "page": 3,
        "text": (
            "2. Conclusion\n"
            "Beta systems need careful validation."
        ),
        "layout_notes": [],
    },
]

BROAD_PAGES = [
    {
        "page": 1,
        "text": (
            "Survey on Widget Networks\n"
            "Abstract\n"
            "This survey reviews widget networks and their applications.\n"
            "1. Introduction\n"
            "Widget networks connect many kinds of gadgets."
        ),
        "layout_notes": [],
    },
    {
        "page": 2,
        "text": "2. Background\nEarlier widget models used simple rules.",
        "layout_notes": [],
    },
    {
        "page": 3,
        "text": "3. Architecture\nLayers of widget networks process signals.",
        "layout_notes": [],
    },
    {
        "page": 4,
        "text": "4. Training\nWidget training uses gradient updates and validation.",
        "layout_notes": [],
    },
    {
        "page": 5,
        "text": "5. Evaluation\nBenchmarks compare widget networks on several tasks.",
        "layout_notes": [],
    },
    {
        "page": 6,
        "text": "6. Applications\nWidget networks appear in medicine and robotics.",
        "layout_notes": [],
    },
    {
        "page": 7,
        "text": "7. Limitations\nCurrent widget networks need more data.",
        "layout_notes": [],
    },
    {
        "page": 8,
        "text": "8. Conclusion\nWidget networks are promising and need future work.",
        "layout_notes": [],
    },
    {
        "page": 9,
        "text": "References\n[1] A. Author, Widget paper, arXiv:2001.00001 (2020).",
        "layout_notes": [],
    },
]


class InMemoryCollection:
    """Small offline Chroma-like store used only by regression tests."""

    def __init__(self, ignore_where=False):
        self.ids = []
        self.documents = []
        self.metadatas = []
        self.ignore_where = ignore_where

    def add(self, ids, documents, metadatas):
        if not (len(ids) == len(documents) == len(metadatas)):
            raise ValueError("mismatched add arguments")
        self.ids.extend(ids)
        self.documents.extend(documents)
        self.metadatas.extend(dict(metadata) for metadata in metadatas)

    def _indices(self, where):
        if self.ignore_where or not where:
            return list(range(len(self.ids)))
        return [
            index
            for index, metadata in enumerate(self.metadatas)
            if all(metadata.get(key) == value for key, value in where.items())
        ]

    def get(self, where=None, include=None):  # noqa: ARG002
        indices = self._indices(where)
        return {
            "ids": [self.ids[index] for index in indices],
            "documents": [self.documents[index] for index in indices],
            "metadatas": [self.metadatas[index] for index in indices],
        }

    def query(self, query_texts, n_results, where=None, include=None):  # noqa: ARG002
        indices = self._indices(where)
        selected = indices[:n_results]
        return {
            "ids": [[self.ids[index] for index in selected]],
            "documents": [[self.documents[index] for index in selected]],
            "metadatas": [[self.metadatas[index] for index in selected]],
            "distances": [[0.1 + index * 0.01 for index in range(len(selected))]],
        }

    def delete(self, where=None, ids=None):  # noqa: ARG002
        if where is None:
            return
        kept = [
            index
            for index, metadata in enumerate(self.metadatas)
            if not all(metadata.get(key) == value for key, value in where.items())
        ]
        self.ids = [self.ids[index] for index in kept]
        self.documents = [self.documents[index] for index in kept]
        self.metadatas = [self.metadatas[index] for index in kept]


class TailBiasedCollection(InMemoryCollection):
    """Simulates generic vector queries drifting toward back-matter pages."""

    def query(self, query_texts, n_results, where=None, include=None):  # noqa: ARG002
        indices = self._indices(where)
        indices.sort(
            key=lambda index: (
                self.metadatas[index].get("page") or 0,
                self.metadatas[index].get("chunk_index") or 0,
            ),
            reverse=True,
        )
        selected = indices[:n_results]
        return {
            "ids": [[self.ids[index] for index in selected]],
            "documents": [[self.documents[index] for index in selected]],
            "metadatas": [[self.metadatas[index] for index in selected]],
            "distances": [[0.1 + index * 0.01 for index in range(len(selected))]],
        }


def store_pages(collection, pages, filename, *, verify_storage=False):
    chunks = chunk_service.split_text_into_chunks(pages)
    with patch.object(vector_service, "collection", collection):
        return vector_service.store_chunks(
            chunks,
            filename,
            verify_storage=verify_storage,
        )


class TestSecondUploadAndQuestionIsolation(unittest.TestCase):
    def test_second_upload_becomes_active_and_answers_use_second_document(self):
        collection = InMemoryCollection()
        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
        ):
            client = TestClient(app)
            with patch(
                "main.extract_text_from_pdf",
                side_effect=[DOC1_PAGES, DOC2_PAGES],
            ):
                first = client.post(
                    "/upload-pdf",
                    files={"file": ("alpha.pdf", b"%PDF-1.4 alpha", "application/pdf")},
                )
                second = client.post(
                    "/upload-pdf",
                    files={"file": ("beta.pdf", b"%PDF-1.4 beta", "application/pdf")},
                )

            self.assertEqual(first.status_code, 200)
            self.assertEqual(second.status_code, 200)
            first_body = first.json()
            second_body = second.json()
            self.assertNotEqual(first_body["document_id"], second_body["document_id"])
            self.assertEqual(second_body["filename"], "beta.pdf")
            self.assertEqual(second_body["total_chunks"], 3)
            self.assertEqual(second_body["extracted_pages"], 3)
            self.assertEqual(second_body["empty_pages"], [])

            second_doc_id = second_body["document_id"]
            second_chunks = collection.get(
                where={"document_id": second_doc_id}
            )
            self.assertEqual(
                [metadata["page"] for metadata in second_chunks["metadatas"]],
                [1, 2, 3],
            )
            self.assertTrue(all(
                metadata["document_id"] == second_doc_id
                and metadata["filename"] == "beta.pdf"
                for metadata in second_chunks["metadatas"]
            ))

            captured = {}

            def fake_generate(question, context):
                captured["question"] = question
                captured["context"] = context
                return "Beta systems combine sensors and planning modules (Page 2)."

            with patch("main.generate_answer", side_effect=fake_generate):
                second_answer = client.get(
                    "/ask",
                    params={
                        "question": "What are beta systems?",
                        "document_id": second_doc_id,
                    },
                )

            self.assertEqual(second_answer.status_code, 200)
            second_answer_body = second_answer.json()
            self.assertEqual(second_answer_body["document_id"], second_doc_id)
            self.assertIn("BETA SYSTEMS SURVEY", captured["context"])
            self.assertNotIn("ALPHA", captured["context"])
            self.assertEqual(second_answer_body["source_pages"], [1, 2, 3])
            self.assertTrue(all(
                "ALPHA" not in source["excerpt"]
                for source in second_answer_body["sources"]
            ))
            self.assertTrue(
                second_answer_body["answer_validation"]["all_citations_available"]
            )
            self.assertEqual(second_answer_body["answer_validation"]["cited_pages"], [2])

            with patch(
                "main.generate_answer",
                return_value="Alpha methods use calibration steps (Page 2).",
            ):
                first_answer = client.get(
                    "/ask",
                    params={
                        "question": "What are alpha methods?",
                        "document_id": first_body["document_id"],
                    },
                )

            self.assertEqual(first_answer.status_code, 200)
            first_answer_body = first_answer.json()
            self.assertEqual(first_answer_body["document_id"], first_body["document_id"])
            self.assertTrue(all(
                "BETA" not in source["excerpt"]
                for source in first_answer_body["sources"]
            ))

    def test_failed_extraction_keeps_previous_document_available(self):
        collection = InMemoryCollection()
        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
        ):
            client = TestClient(app)
            with patch("main.extract_text_from_pdf", return_value=DOC1_PAGES):
                first = client.post(
                    "/upload-pdf",
                    files={"file": ("alpha.pdf", b"%PDF-1.4 alpha", "application/pdf")},
                )
            self.assertEqual(first.status_code, 200)
            first_doc_id = first.json()["document_id"]
            stored_before = len(collection.ids)

            with patch(
                "main.extract_text_from_pdf",
                side_effect=RuntimeError("cannot parse pdf"),
            ):
                failed = client.post(
                    "/upload-pdf",
                    files={"file": ("bad.pdf", b"%PDF-1.4 bad", "application/pdf")},
                )

            self.assertEqual(failed.status_code, 400)
            self.assertIn("Could not extract text", failed.json()["detail"])
            self.assertEqual(len(collection.ids), stored_before)
            self.assertEqual(
                {metadata["document_id"] for metadata in collection.metadatas},
                {first_doc_id},
            )

            with patch(
                "main.generate_answer",
                return_value="Alpha methods use calibration steps (Page 2).",
            ):
                answer = client.get(
                    "/ask",
                    params={"question": "What are alpha methods?", "document_id": first_doc_id},
                )
            self.assertEqual(answer.status_code, 200)
            self.assertIn("ALPHA", answer.json()["sources"][0]["excerpt"].upper())

    def test_invalid_or_textless_pdf_fails_clearly_without_indexing(self):
        collection = InMemoryCollection()
        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
        ):
            client = TestClient(app)
            invalid = client.post(
                "/upload-pdf",
                files={"file": ("broken.pdf", b"this is not a pdf", "application/pdf")},
            )
            self.assertEqual(invalid.status_code, 400)
            self.assertIn("Could not extract text", invalid.json()["detail"])
            self.assertEqual(collection.ids, [])

            empty = client.post(
                "/upload-pdf",
                files={"file": ("empty.pdf", b"", "application/pdf")},
            )
            self.assertEqual(empty.status_code, 400)
            self.assertIn("Uploaded file is empty", empty.json()["detail"])
            self.assertEqual(collection.ids, [])

            with tempfile.TemporaryDirectory() as temporary_directory:
                blank_path = Path(temporary_directory) / "blank.pdf"
                blank_document = pymupdf.open()
                blank_document.new_page()
                blank_document.save(str(blank_path))
                blank_document.close()
                blank_pdf = blank_path.read_bytes()

            blank = client.post(
                "/upload-pdf",
                files={"file": ("blank.pdf", blank_pdf, "application/pdf")},
            )
            self.assertEqual(blank.status_code, 422)
            self.assertIn("No extractable text", blank.json()["detail"])
            self.assertEqual(collection.ids, [])

            with patch(
                "main.extract_text_from_pdf",
                return_value=[{"page": 1, "text": "   ", "layout_notes": []}],
            ):
                textless = client.post(
                    "/upload-pdf",
                    files={"file": ("blank.pdf", b"%PDF-1.4 blank", "application/pdf")},
                )
            self.assertEqual(textless.status_code, 422)
            self.assertIn("No extractable text", textless.json()["detail"])
            self.assertEqual(collection.ids, [])

    def test_storage_chunk_count_mismatch_is_not_reported_as_success(self):
        collection = InMemoryCollection()
        with patch.object(vector_service, "collection", collection):
            client = TestClient(app)
            with (
                patch("main.extract_text_from_pdf", return_value=DOC1_PAGES),
                patch(
                    "main.store_chunks",
                    return_value={"document_id": "doc-mismatch", "stored_chunks": 0},
                ),
            ):
                response = client.post(
                    "/upload-pdf",
                    files={"file": ("alpha.pdf", b"%PDF-1.4 alpha", "application/pdf")},
                )

        self.assertEqual(response.status_code, 500)
        self.assertIn("stored chunk count did not match", response.json()["detail"])

    def test_store_chunks_verification_rejects_unpersisted_chunks(self):
        class UnpersistedCollection(InMemoryCollection):
            def get(self, where=None, include=None):  # noqa: ARG002
                return {"ids": [], "documents": [], "metadatas": []}

        collection = UnpersistedCollection()
        chunks = chunk_service.split_text_into_chunks(DOC1_PAGES)
        with patch.object(vector_service, "collection", collection):
            with self.assertRaisesRegex(RuntimeError, "did not match"):
                vector_service.store_chunks(
                    chunks,
                    "alpha.pdf",
                    verify_storage=True,
                )

    def test_unknown_document_returns_clear_insufficient_context(self):
        collection = InMemoryCollection()
        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
            patch("main.generate_answer") as mock_generate,
        ):
            client = TestClient(app)
            response = client.get(
                "/ask",
                params={"question": "What does it say?", "document_id": "missing-doc"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertIn("Insufficient context", response.json()["detail"])
        mock_generate.assert_not_called()


class TestCrossDocumentRetrievalPrevention(unittest.TestCase):
    def test_leaky_collection_still_returns_only_requested_document(self):
        collection = InMemoryCollection(ignore_where=True)
        first = store_pages(collection, DOC1_PAGES, "alpha.pdf")
        second = store_pages(collection, DOC2_PAGES, "beta.pdf")

        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                second_results = retrieval_service.search_documents(
                    "What are beta systems?",
                    second["document_id"],
                )
                first_results = retrieval_service.search_documents(
                    "What are alpha methods?",
                    first["document_id"],
                )
            second_context, second_pages = answer_context.build_grounded_context(
                second["document_id"],
                second_results,
                collection=collection,
            )

        self.assertTrue(second_results)
        self.assertTrue(all("BETA" in item["text"].upper() for item in second_results))
        self.assertTrue(all("ALPHA" not in item["text"].upper() for item in second_results))
        self.assertTrue(all(item["page"] in {1, 2, 3} for item in second_results))
        self.assertTrue(first_results)
        self.assertTrue(all("ALPHA" in item["text"].upper() for item in first_results))
        self.assertTrue(all("BETA" not in item["text"].upper() for item in first_results))
        self.assertIn("BETA", second_context.upper())
        self.assertNotIn("ALPHA", second_context.upper())
        self.assertTrue(all(page["page"] in {1, 2, 3} for page in second_pages))


class TestBroadSummaryRetrieval(unittest.TestCase):
    def test_broad_question_detection_excludes_targeted_questions(self):
        for question in (
            "What does this PDF say?",
            "What is this document about?",
            "What is the main objective of this document?",
            "Summarize the paper.",
            "Give me a summary of this document.",
            "What are the main points of this paper?",
            "What information is in the document?",
        ):
            with self.subTest(question=question):
                self.assertTrue(retrieval_service.is_broad_summary_question(question))
        for question in (
            "What does this PDF say about attention?",
            "Summarize section 3 of this document.",
            "What is the summary of section 2?",
            "Explain scaled dot-product attention.",
            "What is the main objective of the training procedure?",
        ):
            with self.subTest(question=question):
                self.assertFalse(retrieval_service.is_broad_summary_question(question))

    def test_broad_question_samples_representative_pages_not_tail_references(self):
        collection = TailBiasedCollection()
        stored = store_pages(collection, BROAD_PAGES, "widgets.pdf")
        document_id = stored["document_id"]

        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                results = retrieval_service.search_documents(
                    "What does this PDF say?",
                    document_id,
                )
            context, context_pages = answer_context.build_grounded_context(
                document_id,
                results,
                collection=collection,
            )

        self.assertEqual(len(results), 5)
        self.assertEqual([item["page"] for item in results], [1, 2, 4, 6, 8])
        self.assertTrue(all(item.get("representative") for item in results))
        self.assertTrue(all(
            item.get("retrieval_mode") == "representative_summary"
            for item in results
        ))
        self.assertEqual(results[0]["page"], 1)
        self.assertNotIn(9, [item["page"] for item in results])
        self.assertIn("Abstract", context)
        self.assertIn("2. Background", context)
        self.assertIn("6. Applications", context)
        self.assertIn("8. Conclusion", context)
        self.assertNotIn("References", context)
        self.assertEqual([page["page"] for page in context_pages], [1, 2, 4, 6, 8])

    def test_broad_question_recovers_flattened_inline_headings(self):
        flattened_pages = [
            {
                "page": page["page"],
                "text": " ".join(page["text"].splitlines()),
                "layout_notes": [],
            }
            for page in BROAD_PAGES
        ]
        collection = TailBiasedCollection()
        document_id = store_pages(
            collection, flattened_pages, "widgets_flat.pdf"
        )["document_id"]

        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                results = retrieval_service.search_documents(
                    "What does this PDF say?",
                    document_id,
                )
            context, context_pages = answer_context.build_grounded_context(
                document_id,
                results,
                collection=collection,
            )

        self.assertEqual([item["page"] for item in results], [1, 2, 4, 6, 8])
        self.assertTrue(all(item.get("representative") for item in results))
        self.assertIn("2. Background", context)
        self.assertIn("6. Applications", context)
        self.assertIn("8. Conclusion", context)
        self.assertNotIn("References", context)
        self.assertNotIn("[1] A. Author", context)
        self.assertEqual([page["page"] for page in context_pages], [1, 2, 4, 6, 8])

    def test_heading_only_chunk_uses_following_body_on_same_page(self):
        document_data = {
            "p1c0": {
                "text": "Widget Survey Abstract This survey reviews widgets.",
                "page": 1,
                "chunk_index": 0,
            },
            "p2c0": {
                "text": "2 Background",
                "page": 2,
                "chunk_index": 0,
            },
            "p2c1": {
                "text": (
                    "Earlier widget models used simple rules and required "
                    "manual tuning."
                ),
                "page": 2,
                "chunk_index": 1,
            },
            "p3c0": {
                "text": "3 Conclusion",
                "page": 3,
                "chunk_index": 0,
            },
            "p3c1": {
                "text": (
                    "Widget networks are promising and deserve further study."
                ),
                "page": 3,
                "chunk_index": 1,
            },
        }
        ordered_ids = retrieval_service._ordered_chunk_ids(document_data)
        anchors, top_level_pages = retrieval_service._find_section_structure(
            document_data, ordered_ids
        )

        self.assertEqual(anchors[2], "p2c1")
        self.assertEqual(anchors[3], "p3c1")
        self.assertEqual(top_level_pages, {2, 3})

        selected = retrieval_service.select_representative_chunks(
            document_data, 3
        )
        self.assertEqual([item["page"] for item in selected], [1, 2, 3])
        self.assertIn("Earlier widget models", selected[1]["text"])
        self.assertIn("deserve further study", selected[2]["text"])

    def test_targeted_question_keeps_relevance_ranked_results(self):
        collection = TailBiasedCollection()
        document_id = store_pages(collection, BROAD_PAGES, "widgets.pdf")["document_id"]

        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                results = retrieval_service.search_documents(
                    "What does this PDF say about widget training?",
                    document_id,
                )

        self.assertEqual(results[0]["page"], 4)
        self.assertNotIn("representative", results[0])
        self.assertNotIn("retrieval_mode", results[0])

    def test_ask_uses_representative_broad_context_and_preserves_citations(self):
        collection = TailBiasedCollection()
        document_id = store_pages(collection, BROAD_PAGES, "widgets.pdf")["document_id"]
        captured = {}

        def fake_generate(question, context):
            captured["context"] = context
            return (
                "The survey reviews widget networks (Page 1) and concludes "
                "that future work is needed (Page 8)."
            )

        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
            patch("main.generate_answer", side_effect=fake_generate),
        ):
            client = TestClient(app)
            response = client.get(
                "/ask",
                params={
                    "question": "What does this PDF say?",
                    "document_id": document_id,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["document_id"], document_id)
        self.assertEqual(body["source_pages"], [1, 2, 4, 6, 8])
        self.assertIn("Abstract", captured["context"])
        self.assertIn("8. Conclusion", captured["context"])
        self.assertTrue(body["answer_validation"]["all_citations_available"])
        self.assertFalse(body["answer_validation"]["invalid_citations"])
        self.assertTrue(all(
            source["page"] in {1, 2, 4, 6, 8}
            for source in body["sources"]
        ))


class TestEvidenceSufficiencyGuard(unittest.TestCase):
    @staticmethod
    def _chunk(text, distance=None):
        result = {"page": 1, "chunk_index": 0, "text": text}
        if distance is not None:
            result["distance"] = distance
        return result

    def test_rejects_unrelated_low_overlap_high_distance_retrieval(self):
        self.assertFalse(
            retrieval_service.has_sufficient_evidence(
                "What is the capital of Mars?",
                [self._chunk("Recurrent layers are trained on GPU hardware.", 0.92)],
            )
        )
        self.assertFalse(
            retrieval_service.has_sufficient_evidence(
                "What is the author's favorite color?",
                [self._chunk("The figure uses a blue color for attention.", 0.86)],
            )
        )
        self.assertFalse(
            retrieval_service.has_sufficient_evidence(
                "What moral lesson does this research paper teach?",
                [self._chunk("Layers require sequential operations.", 0.69)],
            )
        )

    def test_allows_relevant_or_low_distance_retrieval(self):
        self.assertTrue(
            retrieval_service.has_sufficient_evidence(
                "What is scaled dot-product attention?",
                [
                    self._chunk(
                        "Scaled dot-product attention uses softmax and a square root.",
                        0.37,
                    )
                ],
            )
        )
        self.assertTrue(
            retrieval_service.has_sufficient_evidence(
                "What is the author's favorite color?",
                [self._chunk("The figure uses a blue color for attention.", 0.50)],
            )
        )

    def test_allows_legacy_chunks_without_distance_and_broad_questions(self):
        self.assertTrue(
            retrieval_service.has_sufficient_evidence(
                "What is the capital of Mars?",
                [self._chunk("Unrelated legacy retrieval text.")],
            )
        )
        self.assertTrue(
            retrieval_service.has_sufficient_evidence(
                "What does this PDF say?",
                [self._chunk("Representative excerpt without query terms.", 0.95)],
            )
        )


class TestSparsePagesAndExtraction(unittest.TestCase):
    def test_real_extraction_and_upload_preserve_sparse_page_numbers(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "sparse.pdf"
            document = pymupdf.open()
            first = document.new_page()
            first.insert_text((72, 72), "Sparse first page content.")
            document.new_page()
            third = document.new_page()
            third.insert_text((72, 72), "Sparse third page content.")
            document.save(str(pdf_path))
            document.close()

            pages = pdf_service.extract_text_from_pdf(str(pdf_path))

        self.assertEqual([page["page"] for page in pages], [1, 2, 3])
        self.assertIn("Sparse first page content.", pages[0]["text"])
        self.assertEqual(pages[1]["text"].strip(), "")
        self.assertIn("Sparse third page content.", pages[2]["text"])

        chunks = chunk_service.split_text_into_chunks(pages)
        self.assertEqual(sorted({chunk["page"] for chunk in chunks}), [1, 3])
        self.assertTrue(all(chunk["text"].strip() for chunk in chunks))

        collection = InMemoryCollection()
        with (
            patch.object(vector_service, "collection", collection),
            patch.object(retrieval_service, "collection", collection),
        ):
            client = TestClient(app)
            with patch("main.extract_text_from_pdf", return_value=pages):
                response = client.post(
                    "/upload-pdf",
                    files={"file": ("sparse.pdf", b"%PDF-1.4 sparse", "application/pdf")},
                )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["total_pages"], 3)
        self.assertEqual(body["extracted_pages"], 2)
        self.assertEqual(body["empty_pages"], [2])
        self.assertEqual(body["total_chunks"], 2)
        stored = collection.get(where={"document_id": body["document_id"]})
        self.assertEqual(
            sorted(metadata["page"] for metadata in stored["metadatas"]),
            [1, 3],
        )
        self.assertTrue(all(
            metadata["document_id"] == body["document_id"]
            for metadata in stored["metadatas"]
        ))

    def test_system_instruction_guides_broad_overview_without_inventing(self):
        from services.settings import SHARED_SYSTEM_INSTRUCTION

        self.assertIn("broad overview or summary questions", SHARED_SYSTEM_INSTRUCTION)
        self.assertIn("fragmented", SHARED_SYSTEM_INSTRUCTION)
        self.assertIn("never invent", SHARED_SYSTEM_INSTRUCTION)


if __name__ == "__main__":
    unittest.main()
