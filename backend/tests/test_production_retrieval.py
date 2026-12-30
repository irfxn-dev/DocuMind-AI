import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services import retrieval_service, vector_service  # noqa: E402
from services import chunk_service  # noqa: E402
from services.chunk_service import split_text_into_chunks  # noqa: E402
from services.settings import Settings  # noqa: E402


DOCUMENT_ID = "test-document-id"


class FakeBM25:
    def __init__(self, corpus):
        self.corpus = corpus

    def get_scores(self, _query_tokens):
        return [
            float(len(self.corpus) - index)
            for index in range(len(self.corpus))
        ]


class FakeCollection:
    def __init__(self, pages):
        self.ids = [f"chunk-{index}" for index in range(len(pages))]
        self.documents = [f"document text {index}" for index in range(len(pages))]
        self.metadatas = [
            {
                "document_id": DOCUMENT_ID,
                "filename": "test.pdf",
                "page": page,
                "chunk_index": index,
                "chunk_size": 1000,
                "chunk_overlap": 200,
            }
            for index, page in enumerate(pages)
        ]
        self.get_calls = []
        self.query_calls = []

    def get(self, **kwargs):
        self.get_calls.append(kwargs)
        return {
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas,
        }

    def query(self, **kwargs):
        self.query_calls.append(kwargs)
        count = kwargs["n_results"]
        return {
            "ids": [self.ids[:count]],
            "distances": [[index / 100 for index in range(count)]],
        }


class TestChunkingAndIndexMetadata(unittest.TestCase):
    def test_default_and_explicit_chunk_configuration_is_1000_200(self):
        page_text = ("word " * 800).strip()
        pages = [
            {"page": 1, "text": page_text},
            {"page": 2, "text": "second-page " * 30},
        ]

        with patch.object(chunk_service, "settings", Settings()):
            default_chunks = split_text_into_chunks(pages)
        explicit_chunks = split_text_into_chunks(
            pages,
            chunk_size=1000,
            chunk_overlap=200,
        )

        for chunks in (default_chunks, explicit_chunks):
            self.assertGreater(len(chunks), 2)
            self.assertTrue(all(
                len(chunk["text"]) <= 1000 for chunk in chunks
            ))
            self.assertTrue(all(
                chunk["chunk_size"] == 1000
                and chunk["chunk_overlap"] == 200
                for chunk in chunks
            ))

    def test_chunks_do_not_cross_pages_and_indexes_are_unique_per_page(self):
        pages = [
            {"page": 3, "text": "ALPHA " * 500},
            {"page": 4, "text": "BRAVO " * 500},
        ]

        chunks = split_text_into_chunks(
            pages,
            chunk_size=1000,
            chunk_overlap=200,
        )

        for page_number, marker, other_marker in (
            (3, "ALPHA", "BRAVO"),
            (4, "BRAVO", "ALPHA"),
        ):
            page_chunks = [
                chunk for chunk in chunks if chunk["page"] == page_number
            ]
            indexes = [chunk["chunk_index"] for chunk in page_chunks]
            self.assertEqual(indexes, list(range(len(page_chunks))))
            self.assertTrue(all(marker in chunk["text"] for chunk in page_chunks))
            self.assertTrue(all(
                other_marker not in chunk["text"] for chunk in page_chunks
            ))

    def test_repeated_page_entries_keep_chunk_indexes_unique(self):
        chunks = split_text_into_chunks(
            [
                {"page": 5, "text": "FIRST " * 400},
                {"page": 5, "text": "SECOND " * 400},
            ],
            chunk_size=1000,
            chunk_overlap=200,
        )
        indexes = [chunk["chunk_index"] for chunk in chunks]

        self.assertEqual(indexes, list(range(len(indexes))))
        self.assertTrue(all(
            ("FIRST" in chunk["text"]) != ("SECOND" in chunk["text"])
            for chunk in chunks
        ))

    def test_chunk_configuration_validation(self):
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            split_text_into_chunks(
                [{"page": 1, "text": "text"}],
                chunk_size=1000,
                chunk_overlap=1000,
            )
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            split_text_into_chunks(
                [{"page": 1, "text": "text"}],
                chunk_size=0,
                chunk_overlap=0,
            )

    def test_storage_preserves_page_document_and_chunking_metadata(self):
        collection = FakeCollection([])
        collection.add_calls = []
        collection.add = lambda **kwargs: collection.add_calls.append(kwargs)
        chunks = [
            {
                "text": "page one chunk",
                "page": 1,
                "chunk_index": 0,
                "chunk_size": 1000,
                "chunk_overlap": 200,
            },
            {
                "text": "page two chunk",
                "page": 2,
                "chunk_index": 0,
                "chunk_size": 1000,
                "chunk_overlap": 200,
            },
        ]

        with patch.object(vector_service, "collection", collection):
            result = vector_service.store_chunks(chunks, "source.pdf")

        self.assertEqual(result["stored_chunks"], 2)
        metadata = collection.add_calls[0]["metadatas"]
        self.assertEqual({item["document_id"] for item in metadata}, {
            result["document_id"]
        })
        self.assertTrue(all(
            item["filename"] == "source.pdf" for item in metadata
        ))
        self.assertEqual([item["page"] for item in metadata], [1, 2])
        self.assertEqual([item["chunk_index"] for item in metadata], [0, 0])
        self.assertTrue(all(item["chunk_size"] == 1000 for item in metadata))
        self.assertTrue(all(item["chunk_overlap"] == 200 for item in metadata))


class TestRetrievalPageDiversity(unittest.TestCase):
    def retrieve(self, pages, config=None, top_k=None):
        collection = FakeCollection(pages)
        config = config or Settings()
        with (
            patch.object(retrieval_service, "collection", collection),
            patch.object(retrieval_service, "settings", config),
            patch.object(retrieval_service, "BM25Okapi", FakeBM25),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            results = retrieval_service.search_documents(
                question="What information is in the document?",
                document_id=DOCUMENT_ID,
                top_k=top_k,
            )
        return results, collection

    def test_retrieval_uses_top_ten_candidates_and_document_filter(self):
        results, collection = self.retrieve(
            [1, 1, 2, 2, 3] + list(range(4, 24)),
        )

        self.assertEqual(len(results), 5)
        self.assertEqual(collection.query_calls[0]["n_results"], 20)
        self.assertEqual(
            collection.query_calls[0]["where"],
            {"document_id": DOCUMENT_ID},
        )
        self.assertEqual(
            collection.get_calls[0]["where"],
            {"document_id": DOCUMENT_ID},
        )
        self.assertEqual(
            [item["page"] for item in results],
            [1, 2, 3, 4, 5],
        )
        self.assertEqual(
            [item["rrf_rank"] for item in results],
            [1, 3, 5, 6, 7],
        )
        self.assertEqual(
            [item["selected_rank"] for item in results],
            [1, 2, 3, 4, 5],
        )
        self.assertTrue(all("rrf_score" in item for item in results))
        self.assertTrue(all(item["candidate_pool_size"] == 10 for item in results))
        self.assertTrue(all(item["rrf_rank"] <= 10 for item in results))
        self.assertTrue(all(
            item["chunking_config"] == "1000/200" for item in results
        ))

    def test_fallback_relaxes_page_limit_when_fewer_than_five_pages_exist(self):
        results, _ = self.retrieve([1, 1, 2, 2, 3, 3, 4, 4, 1, 2])

        self.assertEqual(len(results), 5)
        self.assertEqual([item["page"] for item in results], [1, 2, 3, 4, 1])
        self.assertFalse(any(
            item["page_diversity_relaxed"] for item in results[:4]
        ))
        self.assertTrue(results[4]["page_diversity_relaxed"])

    def test_returns_exactly_five_when_five_candidates_are_available(self):
        results, _ = self.retrieve([1, 2, 3, 4, 5])

        self.assertEqual(len(results), 5)
        self.assertEqual([item["page"] for item in results], [1, 2, 3, 4, 5])

    def test_returns_fewer_than_five_when_fewer_candidates_exist(self):
        results, collection = self.retrieve([1, 2, 3])

        self.assertEqual(len(results), 3)
        self.assertEqual(collection.query_calls[0]["n_results"], 3)

    def test_configuration_restores_non_diverse_rrf_order(self):
        config = Settings(
            candidate_k=20,
            final_top_k=5,
            page_diversity_enabled=False,
        )

        results, collection = self.retrieve([1, 1, 2, 2, 3, 4], config=config)

        self.assertEqual([item["rrf_rank"] for item in results], [1, 2, 3, 4, 5])
        self.assertEqual([item["page"] for item in results], [1, 1, 2, 2, 3])
        self.assertEqual(collection.query_calls[0]["n_results"], 6)

    def test_settings_load_all_supported_environment_values(self):
        values = {
            "CHUNK_SIZE": "1000",
            "CHUNK_OVERLAP": "200",
            "CANDIDATE_K": "10",
            "FINAL_TOP_K": "5",
            "PAGE_DIVERSITY_ENABLED": "true",
            "MAX_CHUNKS_PER_PAGE": "1",
        }
        with patch.dict(os.environ, values):
            config = Settings.from_environment()

        self.assertEqual(config, Settings())
        with self.assertRaisesRegex(ValueError, "candidate_k"):
            Settings(candidate_k=4, final_top_k=5)


if __name__ == "__main__":
    unittest.main()
