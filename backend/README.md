# DocuMind AI Backend

## Retrieval configuration

Backend settings are read from environment variables (and the existing
`backend/.env` file) at startup. Defaults use the Experiment D-selected
configuration:

| Variable | Default | Description |
| --- | ---: | --- |
| `CHUNK_SIZE` | `1000` | Maximum characters in a page-local chunk |
| `CHUNK_OVERLAP` | `200` | Character overlap between chunks on the same page |
| `CANDIDATE_K` | `10` | Number of highest-ranked RRF candidates reranked |
| `FINAL_TOP_K` | `5` | Default number of final retrieval results |
| `PAGE_DIVERSITY_ENABLED` | `true` | Apply page-diversity selection after RRF |
| `MAX_CHUNKS_PER_PAGE` | `1` | Page cap before fallback fills remaining results |

Configuration is validated at application import/startup. Chunk overlap must
be non-negative and smaller than chunk size; candidate count and page cap must
be positive; candidate count must be at least final result count; final result
count must be between one and ten.

The existing query preprocessing, expansion, BM25 tokenization/scoring,
semantic embedding model, document filter, and RRF formula are unchanged.
The semantic search candidate count retains its previous `max(final_top_k *
4, 10)` behavior (bounded by the document size). After fusion, the service
considers the configured top `CANDIDATE_K` RRF candidates. It selects the
highest-ranked candidate from an eligible page until `FINAL_TOP_K` is reached.
If no eligible page remains, it relaxes the cap for the highest-ranked
deferred candidate. The result retains `rrf_score` and includes `rrf_rank`,
`selected_rank`, `candidate_pool_size`, and `page_diversity_relaxed`
diagnostics. Existing result fields and API response envelopes are preserved.

For broad whole-document questions, retrieval instead samples representative
section starts across the document (front matter plus evenly spaced major
sections) and excludes back matter after references. Heading recovery works
for both line-separated headings and headings flattened inline by older PDF
extraction; it reads existing chunks and does not rewrite persisted metadata.

## Evidence sufficiency and answer validation

`/ask` keeps the normal prompt-level abstention instructions. In addition, it
can return HTTP 200 with `insufficient_evidence: true` without calling the LLM
when all retrieved chunks are far from the question semantically and the
question's distinctive terms are largely absent. If retrieval results carry
no semantic distance metadata (for example, mocked or legacy callers), this
guard falls back to normal generation.

Every generated answer includes an advisory `answer_validation` object. Its
deterministic, lexical checks cover page-citation availability and support,
uncited factual sentences, Big-O expressions, equation symbols/scripts and
flattened scaling factors, comparison direction and qualifiers, and requested
enumeration counts. `semantic_validation_performed` remains `false`: warnings
are evidence signals, not proof of semantic entailment.

The `/search` endpoint still accepts an explicit `top_k` override; without an
override it uses `FINAL_TOP_K`. `/ask` uses `FINAL_TOP_K`.

To restore the previous default five-result behavior without diversity, set:

```dotenv
CHUNK_SIZE=4000
CHUNK_OVERLAP=200
CANDIDATE_K=20
FINAL_TOP_K=5
PAGE_DIVERSITY_ENABLED=false
```

Newly uploaded chunks are indexed with `chunk_size` and `chunk_overlap`
metadata in addition to the existing document ID, filename, page, and
per-page chunk index. Retrieved chunks identify their configuration as
`chunking_config`. Existing indexed chunks do not contain chunk-size
metadata, so their configuration is reported as `unknown`; it is not inferred
or silently rewritten.

## Existing ChromaDB documents and reindexing

Application startup never reindexes or deletes documents. The upload endpoint
keeps the original PDF only in a temporary file, deletes that file after
processing, and assigns each upload a new document ID. Older chunks may not
record chunk size or overlap metadata.

There is no automatic in-place reindex operation. To migrate a document
safely:

1. Keep the existing document ID and back up `backend/chroma_db` before any
   cleanup.
2. Obtain the original PDF and upload it again after configuring the desired
   chunk settings. The upload creates a new document ID; it does not modify
   the old document. Both versions coexist temporarily in ChromaDB, but a
   search uses one document ID and will not combine their chunks.
3. Verify the upload's chunk count, new ID, stored `chunk_size` /
   `chunk_overlap` metadata, and `/search` results using that new ID.
4. Update the client or application record to use the verified new document
   ID. Retrieval is filtered by one document ID, so the old and new chunk
   sets are not combined in a search.
5. Only after verification, switching references, and taking a backup, an
   operator should explicitly remove the old document's chunks by its exact
   ID to avoid retaining duplicate content:

   ```python
   from services.vector_service import collection

   collection.delete(where={"document_id": "EXACT_OLD_DOCUMENT_ID"})
   ```

Never delete the collection or use an unfiltered delete for a document
migration. If re-upload or validation fails, leave the original document
untouched and continue using its existing ID.

## Tests

Run the production chunking and retrieval tests from the project root:

```powershell
.\backend\.venv\Scripts\python.exe -m unittest discover -s backend\tests -p "test*.py"
```

The tests mock ChromaDB retrieval and writes; they do not call Gemini or mutate
the persistent ChromaDB collection.
