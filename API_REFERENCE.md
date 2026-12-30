# DocuMind AI — API Reference

> Verified against `backend/main.py` on 2026-12-30. The application title is `AI Document Assistant`, API version `1.0.0`. Base URL for local development: `http://127.0.0.1:8000`. All responses are JSON. There is no authentication in the current implementation.

FastAPI's default OpenAPI tooling remains available at `/docs`, `/redoc`, and `/openapi.json` because the application does not disable it.

## Common status codes

| Status | Meaning |
| --- | --- |
| `200` | Request processed. `/ask` may still return an abstention with `insufficient_evidence: true`. |
| `400` | Validation error (empty fields, wrong extension, empty file, unreadable/corrupt PDF). |
| `404` | `/ask` when retrieval returned no chunks and the `document_id` does not exist. |
| `413` | Upload exceeds `MAX_UPLOAD_BYTES` (default `26214400` bytes / 25 MiB). |
| `422` | FastAPI query/body validation error, or `POST /upload-pdf` when the PDF has no readable pages or no extractable text (e.g. scanned/image-only PDF), chunk validation fails, or stored chunk count does not match. |
| `500` | PDF was parsed but indexing into ChromaDB failed or returned an invalid storage result. |
| `502` | Configured LLM provider failed for a non-timeout, non-unavailable reason. |
| `503` | Local Ollama server unavailable. |
| `504` | Configured LLM provider timed out. |

Error responses use FastAPI's standard `{"detail": "..."}` shape. Details are generic and do not include stack traces.

---

## `GET /`

Service banner.

**Response `200`**

```json
{ "message": "AI Document Assistant API is running!" }
```

---

## `GET /health`

Liveness check only; it does not check ChromaDB or the LLM provider.

**Response `200`**

```json
{ "status": "healthy" }
```

The frontend polls this endpoint on load and every 30 seconds to show `Backend online` / `Backend offline`.

---

## `POST /upload-pdf`

Upload, parse, chunk, embed, and store one PDF. The upload is scoped to a new UUID `document_id`; the original PDF bytes are written only to an OS temporary file and deleted in a `finally` block.

**Request**

- `Content-Type: multipart/form-data`
- Field `file`: the PDF file (required).

**Behavior and limits**

1. Filename must end with `.pdf` (case-insensitive); otherwise `400 {"detail": "Only PDF files are allowed"}`. This check happens before reading the body.
2. The body is read in 1 MiB chunks and rejected with `413` as soon as it exceeds `MAX_UPLOAD_BYTES`, before extraction.
3. Empty upload → `400 {"detail": "Uploaded file is empty"}`.
4. PyMuPDF extraction, chunk splitting, and storage run in the threadpool so the event loop is not blocked.
5. Corrupt/encrypted/unreadable PDF → `400` with a generic message.
6. No readable pages → `422`; readable pages exist but no extractable text (scanned/image-only) → `422`.
7. Chunk records are validated (non-empty text, integer page in `1..total_pages`, dict shape).
8. `store_chunks(..., verify_storage=True)` is called; storage count/metadata is verified. Indexing errors → `500` and the newly written document is removed on a best-effort basis.

**Response `200`**

```json
{
  "filename": "orion_report.pdf",
  "total_pages": 3,
  "extracted_pages": 3,
  "empty_pages": [],
  "total_chunks": 3,
  "document_id": "00000000-0000-0000-0000-000000000000",
  "extraction_notes": {},
  "message": "PDF processed and indexed successfully"
}
```

| Field | Type | Notes |
| --- | --- | --- |
| `filename` | string | Client-supplied filename, stored as metadata and echoed back. |
| `total_pages` | integer | Pages reported by the parser, including empty ones. |
| `extracted_pages` | integer | Pages with non-whitespace extracted text. |
| `empty_pages` | integer[] | Sorted page numbers with no extractable text. |
| `total_chunks` | integer | Verified stored chunk count for the new document. |
| `document_id` | UUID string | New ID used for `/search`, `/ask`, and frontend session storage. |
| `extraction_notes` | object | Map of page number (string) to list of layout notes; only pages with notes are present. |
| `message` | string | Fixed success text. |

**Example (PowerShell)**

```powershell
curl.exe -X POST http://127.0.0.1:8000/upload-pdf -F "file=@report.pdf"
```

---

## `GET /search`

Document-scoped hybrid retrieval (BM25 + semantic search + Reciprocal Rank Fusion + optional page diversity; broad whole-document questions use representative section sampling). Does not call an LLM.

**Query parameters**

| Name | Required | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `question` | yes | string | — | Non-empty after trimming; otherwise `400 {"detail": "question must not be empty"}`. |
| `document_id` | yes | string | — | Non-empty after trimming; otherwise `400 {"detail": "document_id must not be empty"}`. Unknown IDs return an empty `results` list, not `404`. |
| `top_k` | no | integer | `FINAL_TOP_K` (default `5`) | Clamped inside retrieval to `1..10`. Non-integer values produce FastAPI `422`. |

**Response `200`**

```json
{
  "question": "When is Project Orion scheduled to launch?",
  "results": [
    {
      "document_id": "...",
      "filename": "orion_report.pdf",
      "page": 1,
      "chunk_index": 0,
      "text": "...",
      "rrf_score": 0.032,
      "rrf_rank": 1,
      "selected_rank": 1,
      "candidate_pool_size": 10,
      "page_diversity_relaxed": false,
      "chunking_config": { "chunk_size": 1000, "chunk_overlap": 200 }
    }
  ]
}
```

Result objects include retrieval diagnostics; exact keys depend on the active retrieval path (for example `bm25_score`, `distance`, `semantic_distance`, and `retrieval_mode` may be present). `results` is `[]` when no chunks match the document or the query tokens. Fields and diagnostics are those returned by `services/retrieval_service.py`.

**Example**

```powershell
curl.exe "http://127.0.0.1:8000/search?question=launch%20date&document_id=<DOCUMENT_ID>&top_k=5"
```

---

## `GET /ask`

End-to-end grounded question answering for one document.

**Query parameters**

| Name | Required | Type | Description |
| --- | --- | --- | --- |
| `question` | yes | string | Non-empty after trimming; otherwise `400`. |
| `document_id` | yes | string | Non-empty after trimming; otherwise `400`. |

**Flow**

1. `search_documents(question, document_id, top_k=FINAL_TOP_K)`.
2. If no chunks and document does not exist → `404`.
3. If no chunks but document exists → exact abstention response with `retrieved_chunks: 0`.
4. `has_sufficient_evidence` heuristic gate; clearly unrelated queries return exact abstention without calling the LLM.
5. `build_grounded_context` builds page-labelled context (`Page N:\n...`) within the 10,000-character budget, falling back to the retrieved chunks if the builder returns empty.
6. `generate_answer(question, context)` calls the configured provider (`gemini` default unless `LLM_PROVIDER=ollama`). Provider errors map to `503` (Ollama unavailable), `504` (timeout), or `502` (other).
7. `validate_answer` runs deterministic lexical checks against the evidence pages actually supplied.
8. If `attribution_warnings`, `invalid_citations`, `missing_citations`, or `numeric_warnings` are non-empty, or the answer claims insufficient context, the answer/sources are replaced with the exact abstention and `rejected_generation: true` plus `abstention_reason`.
9. Otherwise `verify_answer_claims` runs local checks and, when ambiguous claims exist and allowed, at most one batched judge call. Any rejected claim replaces the answer/sources with exact abstention and `abstention_reason: "Generated answer failed semantic claim verification."`
10. On success returns the answer, cited source excerpts, `source_pages`, validation diagnostics, and claim-verification details.

The exact abstention string is:

```text
The provided context is insufficient to answer this.
```

**Response `200` — answered**

```json
{
  "question": "When is Project Orion scheduled to launch?",
  "answer": "Project Orion is scheduled to launch on 14 March 2025 (Page 1).",
  "sources": [
    { "page": 1, "excerpt": "..." },
    { "page": 3, "excerpt": "..." }
  ],
  "source_pages": [1, 3],
  "retrieved_chunks": 3,
  "answer_validation": {
    "semantic_validation_performed": true,
    "semantic_validation_method": "local+judge",
    "claim_verification_counts": { "SUPPORTED": 1 },
    "rejected_generation": false
  },
  "claim_verification": { "all_claims_supported": true },
  "insufficient_evidence": false,
  "document_id": "..."
}
```

**Response `200` — grounded abstention / rejected generation**

```json
{
  "question": "What is the approved budget for Project Helios and its dry mass?",
  "answer": "The provided context is insufficient to answer this.",
  "sources": [],
  "source_pages": [],
  "retrieved_chunks": 3,
  "answer_validation": {
    "rejected_generation": true,
    "abstention_reason": "Generated answer failed deterministic grounding validation.",
    "numeric_warnings": [
      "Numeric value '640 kg' in the cited claim is not present on cited Page(s) 1."
    ],
    "semantic_validation_performed": false
  },
  "insufficient_evidence": true,
  "document_id": "..."
}
```

An abstention caused before generation (no chunks, insufficient-evidence gate, or model saying the context is insufficient) also returns `insufficient_evidence: true`, empty `sources`/`source_pages`, and the exact abstention string. `sources` may include `extraction_notes` when the source page had layout notes.

> Exact keys inside `answer_validation` and `claim_verification` vary by which checks ran and which warnings fired; the fields above are the stable contract used by the frontend.

**Example**

```powershell
curl.exe "http://127.0.0.1:8000/ask?question=When%20is%20the%20launch%3F&document_id=<DOCUMENT_ID>"
```

---

## Service boundary notes

- There are no document list, delete, update, or reindex endpoints.
- The API is unauthenticated and document access is scoped only by knowing `document_id`.
- Questions and document IDs travel in GET query strings; avoid placing sensitive questions in URLs and redact query strings from access logs.
- Interactive Ollama generation can take tens of seconds on CPU/iGPU; the frontend Axios timeout is `610000 ms`, slightly above the backend default Ollama read timeout of 600 s.
