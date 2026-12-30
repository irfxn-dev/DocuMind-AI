# DocuMind AI — Architecture

> Scope: verified architecture of the current workspace as of 2026-12-30. This document describes existing behavior only; it does not propose or claim source changes.

## 1. System context

DocuMind AI is a local-first RAG application that answers questions about one uploaded PDF at a time, with page-level citations and deterministic grounding checks. The browser never talks to the LLM directly. FastAPI receives the upload and questions, retrieves evidence from a persistent ChromaDB collection, constructs a bounded page-labelled context, calls the configured LLM provider, and validates the generated answer before returning it.

### Mermaid architecture diagram

```mermaid
flowchart LR
  subgraph Browser["Browser"]
    UI["React 19 + TypeScript UI"]
    Markdown["react-markdown + remark-math + KaTeX"]
    Session["localStorage active document"]
  end

  subgraph API["FastAPI backend"]
    Upload["POST /upload-pdf"]
    Search["GET /search"]
    Ask["GET /ask"]
    Health["GET /health"]
    PDF["PyMuPDF extraction + layout notes"]
    Chunk["RecursiveCharacterTextSplitter"]
    Context["Grounded context builder"]
    Retrieve["Hybrid retrieval: BM25 + semantic + RRF + page diversity"]
    Validate["Deterministic validation"]
    Claims["Claim extraction + local/judge verification"]
  end

  subgraph Storage["Local storage"]
    Chroma["ChromaDB: backend/chroma_db"]
    Embed["SentenceTransformer all-MiniLM-L6-v2"]
  end

  subgraph LLM["LLM provider"]
    Provider["llm_provider selection"]
    Ollama["Ollama /api/generate"]
    Gemini["Google Gemini API"]
  end

  UI --> Markdown
  UI --> Session
  UI -->|"multipart PDF"| Upload
  UI -->|"question + document_id"| Ask
  UI -->|"health poll"| Health
  Upload --> PDF --> Chunk --> Embed --> Chroma
  Search --> Retrieve
  Ask --> Retrieve --> Context --> Provider
  Provider --> Ollama
  Provider --> Gemini
  Ask --> Validate --> Claims --> UI
  Retrieve --> Chroma
  Chroma --> Embed
```

## 2. Frontend architecture

Directory: `frontend/`

- `src/main.tsx` mounts `<App />` with `React.StrictMode` and imports KaTeX CSS.
- `src/App.tsx` owns the active document state, restores it from `localStorage`, polls `GET /health` on load and every 30 seconds, and keys `ChatPanel` by `document_id` so a new upload starts a fresh chat session.
- `src/components/Header.tsx` displays the brand and the backend status (`Checking backend...`, `Backend online`, `Backend offline`).
- `src/components/UploadPanel.tsx` validates the selected file loosely on the client (`application/pdf` MIME **or** `.pdf` suffix), posts multipart form data, shows upload progress/success/error, and displays the active filename.
- `src/components/ChatPanel.tsx` uploads a question via `GET /ask`, appends user and assistant messages, blocks duplicate submits while loading, ignores late responses after a document switch, shows `Insufficient evidence` plus any `abstention_reason`, renders source pages, and displays Markdown/GFM/KaTeX answers with `react-markdown`, `remark-gfm`, `remark-math`, and `rehype-katex`. Raw HTML plugins (`rehype-raw`) are not enabled.
- `src/services/api.ts` uses Axios with a `610_000 ms` timeout (slightly above the backend's default 600 s Ollama read timeout). `VITE_API_BASE_URL` overrides the default `http://127.0.0.1:8000`.
- `src/utils/documentSession.ts` validates and persists only `{ documentId, fileName }` under `documind.activeDocument.v1`; corrupt or incomplete storage is removed without restoring an older upload.
- `src/App.css` and `src/index.css` define the responsive layout, focus styles, and reduced-motion handling. The only breakpoints are `max-width: 760px` and `max-width: 420px`.
- `e2e/` contains the controlled mock backend and Playwright specs. `tests/documentSession.test.mjs` covers session-storage unit behavior.

## 3. Backend architecture

Directory: `backend/`

- `main.py` initializes FastAPI (`title="AI Document Assistant"`, version `1.0.0`), configures CORS, and exposes `GET /`, `POST /upload-pdf`, `GET /search`, `GET /ask`, and `GET /health`.
- `services/settings.py` defines frozen runtime settings, environment parsing, `SHARED_SYSTEM_INSTRUCTION`, and `INSUFFICIENT_EVIDENCE_MESSAGE`.
- `services/pdf_service.py` extracts text page by page using PyMuPDF's content-stream block order, annotates raised/lowered spans as `^{...}`/`_{...}`, joins hyphenated wraps, and emits layout notes when short isolated math fragments may represent stacked equations.
- `services/chunk_service.py` splits each page independently with `RecursiveCharacterTextSplitter` (default `chunk_size=1000`, `chunk_overlap=200`) and assigns per-page chunk indexes and extraction notes.
- `services/vector_service.py` creates a persistent ChromaDB client at `backend/chroma_db` and the `document_chunks` collection with the `all-MiniLM-L6-v2` SentenceTransformer embedding function. It creates a new UUID `document_id` per upload, stores chunks and metadata, optionally verifies persisted counts/metadata, and best-effort deletes a newly written document if storage verification fails.
- `services/retrieval_service.py` implements document-filtered hybrid retrieval and evidence-sufficiency gating.
- `services/answer_context.py` expands retrieved pages, removes chunk overlap, preserves page labels, and enforces the 10,000-character default context budget.
- `services/llm_provider.py` selects `ollama` or `gemini` and routes answer/judge calls plus safe error diagnostics. `services/groq_service.py` is a deprecated no-op compatibility stub.
- `services/ollama_service.py` builds the answer and judge payloads, enforces finite timeouts, strips ` thinking` blocks, and defaults to `qwen3:1.7b`, `temperature=0.0`, `num_ctx=8192`, `num_predict=600`, with thinking disabled unless configured.
- `services/gemini_service.py` provides the optional Gemini answer and JSON-judge paths. It is not exercised by the local Ollama verification or automated mocked tests.
- `services/answer_validation.py` performs deterministic lexical checks.
- `services/claim_verification.py` extracts claims and verifies each against same-document evidence, first locally and then with at most one batched, schema-validated judge request for ambiguous claims.

## 4. Upload and indexing flow

1. `POST /upload-pdf` checks the filename suffix `.pdf`.
2. The request body is read in 1 MiB chunks into a bounded `bytearray`; exceeding `MAX_UPLOAD_BYTES` (default 25 MiB) returns HTTP 413 before extraction.
3. Empty uploads return HTTP 400.
4. Bytes are written to a temporary `.pdf` file; the file is always deleted best-effort in `finally`.
5. `extract_text_from_pdf` runs in FastAPI's threadpool. Invalid/unreadable PDFs return HTTP 400; non-empty pages without extractable text return HTTP 422.
6. `split_text_into_chunks` runs in the threadpool; missing/invalid chunk records or page numbers return HTTP 422.
7. `store_chunks` runs in the threadpool, assigns a UUID, embeds and stores chunks, and verifies stored IDs/metadata when `verify_storage=True`. Indexing failures return HTTP 500 and a failed insert is removed by document ID.
8. The response reports filename, page counts, empty pages, chunk count, `document_id`, and per-page extraction notes. The original PDF is not retained as a file.

## 5. Retrieval and ranking

`search_documents(question, document_id, top_k)` is always scoped to one `document_id`:

1. Read matching chunks from Chroma (`where={"document_id": ...}`) and re-check metadata in Python as defense in depth.
2. Expand the query only for recognized attention-related wording (concept-level expansion; comparison questions are handled separately).
3. Tokenize the document with the service's stopword-aware tokenizer and score with `BM25Okapi`; keep positive BM25 scores.
4. Run semantic search with `n_results = min(chunk_count, max(final_top_k * 4, 10))`, also filtered by `document_id`; distances are lower-is-better.
5. Fuse BM25 and semantic ranks with Reciprocal Rank Fusion: `sum(1 / (60 + rank))` over each ranking list.
6. Apply targeted filtering for non-broad questions, then page-diverse selection (`max_chunks_per_page=1` by default, relaxing the cap only after all eligible pages are exhausted).
7. For broad whole-document/summary questions, use representative section sampling instead of page-diverse top chunks.
8. Return ranked candidates with `rrf_rank`, `rrf_score`, `bm25_score`, `distance`, `selected_rank`, `candidate_pool_size`, `page_diversity_relaxed`, and related diagnostics.

`top_k` is clamped to 1–10. `has_sufficient_evidence` short-circuits clearly unrelated retrieval before generation using content-term coverage plus semantic distance thresholds; it is a conservative heuristic, not entailment.

## 6. Context construction

`answer_context.build_grounded_context` receives the selected chunks and:

- preserves retrieval-priority page order (the most relevant page appears first);
- loads all chunks for the selected pages from the same document;
- expands the highest-ranked page in full, includes a prefix of the immediately following page for cross-page continuation, and uses retrieved chunks for other pages (representative-summary questions use a summary-specific expansion and cleanup path);
- merges same-page chunks in chunk order and removes overlap;
- emits explicit `Page N:\n<text>` blocks;
- enforces a `10_000`-character budget; only the first included page is truncated if it alone exceeds the remaining budget, later pages are skipped if they do not fit;
- drops pages with no merged text and returns page entries with optional extraction notes.

`load_document_pages` is the separate same-document loader used by claim verification; it caps evidence at 200,000 characters by default and rejects any record whose metadata `document_id` differs.

## 7. LLM generation and provider boundary

- Provider selection order: explicit argument, `LLM_PROVIDER`, then `gemini` by default. Supported values are `ollama` and `gemini`.
- Ollama answers use the shared system instruction plus `build_answer_prompt(question, context)` and post to `{OLLAMA_BASE_URL}/api/generate` with `stream=false`. The default model is `qwen3:1.7b`; `OLLAMA_THINK=false` by default. The read timeout defaults to 600 s.
- Gemini answers call `google-genai` with the shared system instruction and `temperature=0.2`. The Gemini path has its own user prompt wrapper and was not live-tested in this offline/Ollama verification.
- The judge path requests JSON output; Ollama judge calls use the same `/api/generate` endpoint with `format=json` and `temperature=0`. Ambiguous claim verification is fail-closed if the provider errors, times out, returns empty text, or returns malformed/unvalidated JSON.

## 8. Answer validation and abstention

`/ask` is fail-closed at two layers:

1. **Deterministic validation** (`validate_answer`): page citation availability, missing citations, insufficient-context phrase, unsupported Big-O expressions, math consistency, citation lexical support, numeric literal/unit/date/table support, uncited factual claims, requested-item enumeration, comparison direction/qualifiers, and attribution/invention checks. `/ask` immediately rejects (returns exact abstention with `rejected_generation=true`) when `attribution_warnings`, `invalid_citations`, `missing_citations`, or `numeric_warnings` are present. Other deterministic warnings remain diagnostics and the semantic stage still runs; this is documented in `README.md` and is a defense-in-depth consideration.
2. **Semantic claim verification** (`verify_answer_claims`): extracts claims from Markdown/prose/tables; locally checks numbers/units, entity-attribute context, numeric conflicts, equations, negation, antonyms, qualitative overstatement, and active/passive semantic roles; verifies judge output quotes against same-document evidence; rejects any unsupported, contradicted, or insufficient-evidence claim. Any rejection replaces the answer, sources, and source pages with the exact abstention message `The provided context is insufficient to answer this.` while keeping diagnostics.

Validation is lexical/heuristic plus a constrained judge, not formal semantic entailment. A generated answer that says the document is insufficient is also normalized to the exact abstention message.

## 9. Data model and isolation

- Collection: `document_chunks` in `backend/chroma_db`.
- Per-chunk metadata: `document_id`, `filename`, `page`, `chunk_index`, `chunk_size`, `chunk_overlap`, optional `extraction_notes`.
- Every retrieval, context expansion, document-existence check, and claim-verification page load filters by `document_id`; results are re-checked in Python.
- Uploads always receive a new UUID; there is no document list, delete, or update endpoint.
- The frontend persists only the active document ID/filename in browser `localStorage`; chat history is in memory and is reset on document change/reload.

## 10. Deployment topology assumptions

The current code is a two-process local stack: FastAPI/Uvicorn and Ollama, with the React app served by Vite (development) or a static file server (production build). ChromaDB is local embedded storage, not a separate server. There is no authentication layer, container definition, reverse-proxy configuration, cloud deployment manifest, or CI configuration in the workspace.
