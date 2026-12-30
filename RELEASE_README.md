# DocuMind AI — Release README

> Release documentation for DocuMind AI, updated 2026-12-30 for the public GitHub release.

## What is DocuMind AI?

DocuMind AI is a local-first Retrieval-Augmented Generation (RAG) application for asking questions about a PDF document and receiving answers with page citations. It is designed to be conservative: if evidence is insufficient or a generated answer fails deterministic or semantic grounding checks, it returns an explicit abstention rather than an unsupported answer.

## Current verified status

- **Verdict:** PARTIAL PASS — suitable for local/trusted-workstation use with documented limitations; not approved for public internet exposure.
- **Fresh release-pass results:** backend + evaluation suite `382 passed, 6 skipped, 406 subtests passed` in an isolated temporary ChromaDB (`.env` loading suppressed); Python syntax `57` files passed; frontend lint passed, Node unit tests `5/5`, production build passed (`733.50 kB` main JS chunk warning), controlled Playwright `10/10`.
- **Skipped backend tests:** 6 real-document regression tests require seeded real-document fixtures that were not present in the isolated empty ChromaDB.
- **Historical results (not rerun in this release pass):** live local Ollama suite (`qwen3:1.7b`) `16/17` passed, with H2 (Helios budget + dry mass) failing closed with exact abstention and `rejected_generation=true`; real-stack browser E2E `22/22` checks passed. H2 remains a documented model limitation, not fixed.
- **Not performed in verification:** live Gemini/paid API calls, live LLM-judge evaluation, model downloads, or external deployment.

See `TESTING.md` for exact commands and evidence.

## Features

- PDF upload with extension validation, 25 MiB default size cap, empty/corrupt/scanned-PDF rejection, page-level extraction notes, and temporary-file cleanup.
- PyMuPDF text extraction, page-local chunking (`1000`/`200` defaults), `all-MiniLM-L6-v2` embeddings, and local ChromaDB storage (`backend/chroma_db`, collection `document_chunks`).
- Document-scoped hybrid retrieval: BM25 + semantic search + Reciprocal Rank Fusion + page-diversity selection, with targeted retrieval and representative sampling for broad whole-document questions.
- Grounded page-labelled context with overlap removal and a 10,000-character default budget.
- Local Ollama provider (`qwen3:1.7b` default, thinking disabled by default, finite timeout) and optional Google Gemini provider.
- Fail-closed answer validation: deterministic lexical checks (citations, numbers/units/dates/tables, math, comparisons, attribution, enum/qualifier warnings) followed by claim-level local semantic verification and at most one schema-validated judge call for ambiguous claims. Any unsupported/contradicted/insufficient claim or verification failure yields the exact abstention.
- React 19 + TypeScript + Vite frontend with accessible upload/chat UI, Markdown/GFM and KaTeX rendering (no raw HTML), source pages, distinct insufficient-evidence state and rejection reason, document-scoped active session persisted in `localStorage`, backend status polling, and responsive layout.

## Architecture at a glance

```text
React frontend
  │ POST /upload-pdf, GET /ask, GET /health
  ▼
FastAPI backend
  ├─ PyMuPDF → RecursiveCharacterTextSplitter → all-MiniLM-L6-v2 → ChromaDB
  ├─ BM25 + semantic + RRF + page diversity → grounded page context
  ├─ LLM provider: Ollama (local) or Gemini (optional)
  └─ Deterministic validation → semantic claim verification → answer or exact abstention
```

Full details and a Mermaid diagram: `ARCHITECTURE.md`. API contract: `API_REFERENCE.md`.

## Quick start (local)

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Create .env from .env.example; for local-only use set LLM_PROVIDER=ollama
uvicorn main:app --host 127.0.0.1 --port 8000
```

### Frontend

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`, upload a text-based PDF, and ask a question. For a production build pointing at a different backend origin:

```powershell
$env:VITE_API_BASE_URL = "http://127.0.0.1:8000"
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

The backend defaults to `gemini` unless `LLM_PROVIDER=ollama` is set. Always configure `backend/.env` from `.env.example`; never commit `.env`.

## Environment variables

See `DEPLOYMENT.md` for the full table and notes. Key variables:

- Backend: `LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_READ_TIMEOUT`, `OLLAMA_THINK`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `CORS_ORIGINS`, `MAX_UPLOAD_BYTES`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `CANDIDATE_K`, `FINAL_TOP_K`, `PAGE_DIVERSITY_ENABLED`, `MAX_CHUNKS_PER_PAGE`.
- Frontend build-time: `VITE_API_BASE_URL`.
- `DEBUG` appears in `.env.example` but is not read by current backend code.

## API

`GET /`, `GET /health`, `POST /upload-pdf`, `GET /search`, `GET /ask`. Full schemas, status codes, and examples are in `API_REFERENCE.md`.

Exact abstention message: `The provided context is insufficient to answer this.`

## Testing

```powershell
# Backend + evaluation tests: use the isolated temporary ChromaDB procedure in TESTING.md.
# Do not run the full suite against the workspace backend/chroma_db.

# Frontend
cd frontend
npm run lint
npm run test:node
npm run build
npm run test:e2e
```

Do not run tests against the workspace ChromaDB. The verified release pass used an empty temporary ChromaDB outside the workspace and an external pytest plugin that redirected all persistent Chroma clients. See `TESTING.md` for the exact command and results.

## Known limitations

- **H2 Helios budget + dry mass:** `qwen3:1.7b` attributes the Page-2 dry mass (`640 kg`) to Page 1; deterministic numeric validation correctly rejects it and the response is exact abstention. Not fixed. Page-order reversal fixes H2 but breaks H3; prompt additions did not fix it.
- Validation is lexical/heuristic plus a constrained judge, not formal entailment; conservative false abstentions can occur.
- Deterministic warnings other than attribution, invalid citations, missing citations, and numeric warnings do not by themselves short-circuit `/ask`; the semantic verification stage still runs (documented defense-in-depth consideration).
- No authentication/authorization, rate limiting, document deletion/retention, or per-user isolation. Document access is by UUID only.
- `GET /ask` and `GET /search` send question/document ID in query strings.
- Uploads have a byte cap but no page-count limit, extraction timeout, or AV scan.
- Python dependencies in `requirements.txt` are unpinned; Node dependencies have a lockfile.
- ChromaDB and embeddings initialize at import/startup; `/health` checks only FastAPI liveness.
- Error logging uses `print(...)`, not structured/redacted logging.
- Main frontend JS chunk is 733.50 kB minified (226.91 kB gzip) with a Vite chunk-size warning.
- Live Gemini was not verified in this audit.
- Root `.gitignore` excludes `.env`, virtual environments, ChromaDB data, generated artifacts, logs, backups, temporary files, and internal audit reports; review `git status` before future commits.

## Security and deployment

See `DEPLOYMENT.md`. Local/trusted-workstation use is the only endorsed posture without additional source changes; the API is unauthenticated and public internet deployment is not approved.

## Project structure

```text
backend/                 FastAPI app, services, tests, evaluation harness, local ChromaDB
  main.py                API endpoints and orchestration
  services/              settings, PDF, chunking, vectors, retrieval, context, validation, providers
  tests/                 backend test modules
  evaluation/            retrieval/answer evaluation scripts, reports, historical JSONs
  chroma_db/             local persistent ChromaDB (sensitive; do not publish)
frontend/                React 19 + TypeScript + Vite UI
  src/                   components, services/api.ts, utils/documentSession.ts, styles
  tests/                 Node unit tests
  e2e/                   controlled mock backend + Playwright spec
  dist/, test-results/, playwright-report/  generated artifacts (do not commit)
```

## Documentation index

| Document | Purpose |
| --- | --- |
| `README.md` | Project overview, setup, API, verification summary, and known limitations. |
| `RELEASE_README.md` | This release-oriented README. |
| `ARCHITECTURE.md` | System architecture, flows, validation layers, data model. |
| `API_REFERENCE.md` | Endpoint reference and examples. |
| `TESTING.md` | Test environment, isolated execution, exact fresh results. |
| `DEPLOYMENT.md` | Local setup, configuration, deployment guidance, operations. |
| `CHANGELOG.md` | Current-state changelog. |
| `PORTFOLIO.md` | Portfolio presentation and demo guide. |
| `backend/README.md`, `frontend/README.md`, `backend/evaluation/README.md` | Component-specific documentation (preserved). |

## License / ownership

DocuMind AI is released under the MIT License; see `LICENSE` (Copyright (c) 2026 Irfan Mohaideen). The Playwright fixture `frontend/e2e/fixtures/orion-report.pdf` is synthetic test data.
