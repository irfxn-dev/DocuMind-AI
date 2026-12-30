# DocuMind AI — Deployment Guide

> Documented 2026-12-30 from the verified workspace state. No container, CI, reverse-proxy, or cloud deployment artifacts exist in the workspace. Commands below are operator procedures for local or self-hosted use; they were not executed as a deployment during this audit. No paid external API or model download was performed during verification.

## 1. Supported topology

Current verified topology (local/trusted workstation):

```text
Browser
  ├─ Frontend: Vite dev server (5173) or static production build served by a static server
  └─ API calls → FastAPI/Uvicorn (default 127.0.0.1:8000, CORS allows http://localhost:5173 and http://127.0.0.1:5173)
                    ├─ ChromaDB persistent directory: backend/chroma_db
                    ├─ SentenceTransformer all-MiniLM-L6-v2 (local cache)
                    └─ Ollama on http://localhost:11434 (default local model qwen3:1.7b)
                       or optional Google Gemini API (requires GEMINI_API_KEY)
```

There is no hosted service, container image, or cloud manifest in this project. Bind FastAPI and Ollama to loopback unless the deployment adds authentication and network protections (the API is unauthenticated by default).

## 2. Prerequisites

| Requirement | Notes |
| --- | --- |
| Python | Verified on Python 3.13.11. Create a project virtual environment. |
| Node.js / npm | Verified with Node v24.20.0 and npm 11.19.0. |
| Ollama | For local mode: an already running Ollama server (verified with 0.40.26) and a local model such as `qwen3:1.7b`. If the model is not installed, an operator can install/pull it with Ollama separately; this audit did not download models. |
| Embedding model | `all-MiniLM-L6-v2` must be available in the local Hugging Face cache or downloadable by the operator in a prepared environment. Automated verification ran fully offline with `HF_HUB_OFFLINE=1`. |
| Optional Gemini | Only if `LLM_PROVIDER=gemini`; requires a secret `GEMINI_API_KEY`. Not live-tested in this audit. |

## 3. Environment configuration

Backend settings are read from environment variables and `backend/.env` at import/startup. Never commit `backend/.env`; use `.env.example` as the template. The existing `.env` was not read or modified during the audit.

| Variable | Default | Purpose / notes |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` in code (`ollama` intended for local-only use) | Provider selection; supported values `ollama` and `gemini`. Set `ollama` explicitly for local mode. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama base URL. |
| `OLLAMA_MODEL` | `qwen3:1.7b` | Local model name. |
| `OLLAMA_READ_TIMEOUT` | `600` seconds | Full-response timeout for non-streaming Ollama calls. |
| `OLLAMA_THINK` | disabled by default | Enables/disables Ollama thinking mode. |
| `GEMINI_API_KEY` | empty | Required only for Gemini; keep secret. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name; matches `.env.example` and the `gemini_service.py` default. Not live-tested here. |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated exact allowed origins. Do not use `*` with `allow_credentials=True`. |
| `MAX_UPLOAD_BYTES` | `26214400` (25 MiB) | Hard upload byte cap, enforced before PDF extraction. |
| `CHUNK_SIZE` | `1000` | Page-local chunk size in characters. |
| `CHUNK_OVERLAP` | `200` | Overlap per page; must be non-negative and less than chunk size. |
| `CANDIDATE_K` | `10` | RRF candidates considered for page-diverse selection. |
| `FINAL_TOP_K` | `5` | Default final retrieval count (1–10). |
| `PAGE_DIVERSITY_ENABLED` | `true` | Enables page-diverse selection. |
| `MAX_CHUNKS_PER_PAGE` | `1` | Page cap before relaxation. |
| `DEBUG` | `false` in `.env.example` | Present in `.env.example` only; no backend code references `DEBUG`. Do not rely on it to change behavior. |

Frontend build-time variable:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Backend origin baked into the built frontend; trailing slashes trimmed. Set it before `npm run build` (or in the Vite dev environment). |

Invalid integer/boolean configuration raises at startup by design (`services/settings.py`).

## 4. Local deployment procedure

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Configure .env based on .env.example; for local-only use set LLM_PROVIDER=ollama
uvicorn main:app --host 127.0.0.1 --port 8000
```

The `requirements.txt` packages are currently unpinned (no lock/constraints file). For reproducible deployments, pin versions in an approved change using a verified constraints file.

Do not run the backend in a way that exposes port 8000 to untrusted networks without authentication, TLS, rate limiting, log redaction, and retention controls.

### Frontend (development)

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

### Frontend (production static build, local preview)

```powershell
cd frontend
$env:VITE_API_BASE_URL = "http://127.0.0.1:8000"
npm ci
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

`vite preview` is a local preview server, not a hardened public production server. For self-hosted production, serve `frontend/dist/` from a maintained static server/reverse proxy and set CORS to that exact origin.

### Ollama (local provider)

- Keep Ollama bound to loopback.
- Confirm model availability: `ollama list` (read-only) and `Invoke-RestMethod http://127.0.0.1:11434/api/tags`.
- If the chosen model is missing, install/pull it separately according to organizational policy; this project does not bundle models.

## 5. Deployment topology guidance

### Local workstation / trusted single user (verified posture)

- Suitable with caveats: bind backend/frontend/Ollama to `127.0.0.1`.
- Protect `backend/chroma_db`, root `chroma_db`, `backend/chroma_db_backups`, `.env`, and OS temp files via filesystem permissions and backups.
- Use `LLM_PROVIDER=ollama` to avoid sending document excerpts to a third party.
- Note that uploaded documents persist in ChromaDB and there is no delete/retention endpoint.

### Private network / team use (requires additional work before exposure)

Needed controls, none of which are currently implemented in source (source changes require explicit approval):

1. Authentication/authorization and per-document ownership; API gateway or reverse proxy with auth.
2. TLS termination and HTTPS-only access.
3. Rate limits, request quotas, upload throttling, concurrency bounds for Ollama.
4. Restrict CORS to exact production origins; avoid wildcard with credentials.
5. Redact GET query strings from access logs or migrate `/ask` and `/search` to POST bodies (breaking API change).
6. Document retention/deletion process and encrypted storage as required.
7. Pin Python dependencies and run vulnerability scans in CI.
8. Structured, redacted logging and readiness checks covering ChromaDB and the LLM provider.
9. Container/process isolation and resource limits for untrusted PDF parsing.
10. Frontend code splitting/review of the 733.50 kB main JS chunk if startup performance matters.

### Public internet

**Not approved.** The unauthenticated, unthrottled upload and generation endpoints, GET query-string exposure, and persistent document storage without delete/retention controls are release blockers.

## 6. Persistence, backup, and migration

- Persistent store: `backend/chroma_db` (collection `document_chunks`, 384-dim embeddings from `all-MiniLM-L6-v2`).
- Root `chroma_db/` and `backend/chroma_db_backups/` also exist in the workspace; never treat them as disposable or serve them as static content.
- No automatic startup reindexing, no delete endpoint, no update endpoint. Each upload gets a new UUID.
- To migrate a document to new chunk settings safely: back up `backend/chroma_db` first; re-upload the original PDF to get a new document ID; verify chunk count/metadata and `/search`; switch client references; only then delete old chunks by exact `document_id` (never delete the collection or use an unfiltered delete). Detailed steps are in `backend/README.md`.
- Backups of ChromaDB contain document text and embeddings and must be protected as sensitive data.

## 7. Verification after deployment

Use the checks in `TESTING.md` as a baseline. For a running instance:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/health"
# Expected: status = healthy
```

`/health` is a liveness check only; it does not prove ChromaDB or the LLM provider is usable. A real smoke test is: upload a text PDF via the UI or `/upload-pdf`, ask an answerable question, confirm citations/`source_pages`, ask an unanswerable question, and confirm exact abstention `The provided context is insufficient to answer this.`

## 8. Operations and troubleshooting

| Symptom | Likely cause | Action |
| --- | --- | --- |
| `/ask` returns 503 | Ollama not reachable | Start Ollama; verify `OLLAMA_BASE_URL`; retry. |
| `/ask` returns 504 | Model loading/generation exceeded timeout | Allow more time or increase `OLLAMA_READ_TIMEOUT`; browser timeout is 610 s. |
| `/ask` returns 502 | Provider error / missing configuration | Check backend logs and provider settings; do not expose secrets. |
| `/ask` returns 404 | `document_id` has no indexed chunks | Re-upload; use the returned `document_id`. |
| `/upload-pdf` returns 413 | File exceeds `MAX_UPLOAD_BYTES` | Reduce file size or adjust cap explicitly. |
| `/upload-pdf` returns 422 | Scanned/image-only or no chunkable text | Use a text-based PDF. |
| Exact abstention with `rejected_generation: true` | Grounding validation rejected the generation | Expected fail-closed behavior; inspect diagnostics, not a bypass. H2-style cross-page budget/mass prompt is a known `qwen3:1.7b` limitation. |
| Browser CORS error | Frontend origin not in `CORS_ORIGINS` | Add the exact origin; restart backend. |

No auto-scaling, queue, or orchestration is implemented. Multiple concurrent `/ask` calls can saturate local CPU/GPU.
