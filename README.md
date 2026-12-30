# DocuMind AI — PDF Document Assistant

DocuMind AI is a full-stack Retrieval-Augmented Generation (RAG) application for querying PDF documents with grounded answers and page-level citations.

## Architecture Overview

- **Backend (`backend/`):** FastAPI + PyMuPDF + LangChain Text Splitters (`chunk_size=1000`, `chunk_overlap=200`) + Sentence Transformers (`all-MiniLM-L6-v2`, 384-dim) + ChromaDB + Hybrid Retrieval (BM25 + Semantic Search + Reciprocal Rank Fusion + Page Diversity Reranking).
- **Dual LLM Providers (`backend/services/llm_provider.py`):**
  - **Google Gemini** (`gemini_service.py`)
  - **Ollama (local)** (`ollama_service.py`, e.g., `qwen3:1.7b` at `http://localhost:11434`)
- **Answer Grounding (`backend/services/answer_validation.py`, `backend/services/claim_verification.py`):**
  - `answer_validation.py` performs deterministic, model-free lexical checks (citations, numeric literals/units/percentages/ordinals, tables, math notation, comparisons, attribution, qualifiers).
  - `claim_verification.py` performs per-claim verification after deterministic validation passes: claim extraction, local deterministic checks, and an optional schema-validated semantic judge for ambiguous claims.
- **Frontend (`frontend/`):** React 19 + TypeScript + Vite + Axios + Lucide React.
- **Evaluation (`backend/evaluation/`):** Retrieval evaluation, deterministic citation validation (`answer_evaluation_v2.py`), and LLM-as-a-Judge (`llm_judge.py`, `run_answer_quality_evaluation.py`, `run_judge_only_evaluation.py`).

## Installation & Setup

### Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

### Frontend
```powershell
cd frontend
npm ci
npm run dev
```

## Environment Variables (`backend/.env`)

Configure `backend/.env` based on `backend/.env.example` (never commit `.env`):

- `LLM_PROVIDER`: `gemini` (code default) or `ollama` (set in `backend/.env.example` for local-only use)
- `GEMINI_API_KEY`: Required when `LLM_PROVIDER=gemini`
- `GEMINI_MODEL`: Gemini model name (default `gemini-2.5-flash`, matching `.env.example`)
- `OLLAMA_BASE_URL`: Local Ollama URL (default `http://localhost:11434`)
- `OLLAMA_MODEL`: Local Ollama model (default `qwen3:1.7b`)
- `OLLAMA_READ_TIMEOUT`: Full-response timeout in seconds for local Ollama generation (default `600`). Because `/api/generate` is non-streaming, this timeout covers model loading, prompt evaluation, and token generation. Increase it for slower CPU-only machines.
- `CORS_ORIGINS`: Comma-separated allowed browser origins (default `http://localhost:5173,http://127.0.0.1:5173`, which covers Vite on either local hostname).
- `MAX_UPLOAD_BYTES`: Maximum accepted PDF upload size in bytes (default `26214400`, i.e. 25 MiB). Larger uploads are rejected with HTTP `413` before extraction, chunking, or indexing.

Frontend configuration (`frontend/.env` or process environment at build time):

- `VITE_API_BASE_URL`: Backend origin used by the built app (default `http://127.0.0.1:8000`).

## API Endpoints

- `GET /` — Service status message
- `GET /health` — Health check (`{"status": "healthy"}`)
- `POST /upload-pdf` — Upload a PDF, extract text, chunk, embed, and store in ChromaDB (`400`/`413`/`422` on invalid, oversized, empty, or unreadable PDFs). Extraction, chunking, and storage run off the async event loop so other requests such as `/health` stay responsive during uploads.
- `GET /search?question=...&document_id=...&top_k=5` — Hybrid retrieval search
- `GET /ask?question=...&document_id=...` — Retrieve evidence, generate a cited answer, run deterministic checks (`answer_validation`), then per-claim semantic verification (`claim_verification`). If verification rejects a claim (or the judge fails/returns malformed output), `/ask` fails closed with HTTP 200 and the exact abstention `"The provided context is insufficient to answer this."` (`404` if no chunks; `503`/`504`/`502` on generation provider errors).

## Answer Grounding & Verification

Grounding uses two distinct layers; neither is a formal proof of entailment.

### 1. Deterministic validation (`backend/services/answer_validation.py`)

`validate_answer()` is model-free and lexical. It checks page availability, citation presence, numeric literals, comparisons, attribution, qualifiers, and math notation. `validate_answer()` itself reports `semantic_validation_performed: false`; `/ask` sets that flag to `true` after running `verify_answer_claims()`.

Numeric checks canonicalize signed values, decimals (trailing zeros such as `2.50` and `2.5`), scientific notation (`2.5e-3` and `0.0025`), percentages/percent words (`90%`, `90.0%`, `90 percent`, `90 percentage`), attached/spaced units (`6ms`, `3.5 mm`, `20GB`), multipliers (`3x`), ordinals (`6th`, with date-ordinal equivalence such as `January 6th, 2024`, `6th January 2024`, and `6 January 2024`), and table rows (Markdown tables and borderless pipe rows such as `Model | Layers`). Formula notation is masked so numbers inside formulas are not treated as factual measurements. Math checks preserve operators, parentheses, exponents, subscripts, and relations; only notation-equivalent forms (for example `O(n² · d)` and `O(n^2 \cdot d)`) are unified.

### 2. Semantic claim verification (`backend/services/claim_verification.py`)

Claim extraction covers Markdown headings, tables, fenced code blocks (factual comments/prose are checked; syntactic code is skipped), inline code, colon-terminated factual lead-ins, lists, and multi-claim sentences.

For each claim, local deterministic checks cover numbers/units and entity-attribute context, same-sentence and cross-sentence numeric conflicts, tables, math expressions, negation, antonym substitutions, qualitative overstatement, and lightweight subject/object/voice roles (active vs passive equivalence, including `get`-passive; reversed roles are rejected). Numeric entity/attribute binding compares the claim's own context against the evidence span using an overlap coefficient relative to the smaller context, so a claim clause that adds a legitimate paraphrase (for example `will lift off on 14 March 2025` against `scheduled to launch on 14 March 2025`) still binds to the matching evidence context instead of failing Jaccard comparison. A small canonicalization table normalizes common equivalent wording (`lift off`/`liftoff` → `launch`, `budget`/`funding`/`fund`/`expenditure`/`allocation`) before substantive-term coverage checks; substituted terms such as `images` vs `audio and video` remain rejected.

If a claim is ambiguous after local checks and `allow_llm=True`, at most one batched judge call is made. Judge output is schema-validated and the judge's `SUPPORTED` label is never trusted alone: the returned quote must be grounded in the supplied document pages and pass the same numeric/negation/antonym/qualifier/math/role and substantive-term coverage checks. Ambiguous role structures fail closed when roles cannot be established.

Descriptive wording around a math claim may come from a page that contains that same expression, or from a same-document page that names a formula or equation without stating a different expression. Prose attached to a different formula cannot describe the claim. Embedding fallback is narrow: only a judge-`SUPPORTED` quote with **zero** canonical content-token overlap with the claim may rely on cosine similarity (conservative threshold `0.62`) via the supplied/default embedder. Quotes with partial lexical overlap are never accepted on similarity alone, and missing embeddings fail closed. Claims with no valid support are rejected as `UNSUPPORTED`, `CONTRADICTED`, or `INSUFFICIENT_EVIDENCE`; any rejection rejects the generation.

## Testing

### Canonical Test Execution Directory

Run all backend and evaluation suites from the **project root**, not from
`backend/` or `backend/evaluation/`. From that directory, `backend.evaluation.*`,
`evaluation.*`, and `services.*` imports resolve consistently. Test modules
also bootstrap the backend directory onto `sys.path`, so standalone test
scripts and `python -m unittest discover -s evaluation` from `backend/` work
as well.

### Offline Backend & Evaluation Suites
```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHON_DOTENV_DISABLED='1'
$env:HF_HUB_OFFLINE='1'
.\backend\.venv\Scripts\python.exe -m pytest backend\tests\test_semantic_claim_verification.py -q -p no:cacheprovider
.\backend\.venv\Scripts\python.exe -m pytest backend\tests\test_answer_grounding.py backend\tests\test_numeric_and_citation_precision.py -q -p no:cacheprovider
```

For the full backend and evaluation suite, use the isolated temporary ChromaDB procedure in `TESTING.md`; do not run it against the workspace `backend/chroma_db`.

All semantic verification tests mock `generate_judge_response` and explicit fake embedding functions; no live Gemini, Ollama, or external embedding calls are made by the automated suite.

### Frontend Lint, Build, Unit Checks & E2E
```powershell
cd frontend
npm run lint
npm run build
npm run test:node
npm run test:e2e
```

`npm run test:e2e` runs Playwright against a deterministic controlled-provider mock backend (`frontend/e2e/mock-backend.mjs` on `127.0.0.1:8010`) and a production frontend build served by `vite preview` on `127.0.0.1:4173`. It tests the browser flow, including PDF upload, Q&A, citations, Markdown tables, KaTeX math, abstention rendering, document isolation, provider/upload error handling, loading state, backend-health status, and responsive layout at desktop/tablet/mobile widths. It does **not** call Gemini, Ollama, external embeddings, the real workspace backend, or the real ChromaDB. Traces are written under `frontend/test-results/` and the HTML report under `frontend/playwright-report/` (both gitignored).

## Known Limitations

- Grounding checks are deterministic lexical/heuristic checks plus a schema-validated semantic judge; they are not formal semantic entailment and do not certify production correctness. Some valid paraphrases may still be rejected conservatively, and coverage of contradictions relies on finite negation/antonym/qualifier dictionaries, lightweight role parsing, and judge quality. The `lift off`/`launch` and budget synonym normalizations are deliberately narrow and do not solve paraphrase coverage in general.
- `GET /ask` and `GET /search` pass the question and document ID as query parameters (existing API contract), so those values can appear in browser history, proxy logs, and server access logs. Use TLS and avoid logging query strings in deployments where question privacy matters; a POST body endpoint would be a breaking API change.
- Deterministic `enumeration_warnings`, `comparison_warnings`, `qualifier_warnings`, `math_warnings`, `citation_warnings`, and `uncited_claim_warnings` are returned as diagnostics and do not by themselves short-circuit `/ask`; the semantic claim-verification stage still runs on the generated answer. Attribution, invalid-citation, missing-citation, and numeric warnings are hard fail-closed rejections.
- The frontend uses system/local font fallbacks instead of loading Google Fonts at runtime, so typography varies by operating system and no external font request is required.
- Lightweight role extraction covers common active/passive clauses and fails closed when roles are ambiguous; complex multi-clause or nominalized sentences may be rejected as `INSUFFICIENT_EVIDENCE`.
- Math normalization handles common Unicode/LaTeX/ASCII notation and operator preservation, but it is not a computer-algebra system and does not prove general algebraic equivalence.
- The semantic judge only runs for ambiguous claims after deterministic checks; if another claim is already rejected deterministically or `allow_llm=False`, ambiguous claims skip the judge and fail closed.
- Similarity-only quote fallback is used only for genuine zero-overlap judge quotes and requires available embeddings; missing embeddings fail closed. When the judge is enabled, the local evidence-ranking step may also call the embedder for ambiguous claims (deterministically supported or rejected claims, and calls with `allow_llm=False`, do not invoke embeddings).
- Live Gemini/Ollama and external embedding verification tests were **not** performed as part of the automated test run. Automated tests use mocks/fakes only.
- Local `qwen3:1.7b` inference on CPU/iGPU takes ~23–42s per question and is too small for strict nested JSON self-judging.


## Verification Results (2026-12-30)

Fresh results from the release verification pass:

| Validation | Result |
|---|---:|
| Offline backend + evaluation tests (isolated ChromaDB) | 382 passed, 6 skipped, 406 subtests passed |
| Python syntax checks | 57 files passed |
| Controlled Playwright tests | 10/10 passed |
| Frontend lint / Node tests / production build | passed / 5 of 5 / passed (733.50 kB JS chunk warning) |
| Live local Ollama regression suite (historical, not rerun) | 16/17 passed; H2 fails closed |
| Real-stack browser E2E (historical, not rerun) | 22/22 checks passed |

The 6 skipped backend tests require seeded real-document fixtures that were not present in the isolated test ChromaDB. Live Gemini, live LLM-judge evaluation, live Ollama, and real-stack browser E2E were not rerun in this release pass; see `TESTING.md` for details.

**Overall QA assessment: PARTIAL PASS.**

These results do not establish complete semantic correctness or production readiness.

## Known Numeric-Grounding Limitation

The H2/Helios evaluation exposed an unresolved cross-page citation issue:

- Budget: $9,100 — Page 1.
- Dry mass: 640 kg — Page 2.
- The model can return the dry-mass value with an incorrect Page 1 citation.

The numeric grounding validator rejects this unsupported citation and returns the exact abstention response:

`The provided context is insufficient to answer this.`

This is fail-closed behavior, but the correct answer is not recovered. The issue remains unresolved.

## License

MIT License. See [LICENSE](LICENSE).





