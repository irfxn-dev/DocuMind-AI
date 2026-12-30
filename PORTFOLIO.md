# DocuMind AI — Portfolio Case Study

> Built from verified workspace behavior and fresh results dated 2026-12-30. This case study does not claim production deployment or that known limitations are resolved.

## Project one-liner

DocuMind AI is a local-first RAG application that lets users upload a PDF, ask questions, and receive page-cited answers protected by a fail-closed two-layer grounding pipeline (deterministic validation plus claim-level semantic verification).

## The problem

Generic LLM chat over documents can produce plausible but unsupported claims, attach the wrong page citation, misstate numbers or formulas, or answer across document boundaries. For document QA to be useful, the system needs to show its evidence and be willing to say "insufficient context" rather than guess.

## What I built

- **Full-stack application:** FastAPI backend and a React 19 + TypeScript + Vite frontend with accessible upload/chat UI, Markdown/GFM tables, KaTeX math, source page display, and responsive layout.
- **Ingestion pipeline:** PyMuPDF page-level extraction with layout notes, page-local recursive chunking (`1000`/`200`), `all-MiniLM-L6-v2` embeddings, and persistent ChromaDB storage with a new UUID per upload, chunk validation, and storage verification/cleanup.
- **Hybrid retrieval:** document-scoped BM25 + semantic search + Reciprocal Rank Fusion + page-diversity selection, plus targeted filtering and representative section sampling for broad whole-document questions.
- **Grounded evidence construction:** page-labelled context expansion with overlap removal and a 10,000-character budget while preserving retrieval priority.
- **Provider abstraction:** local Ollama (`qwen3:1.7b`, deterministic defaults, finite timeouts, thinking disabled by default) and optional Gemini provider with sanitized error mapping (`503`/`504`/`502`).
- **Fail-closed grounding pipeline:** deterministic checks for citations, numeric literals/units/dates/tables, math/equations, Big-O, comparisons, enumeration, and attribution; followed by claim extraction with local semantic checks (numeric/entity binding, negation, antonyms, overstatement, active/passive roles) and at most one schema-validated judge call for ambiguous claims. Any rejected claim returns the exact abstention `The provided context is insufficient to answer this.` with diagnostics.
- **Engineering quality:** automated backend/evaluation tests (mocked providers/embeddings; isolated temporary ChromaDB), frontend lint/unit/build/controlled Playwright E2E, plus previously recorded live local Ollama and real-stack browser verification.

## Verified results (2026-12-30)

| Evidence | Result |
| --- | --- |
| Backend + evaluation pytest in isolated temp Chroma environment (fresh release pass) | 382 passed, 6 skipped, 406 subtests passed (exit 0; skips need seeded real-document fixtures) |
| Frontend lint / Node tests / production build (fresh release pass) | lint exit 0; 5/5 unit tests; build exit 0 (733.50 kB JS chunk warning) |
| Controlled Playwright E2E (mock provider, fresh release pass) | 10/10 passed |
| Live local Ollama regression suite (`qwen3:1.7b`, 17 cases; historical, not rerun) | 16/17 passed; only H2 fails closed |
| Real-stack browser E2E (live backend + Ollama; historical, not rerun) | 22/22 checks passed; zero console/page errors, failed requests, or HTTP ≥400 responses |

## Hard problem and honest limitation: H2

In the Helios fixture, the approved budget is on Page 1 and the dry mass (`640 kg`) is on Page 2. When asked for both, `qwen3:1.7b` generated `640 kg` with a `(Page 1)` citation. Deterministic numeric validation caught that `640 kg` is not on Page 1 and rejected the generation; the API returned exact abstention with `rejected_generation=true` and empty sources.

I investigated controls before leaving it as a documented limitation:
- Raw output confirmed the model attached the Page 2 fact to Page 1.
- Reversing page order fixed H2 but broke H3.
- Prompt/system-instruction additions did not fix H2.
- No source change was made; H2 remains a known small-model limitation with safe failure behavior.

This is a strong portfolio story because it shows both sides of trustworthy AI: catching an unsupported claim and documenting an unresolved model limitation rather than hiding it.

## Engineering trade-offs to discuss

- **Fail closed vs. helpfulness:** conservative lexical/semantic checks can reject valid paraphrases; I prioritized not returning unsupported claims.
- **Local-first privacy vs. capability:** Ollama keeps document excerpts local but `qwen3:1.7b` is small, slower on CPU/iGPU, and weaker at strict structured judging than larger hosted models.
- **Page diversity vs. raw relevance:** capping chunks per page improves evidence coverage but adds reranking complexity and diagnostics; a full chunk-level evaluation harness exists under `backend/evaluation/`.
- **Document-scoped retrieval vs. multi-document QA:** isolation by `document_id` protects against cross-document contamination but limits scope to one document at a time.
- **Security posture:** the current build is a local/trusted-workstation application without auth/rate limiting; making it internet-facing requires gateway/auth, TLS, quotas, logging redaction, dependency pinning, and retention controls.

## What I would do next (not yet implemented)

1. Add approved authentication/authorization, rate limits, TLS/reverse proxy, and log redaction for non-local deployment.
2. Pin Python dependencies and add CI for isolated tests, frontend checks, and controlled Playwright.
3. Keep the publishable evaluation artifact set curated and add CI for isolated tests, frontend checks, and controlled Playwright.
4. Explore a larger local model or separately approved model/prompt experiments for H2 without weakening validation.
5. Add page-count/extraction time limits and document retention/deletion workflow.
6. Split the 733.50 kB main JS chunk if startup performance becomes a priority.

## Demo script (5–7 minutes)

1. Show architecture diagram in `ARCHITECTURE.md` and explain two-layer grounding.
2. Start backend (local Ollama) and frontend; show `Backend online`.
3. Upload a text PDF fixture; point out chunk count and document-scoped session.
4. Ask an answerable question; show page citation, source pages, and grounded answer.
5. Ask an unanswerable question; show exact abstention and `Insufficient evidence` badge.
6. Ask an SNR formula question; show KaTeX-rendered formula and page citation.
7. Explain the H2 limitation using the real trace and why fail-closed behavior was chosen.
8. Close with verified test results and the roadmap for safe deployment and future hardening.

## Assets in this workspace

- Documentation: `README.md`, `RELEASE_README.md`, `ARCHITECTURE.md`, `API_REFERENCE.md`, `TESTING.md`, `DEPLOYMENT.md`, `CHANGELOG.md`, `LICENSE`.
- Verification evidence summary: `TESTING.md` (screenshots and raw logs were kept in a temporary directory and are not committed).
- Note: `.gitignore` excludes `.env`, ChromaDB data, virtual environments, generated artifacts, logs, backups, temporary files, and local evaluation/audit files; review `git status` before future commits.
