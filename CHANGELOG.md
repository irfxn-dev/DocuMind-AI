# Changelog

All notable verified changes and release documentation for DocuMind AI.

## Initial public release — 2026-12-30

### Added
- MIT `LICENSE` (Copyright (c) 2026 Irfan Mohaideen).
- Public documentation: `README.md`, `RELEASE_README.md`, `ARCHITECTURE.md`, `API_REFERENCE.md`, `TESTING.md`, `DEPLOYMENT.md`, `PORTFOLIO.md`, and this changelog.
- Synthetic Playwright fixtures: `frontend/e2e/fixtures/orion-report.pdf` and `frontend/e2e/fixtures/not-a-pdf.txt`.

### Security and publication hardening
- `.gitignore` excludes `.env` and environment-specific files, Python virtual environments, `node_modules`, caches, ChromaDB and local databases, private evaluation datasets/artifacts, generated output, logs, backups, temporary files, and internal audit reports.
- Removed hardcoded private document IDs from Git-eligible source, tests, and docs; live evaluation runners require explicit document IDs.
- Public documentation uses portable project-relative paths with no personal machine paths.
- Public-file secret scan found no credentials; `backend/.env.example` contains an empty `GEMINI_API_KEY` placeholder.
- Verified `frontend/e2e/fixtures/orion-report.pdf` as a synthetic text-only fixture with no hidden metadata, identifiers, credentials, or real personal/company data and confirmed its use by the Playwright suite.

### Verified fresh in this release pass
- Backend + evaluation tests in an isolated empty temporary ChromaDB with `.env` loading suppressed: `382 passed, 6 skipped, 406 subtests passed` in 18.20s. The 6 skipped tests require seeded real-document fixtures absent from the isolated store.
- Git-eligible Python syntax compiled: 57 files.
- Frontend in a temporary copy: `npm run lint` exit 0; `npm run test:node` 5/5; `npm run build` exit 0 with `733.50 kB` JS chunk warning; controlled Playwright E2E 10/10.
- `pip check`: no broken requirements. `npm ls --depth=0`: exit 0.
- Evaluation preflight CLI works without a document ID and records `document_id: null`; live/legacy runners without an ID exit with explicit-ID errors.

### Historical evidence (not rerun in this release pass)
- Live local Ollama (`qwen3:1.7b`) regression suite: 16/17 passed; H2 (Project Helios budget + dry mass) failed closed with exact abstention and `rejected_generation=true`.
- Real-stack browser E2E against an isolated live backend + local Ollama: 22/22 checks passed.

### Known issues (not fixed)
- H2 Helios budget + dry mass prompt: `qwen3:1.7b` cites `640 kg` (Page 2 fact) as `(Page 1)`, deterministic numeric validation rejects it, and the API returns exact abstention. This is a documented model citation-anchoring limitation, fail-closed by design.
- No authentication/authorization, rate limiting, delete/retention controls, or structured redacted logging.
- Python dependencies are unpinned; no CI/container/deployment manifests.
- No live Gemini/paid API verification or external deployment was performed.

## Current baseline (as verified on 2026-12-30)

- Backend FastAPI application version string: `1.0.0` (title `AI Document Assistant`).
- Frontend `package.json` version: `0.0.0`.
- Verified local model (historical live run): `qwen3:1.7b` via Ollama `0.40.26`.
- Git repository initialized on `master` with the initial public release containing the application source, tests, synthetic fixtures, and public documentation.
