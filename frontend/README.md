# DocuMind AI — Frontend

React 19 + TypeScript + Vite interface for DocuMind AI. It uploads a PDF to the FastAPI backend, starts a document-scoped chat session, renders grounded Markdown answers (GFM tables and KaTeX math via `remark-math`/`rehype-katex`), and shows citations, source pages, grounded abstentions, and backend/upload errors.

## Setup

```powershell
cd frontend
npm ci
npm run dev
```

The app calls `http://127.0.0.1:8000` by default. Override it at build/dev time with `VITE_API_BASE_URL` (trailing slashes are trimmed):

```powershell
$env:VITE_API_BASE_URL = "http://127.0.0.1:8000"
npm run build
```

The backend's default CORS origins include both `http://localhost:5173` and `http://127.0.0.1:5173`.

## Scripts

- `npm run dev` — start the Vite dev server.
- `npm run lint` — run `oxlint`.
- `npm run build` — type-check with `tsc -b` and build with Vite.
- `npm run preview` — serve the production build.
- `npm run test:node` — run the `node --test` unit tests for active-document session storage (`tests/documentSession.test.mjs`).
- `npm run test:e2e` — build the app against the controlled mock API on `127.0.0.1:8010` (`e2e/build-e2e.mjs`), then run Playwright (`playwright test`). The mock backend (`e2e/mock-backend.mjs`) simulates uploads and answers deterministically; no live Gemini, Ollama, external embedding, real backend, or real ChromaDB is used. Playwright starts the mock API and `vite preview` on `127.0.0.1:4173` itself. All Playwright tests are Chromium-based and currently cover desktop, tablet, and mobile viewports in one responsive spec.

Playwright writes per-test traces to `test-results/`, failure screenshots plus explicit desktop/tablet/mobile screenshots under `test-results/artifacts/`, and an HTML report to `playwright-report/`. Both directories are gitignored.

## Notes

- Active document ID/file name persist in browser storage so a reload keeps the uploaded document; chat messages are intentionally reset per document and on reload.
- The header backend status polls `GET /health` on load and every 30 seconds, and shows `Checking backend...`, `Backend online`, or `Backend offline`.
- Grounded abstentions are shown with an `Insufficient evidence` badge and, when the backend rejected a generated answer, the `abstention_reason` from `answer_validation`.
- The UI uses `DM Sans` if locally available and otherwise falls back to system fonts; it does not load external web fonts.
