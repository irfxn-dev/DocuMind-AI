# DocuMind AI — Testing and Verification Report

> Verification date: 2026-12-30. Unless explicitly marked historical, results below were produced fresh during the release verification pass. Workspace `backend/.env`, workspace ChromaDB stores, original PDFs, user data, and local evaluation datasets were not read or modified. Backend and evaluation tests ran against an empty temporary ChromaDB outside the workspace, with all persistent Chroma clients redirected and `.env` loading suppressed. Frontend checks ran in a temporary copy outside the workspace.

## 1. Verified environment

| Component | Verified value |
| --- | --- |
| OS / shell | Windows, PowerShell |
| Python interpreter | Python 3.13.11 (`backend\.venv\Scripts\python.exe`) |
| Node / npm | Node v24.20.0 / npm 11.19.0 |
| Dependency health | `pip check`: `No broken requirements found.` (exit 0); `npm ls --depth=0`: exit 0 |
| Browser automation | Playwright 1.66.1 controlled Chromium run |

## 2. Python and backend verification (fresh)

### Python syntax and dependencies

- Compiled all 57 Git-eligible Python files with `compile(..., "exec")`: `SYNTAX_OK 57`, exit 0.
- `backend\.venv\Scripts\python.exe -m pip check`: `No broken requirements found.`, exit 0.

### Backend and evaluation pytest suite

The suite ran against an empty temporary ChromaDB outside the workspace. A temporary pytest plugin replaced `chromadb.PersistentClient` with a wrapper that forced every persistent client to the temporary directory, disabled `dotenv.load_dotenv`, and installed the redirection before test imports.

Environment used: `PYTHONDONTWRITEBYTECODE=1`, `PYTHON_DOTENV_DISABLED=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `ANONYMIZED_TELEMETRY=False`, with `LLM_PROVIDER`, `GEMINI_API_KEY`, and `DOCUMIND_DOCUMENT_ID` unset.

**Command (from the project root, with a temporary plugin directory)**

```powershell
$env:PYTHONPATH = "<temp>\documind_release_verify"
.\backend\.venv\Scripts\python.exe -m pytest -p chroma_isolation_plugin -p no:cacheprovider backend\tests backend\evaluation -q
```

**Result (exit code 0)**

```text
382 passed, 6 skipped, 1 warning, 406 subtests passed in 18.20s
```

- The 6 skips are the real-document regression tests that require seeded document fixtures; those fixtures are not present in the empty isolated ChromaDB.
- The warning is a third-party FastAPI/OpenTelemetry deprecation warning, not a test failure.
- Automated tests mock provider, judge, and embedding calls; no live Gemini, Ollama, or external API calls were made.

### Evaluation CLI behavior

Run with isolated temporary output paths and no document ID:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_quality_evaluation.py --results <temp>\preflight_results.json --report <temp>\preflight_report.md
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_quality_evaluation.py --live
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_evaluation.py
```

Results:
- Preflight: exit `0`, `document_id = null`, `evaluation_mode = preflight_only`, `status = not_run`; no ChromaDB or LLM calls.
- Live runner without a document ID: exit `2`, `--live requires --document-id or DOCUMIND_DOCUMENT_ID`.
- Legacy runner without a document ID: exit `2`, `--document-id or DOCUMIND_DOCUMENT_ID is required`.

## 3. Frontend verification (fresh)

A temporary copy of `frontend/` was created outside the workspace (excluding pre-existing generated output), then checked from that copy.

| Command | Exit | Result |
| --- | --- | --- |
| `npm ls --depth=0` | 0 | Dependency tree resolved cleanly. |
| `npm run lint` (`oxlint`) | 0 | No findings. |
| `npm run test:node` | 0 | `tests 5`, `pass 5`, `fail 0`; covers session restore, replacement, corrupt/incomplete state handling, and storage errors. |
| `npm run build` (`tsc -b && vite build`) | 0 | Built in 1.80s; main JS `733.50 kB` (gzip `226.91 kB`), CSS `36.93 kB`, plus KaTeX font assets. Vite reported only a chunk-size warning. |
| `npm run test:e2e` | 0 | Controlled Playwright: `10 passed (12.2s)`. |

`npm run test:e2e` runs `node e2e/build-e2e.mjs && playwright test` against the deterministic mock backend on `127.0.0.1:8010` and `vite preview` on `127.0.0.1:4173`. It does not call Gemini, Ollama, real embeddings, the workspace backend, or the workspace ChromaDB. The 10 tests cover app shell/health, invalid upload rejection, PDF upload/Q&A/citations/tables/math, grounded abstention, document isolation, upload failure, provider error, loading state, offline health, and responsive layout at desktop/tablet/mobile widths. Output reports and traces were written only inside the temporary frontend copy.

## 4. Historical verification (not rerun in this release pass)

The following results were recorded in an earlier audit and are retained for context only. They are not presented as fresh results from this release pass:

- Live local Ollama regression suite using `qwen3:1.7b`: `16/17` cases passed. The H2 Helios budget/dry-mass case failed closed with exact abstention and `rejected_generation=true`; the model attributed the Page 2 dry mass (`640 kg`) to Page 1 and deterministic validation rejected it.
- Real-stack browser E2E against a temporary live backend and local Ollama: `22/22` checks passed, with no console errors, page errors, failed requests, or HTTP responses `>= 400`.

## 5. Not run in this release pass

- Live Gemini or paid external API calls.
- Live LLM-judge evaluation.
- Live local Ollama regression suite rerun.
- Real-stack browser E2E rerun against a live backend and Ollama.
- Tests against the workspace ChromaDB or its seeded real-document fixtures.
- Model downloads, container builds, CI pipelines, or external deployment.

## 6. Summary table

| Check | Result | Fresh in this pass? |
| --- | --- | --- |
| Python syntax compilation | 57 files passed | Yes |
| Backend + evaluation pytest (isolated empty ChromaDB, `.env` suppressed) | 382 passed, 6 skipped, 406 subtests passed | Yes |
| Evaluation preflight CLI | exit 0, `not_run` | Yes |
| Evaluation live runner without ID | exit 2, explicit-ID error | Yes |
| Frontend lint | exit 0 | Yes |
| Frontend Node tests | 5/5 passed | Yes |
| Frontend production build | exit 0; chunk-size warning only | Yes |
| Controlled Playwright E2E | 10/10 passed | Yes |
| `pip check` / `npm ls --depth=0` | exit 0 both | Yes |
| Live local Ollama regression suite | 16/17 passed; H2 fails closed | No — historical |
| Real-stack browser E2E | 22/22 checks passed | No — historical |
| Live Gemini / paid API / external deployment | Not run | No |
