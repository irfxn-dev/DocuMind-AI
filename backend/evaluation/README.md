# DocuMind AI Answer Evaluation

This directory contains retrieval evaluation and LLM-as-a-Judge answer evaluation.

## Page-level hybrid retrieval evaluation

`run_retrieval_evaluation.py` runs the existing hybrid retriever against all
30 cases in `answer_test_cases.json`. It requires an explicit ChromaDB document
ID and verifies that the indexed chunks belong to `1706.03762v7.pdf`; it stops
if that ID is missing or points to another file. The retrieval algorithm and
its top-five chunk limit are unchanged. This retrieval-only runner does not
generate answers or call an LLM API.

Run from the project root:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_retrieval_evaluation.py --document-id YOUR_DOCUMENT_ID
```

The runner writes `retrieval_evaluation_results.json` with each question's
expected pages, retrieved pages, chunk indexes, BM25 scores, semantic
distances, RRF scores, and metrics. It also writes
`retrieval_evaluation_report.md` with aggregate and per-question metrics.

### Retrieval metric definitions

Relevance is determined by whether a retrieved page is listed in the
question's `expected_pages`. The ranked top-five chunks are collapsed to
distinct page numbers, preserving the first occurrence, before calculating
page-level rank metrics.

- **Precision@5:** relevant distinct pages divided by 5. If fewer than five
  distinct pages are returned, the remaining positions count as non-relevant.
- **Recall@5:** relevant distinct retrieved pages divided by the number of
  distinct expected pages.
- **MRR:** reciprocal rank of the first relevant distinct page; zero if none
  is retrieved.
- **Hit Rate@5:** 1 if at least one expected page is retrieved, otherwise 0.
- **Overall values:** arithmetic macro-averages across all questions.

The retrieval evaluation tests can be run with:

```powershell
.\backend\.venv\Scripts\python.exe -m unittest backend.evaluation.test_retrieval_evaluation
```

### Query-expansion ablation

Compare original queries with the existing expanded queries without changing
the production retriever:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_query_expansion_ablation.py --document-id YOUR_DOCUMENT_ID
```

The runner validates the document ID, evaluates all 30 cases in both modes,
and writes `query_expansion_ablation_results.json` and
`query_expansion_ablation_report.md`. Both modes use the same Chroma
collection, document filter, embedding model, BM25 implementation, RRF, and
top-five cutoff. The original-query mode temporarily bypasses expansion for
each retrieval call; the expanded-query mode invokes the existing expansion.
The evaluation is sequential, retrieval-only, and makes no LLM API calls.
The JSON records each mode's query, retrieved pages, chunk indexes, BM25
scores, semantic distances, RRF scores, per-question metrics, and aggregate
comparison. Metric definitions are the same page-level definitions above.

### Candidate-preserving query-expansion ablation

This evaluation-only experiment retrieves the original and expanded query
candidate lists independently (top five from each), merges candidates using
their unique ChromaDB chunk IDs, and evaluates three ranking strategies:
maximum RRF score, sum of RRF scores, and original-query RRF with expanded
RRF as a tie-breaker.

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_candidate_preserving_ablation.py --document-id YOUR_DOCUMENT_ID
```

The runner validates that the document ID indexes `1706.03762v7.pdf` and
refuses to overwrite existing candidate-preserving result files. It writes
`candidate_preserving_ablation_results.json` and
`candidate_preserving_ablation_report.md`. The retriever response does not
include Chroma IDs, so returned page/chunk-index pairs are resolved against
indexed metadata; duplicate pairs or missing mappings stop evaluation rather
than risking incorrect candidate merges.

Precision@5, Recall@5, MRR, and Hit Rate@5 use the same unique-page metric
definitions above, calculated from each strategy's ranked top five. The
candidate union retains original-query candidates before ranking, but a
relevant original candidate can still fall below rank five after scoring.
The report recommends a strategy by Recall@5 first, then MRR, Hit Rate@5, and
Precision@5 as tie-breakers. This retrieval-only experiment makes no LLM API
calls and does not change production retrieval, embeddings, chunking, labels,
or prior benchmark files.

### Chunk-level retrieval analysis

Analyze an explicitly selected indexed document, the current page-bounded
chunks, both query-expansion modes, and an in-memory smaller-chunk comparison:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_chunk_level_retrieval_analysis.py --document-id YOUR_DOCUMENT_ID
```

The runner requires an explicit document ID via `--document-id` or
`DOCUMIND_DOCUMENT_ID`, validates that the indexed chunks belong to
`1706.03762v7.pdf`, and refuses to overwrite existing analysis outputs. It
writes `chunk_level_retrieval_analysis_results.json`
and `chunk_level_retrieval_analysis_report.md`. The smaller-chunk arm
reconstructs page text from the verified indexed chunks, removes measured
exact overlap, then re-splits in memory at 1,000 characters with 200
characters overlap. It uses the existing embedding function, tokenization,
BM25, cosine distance, RRF constant, expected-page labels, and top-five
metrics. It does not write chunks to ChromaDB or modify production code.

Expected labels are page-level, not chunk-level. Therefore page-level
retrieval metrics and expected-answer token coverage are diagnostics, not
chunk-level semantic ground truth. Review the report and the indexed source
text before changing chunk configuration.

### Diversity-aware retrieval experiment (Experiment D)

Compare standard RRF, page-diversity-aware ranking (maximum one or two chunks
per page), and MMR for both the existing 4,000/200 chunks and the in-memory
1,000/200 chunks:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_diversity_retrieval_experiment.py
```

The runner requires
`chunk_level_retrieval_analysis_results.json` from Experiment C and uses its
document ID, filename, and 30-question benchmark. For each question
and chunk configuration, all strategies rerank the same top-10 query-expanded
RRF candidate pool and evaluate the top five. The existing indexed chunk
records and Experiment C's in-memory smaller chunks are read-only inputs;
experimental chunks are not saved to ChromaDB. The runner refuses to
overwrite existing Experiment D outputs and writes
`diversity_retrieval_experiment_results.json` and
`diversity_retrieval_experiment_report.md`.

MMR uses
`lambda * min_max_normalized_RRF - (1-lambda) * max_clipped_cosine_similarity`
for lambda values 0.5, 0.7, and 0.9. RRF relevance is normalized within each
question's candidate pool; cosine similarity is clipped to [0, 1], and the
first selected candidate has no redundancy penalty. Page-diversity candidates
over the configured page cap are deferred rather than discarded; if no
eligible candidate remains, the cap is relaxed to fill the top five.

The report includes P@5, Recall@5, MRR, Hit Rate@5, duplicate-page slots,
questions with duplicate pages, unique pages, per-question rankings, and
detailed Q24/Q28 rankings. Metrics use the page-level definitions above.
All ranking strategies operate on the same saved candidate pool, so they
cannot recover a relevant chunk outside the top ten. The experiment is
retrieval-only: it does not change production retrieval, chunking, labels,
embeddings, or ChromaDB and does not call an LLM API.

## Evaluation architecture

Answer evaluation is separate from retrieval evaluation:

1. `run_answer_evaluation.py` loads `answer_test_cases.json`.
2. The existing hybrid retrieval service retrieves the top five chunks.
3. Page-labeled chunk text is built into the document context.
4. `generate_answer` in `services/llm_provider.py` creates the Gemini answer.
5. `llm_judge.py` sends the question, generated answer, document context, optional expected answer, and optional expected pages to Gemini.
6. The judge returns structured scores from 1 to 5 for correctness, relevance, faithfulness, citation accuracy, completeness, and evidence handling.

The existing V1/V2 lexical evaluators remain in `answer_evaluation.py` and `answer_evaluation_v2.py`.

### LLM provider

Answer generation and LLM-as-a-Judge use Gemini. Configure:

```text
LLM_PROVIDER=gemini
GEMINI_API_KEY=<set locally>
GEMINI_MODEL=gemini-2.5-flash
```

The provider abstraction retains the existing retrieval and evaluation
pipeline. The Gemini client disables SDK retries; malformed, empty, and
incomplete judge responses retain one application-level retry, and HTTP 429
remains terminal.

### Answer-quality evaluation (offline-first)

`run_answer_quality_evaluation.py` adds separate quality dimensions for
correctness, groundedness (the judge's faithfulness score), citation
correctness, completeness, and evidence handling. Relevance remains in the
structured judge response for compatibility with the earlier answer runner.
The reported overall score is the unweighted mean of the five requested
dimensions and uses successful evaluations only. Missing or invalid judge
dimensions fail the case; they are never converted to zero scores.

The default command is a preflight only. It reads the 30-case dataset and
current retrieval settings, writes pending-case artifacts, and does not
initialize ChromaDB or call the Gemini API. Preflight does not require a
document ID:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_quality_evaluation.py
```

Preflight outputs are `answer_quality_evaluation_results.json` and
`answer_quality_evaluation_report.md`. They explicitly contain no measured
scores. The existing `answer_evaluation_results.json` is treated as
read-only historical input and is excluded because its run provenance is not
recorded. The new outputs refuse to overwrite existing files.

Live evaluation is a separate, explicit operation. It requires the validated
1,000/200 chunk configuration, top-10 candidate pool, top-5 final retrieval,
page diversity enabled, max one chunk per page, an indexed document, and the
API key required by the selected LLM provider. Before retrieval or answer
generation, it reads
the selected persistent document's chunk metadata and stored embeddings,
rejecting absent documents, missing/inconsistent chunk configuration, or
vectors whose dimension is not 384:

Live evaluation requires an explicit document ID via `--document-id` or
`DOCUMIND_DOCUMENT_ID`:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_quality_evaluation.py --live --document-id YOUR_DOCUMENT_ID
```

Use `--resume` to reuse successful cases from the new answer-quality
checkpoint. The runner records failures separately, only aggregates
successful cases, and stops on HTTP 429. It makes no automatic sleep or
unbounded retry. The judge retains its maximum one application retry for
malformed or incomplete responses; SDK retries remain disabled.

The judge requests Gemini JSON-object output and permits at most one retry when
a response is empty, malformed, or missing required fields. Failed judge calls
remain failures and never receive synthetic score-1 values.

## Lexical metrics versus LLM judging

- Lexical metrics compare normalized words or tokens. They are useful for regression checks but can miss paraphrases and can reward shared wording that is factually wrong.
- LLM judging evaluates meaning and evidence using the supplied document context. The judge is prompted to distinguish missing evidence from incorrect information and to identify unsupported claims.
- Judge output is stochastic and should be reviewed rather than treated as an objective ground truth.

## Dataset verification requirement

`answer_test_cases.json` contains 30 answerable test cases based on the
Attention Is All You Need paper. The expected answers and page mappings are
checked against the supplied source PDF; page numbers refer to the PDF's page
numbers:

- abstract
- introduction
- Transformer architecture
- encoder and decoder
- scaled dot-product and multi-head attention
- self-attention
- encoder-decoder attention
- positional encoding
- training and optimization
- translation and parsing results
- model variations
- limitations and conclusions

Re-verify these labels manually if the source PDF or its page numbering changes.
The legacy local datasets `test_questions.json` and `relevant_chunks.json`
(ignored by Git) are unchanged and are only used by the legacy scripts.

## Automated tests

Run from the project root:

```powershell
.\backend\.venv\Scripts\python.exe -m unittest backend.evaluation.test_llm_judge backend.evaluation.test_answer_quality_evaluation
```

These tests mock Gemini and do not make live API calls or consume API credits.
The answer-quality runner tests inject mocked retrieval, generation, and
judge functions; they do not call the persistent ChromaDB collection or Gemini.
The evaluation tests, including the diversity experiment tests, can be run
together with:

```powershell
.\backend\.venv\Scripts\python.exe -m unittest discover -s backend\evaluation -p "test*.py"
```

Run the existing answer evaluation tests as standalone scripts:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\test_answer_evaluation.py
.\backend\.venv\Scripts\python.exe backend\evaluation\test_answer_evaluation_v2.py
.\backend\.venv\Scripts\python.exe backend\evaluation\test_evaluation.py
```

## Existing legacy live evaluation runner

Set the selected provider's API key in `backend/.env`. Live retrieval and LLM
evaluation require an indexed document ID.

The original runner below writes `answer_evaluation_results.json`. That
pre-existing checkpoint is preserved by the new answer-quality framework;
do not use this command when you intend to keep that legacy artifact
unchanged. For new evaluations, use the offline-first runner above and pass
`--live` only when a live run is approved.

Run from the project root with an explicit document ID via `--document-id` or
`DOCUMIND_DOCUMENT_ID`:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_evaluation.py --document-id YOUR_DOCUMENT_ID
```

The live runner writes `answer_evaluation_results.json` and reports all failed test cases rather than skipping them.
The report labels averages as successful-case averages. No failed evaluation is
included in the average, and the report separately includes the failure rate.

## Checkpoints and HTTP 429 handling

The live runner saves the report after each completed question. Restarting with
`--resume` loads the existing report and skips successful questions. An HTTP
429 response is treated as terminal for that run: it is saved with no synthetic
judge score, and no later question is submitted.

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_evaluation.py --document-id YOUR_DOCUMENT_ID --resume
```

To rerun failed questions only:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_evaluation.py --document-id YOUR_DOCUMENT_ID --resume --retry-failed
```

To rerun successful questions only:

```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\run_answer_evaluation.py --document-id YOUR_DOCUMENT_ID --resume --rerun-successful
```

## Interpreting scores

Each dimension uses a 1 to 5 scale:

- 5: excellent and well supported
- 4: generally good with minor limitations
- 3: partially correct or partially supported
- 2: weak, incomplete, or substantially unsupported
- 1: incorrect, irrelevant, unfaithful, or unevaluable

Review explanations, supporting evidence, unsupported claims, and evaluation errors. Averages exclude failed test-case judge evaluations, and the result report contains the successful and failed counts.

## Known limitations

- LLM judge scores are model-generated and can vary with model updates or API behavior.
- Citation validation checks pages present in the supplied context and does not verify a PDF file independently.
- Optional expected answers and pages are comparison aids, not substitutes for document evidence.
- Very small or empty retrieval context should receive low confidence and explicit limitation reporting.
- `generate_answer` currently converts an empty model response to the text
  `"No answer was generated."`; the answer-quality runner treats that sentinel
  as a failed generation, not a scored answer. A minimal production follow-up
  would return an explicit generation failure instead of a success-shaped
  fallback, but this evaluation task leaves the answer-generation API
  unchanged.
