
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from services.retrieval_service import (
    document_exists,
    has_sufficient_evidence,
    search_documents,
)
from services.answer_context import build_grounded_context
from services.answer_validation import select_answer_sources, validate_answer
from services.claim_verification import verify_answer_claims
from services.pdf_service import extract_text_from_pdf
from services.chunk_service import split_text_into_chunks
from services.vector_service import store_chunks
from services.llm_provider import generate_answer
from services.ollama_service import (
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from services.settings import INSUFFICIENT_EVIDENCE_MESSAGE, settings
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
import tempfile
import os


app = FastAPI(
    title="AI Document Assistant",
    description="Ask questions about your PDF documents",
    version="1.0.0"
)
_DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
_cors_origins_raw = os.getenv("CORS_ORIGINS", ",".join(_DEFAULT_CORS_ORIGINS))
_cors_origins = [
    origin.strip()
    for origin in _cors_origins_raw.split(",")
    if origin.strip()
] or list(_DEFAULT_CORS_ORIGINS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must not be empty",
        )
    return cleaned

@app.get("/")
def home():
    return {
        "message": "AI Document Assistant API is running!"
    }


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    # 1. Validate file extension
    if Path(file.filename or "").suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    # 2. Read uploaded file with a hard size bound so a single request cannot
    # consume unbounded memory before validation/indexing starts.
    content_buffer = bytearray()
    read_chunk_size = 1024 * 1024
    while True:
        chunk = await file.read(read_chunk_size)
        if not chunk:
            break
        content_buffer.extend(chunk)
        if len(content_buffer) > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    "PDF exceeds the maximum upload size of "
                    f"{settings.max_upload_bytes} bytes"
                ),
            )
    content = bytes(content_buffer)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    temp_path = None

    try:

        # 3. Save PDF temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(content)
            temp_path = temp_file.name

        # 4. Extract PDF text off the event loop so uploads do not stall
        # health checks or other requests while a PDF is parsed.
        pages = await run_in_threadpool(extract_text_from_pdf, temp_path)

        # 5. Validate extracted text and record genuinely empty pages.
        if not isinstance(pages, list) or not pages:
            raise HTTPException(
                status_code=422,
                detail="PDF contains no readable pages"
            )

        text_pages = [
            page
            for page in pages
            if isinstance(page, dict)
            and isinstance(page.get("text"), str)
            and page["text"].strip()
        ]
        empty_pages = []
        for page in pages:
            if not isinstance(page, dict):
                continue
            text = page.get("text")
            if not isinstance(text, str) or not text.strip():
                page_number = page.get("page")
                if isinstance(page_number, int) and not isinstance(page_number, bool):
                    empty_pages.append(page_number)

        if not text_pages:
            raise HTTPException(
                status_code=422,
                detail=(
                    "No extractable text found in PDF. Scanned or "
                    "image-only PDFs are not supported."
                )
            )

        # 6. Split text into chunks and validate every chunk before storage.
        chunks = await run_in_threadpool(split_text_into_chunks, pages)

        if not isinstance(chunks, list) or not chunks:
            raise HTTPException(
                status_code=422,
                detail="No text chunks generated"
            )

        total_pages = len(pages)
        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise HTTPException(
                    status_code=422,
                    detail="Chunk validation failed: invalid chunk record"
                )
            chunk_text = chunk.get("text")
            chunk_page = chunk.get("page")
            if not isinstance(chunk_text, str) or not chunk_text.strip():
                raise HTTPException(
                    status_code=422,
                    detail="Chunk validation failed: empty chunk text"
                )
            if (
                isinstance(chunk_page, bool)
                or not isinstance(chunk_page, int)
                or not 1 <= chunk_page <= total_pages
            ):
                raise HTTPException(
                    status_code=422,
                    detail="Chunk validation failed: invalid or missing page number"
                )

        # 7. Store chunks in ChromaDB and verify the persisted chunk count.
        filename = file.filename or "uploaded.pdf"
        try:
            storage_result = await run_in_threadpool(
                store_chunks,
                chunks,
                filename,
                verify_storage=True,
            )
        except Exception as error:
            print(f"PDF indexing error: {error}")
            raise HTTPException(
                status_code=500,
                detail=(
                    "PDF text was extracted, but indexing failed. "
                    "The document was not marked as ready."
                )
            )

        if not isinstance(storage_result, dict):
            raise HTTPException(
                status_code=500,
                detail="PDF indexing failed: invalid storage result"
            )
        document_id = str(storage_result.get("document_id") or "").strip()
        stored_chunks = storage_result.get("stored_chunks")
        if not document_id:
            raise HTTPException(
                status_code=500,
                detail="PDF indexing failed: missing document ID"
            )
        if (
            isinstance(stored_chunks, bool)
            or not isinstance(stored_chunks, int)
            or stored_chunks != len(chunks)
        ):
            raise HTTPException(
                status_code=500,
                detail=(
                    "PDF indexing failed: stored chunk count did not "
                    "match extracted chunks"
                )
            )

        # 8. Return response. Extraction notes expose pages where stacked math
        # or fragmented layout could not be reconstructed exactly; the source
        # text representation is preserved as extracted.
        extraction_notes = {
            str(page["page"]): list(page.get("layout_notes") or [])
            for page in pages
            if isinstance(page, dict) and page.get("layout_notes")
        }

        return {
            "filename": filename,
            "total_pages": total_pages,
            "extracted_pages": len(text_pages),
            "empty_pages": sorted(empty_pages),
            "total_chunks": stored_chunks,
            "document_id": document_id,
            "extraction_notes": extraction_notes,
            "message": "PDF processed and indexed successfully"
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"PDF processing error: {error}")

        raise HTTPException(
            status_code=400,
            detail=(
                "Could not extract text from this PDF. The file may be "
                "corrupted, encrypted, or unreadable."
            )
        )

    finally:

        # 9. Delete temporary PDF. A failed PyMuPDF open on Windows can keep
        # the handle briefly; cleanup must never mask the real upload error.
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

@app.get("/search")
def search(
    question: str,
    document_id: str,
    top_k: int = settings.final_top_k,
):
    question = _require_non_empty(question, "question")
    document_id = _require_non_empty(document_id, "document_id")
    results = search_documents(
        question=question,
        document_id=document_id,
        top_k=top_k
    )

    return {
        "question": question,
        "results": results
    }


@app.get("/ask")
def ask_question(question: str, document_id: str):
    question = _require_non_empty(question, "question")
    document_id = _require_non_empty(document_id, "document_id")

    # STEP 1: Retrieve relevant chunks
    retrieved_chunks = search_documents(
        question=question,
        document_id=document_id,
        top_k=settings.final_top_k,
    )

    if not retrieved_chunks:
        if not document_exists(document_id):
            raise HTTPException(
                status_code=404,
                detail=(
                    "Insufficient context: no indexed document was found "
                    "for this document_id."
                ),
            )
        validation = validate_answer(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            available_pages=[],
            context="",
            question=question,
        )
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "sources": [],
            "source_pages": [],
            "retrieved_chunks": 0,
            "answer_validation": validation,
            "insufficient_evidence": True,
            "document_id": document_id,
        }

    # Clearly unrelated retrieval results should not be sent to the LLM where a
    # small local model may fabricate an answer from coincidental words or
    # unrelated figure/visualization text.
    if not has_sufficient_evidence(question, retrieved_chunks):
        insufficient_answer = INSUFFICIENT_EVIDENCE_MESSAGE
        validation = validate_answer(
            answer=insufficient_answer,
            available_pages=[],
            context="",
            question=question,
        )
        return {
            "question": question,
            "answer": insufficient_answer,
            "sources": [],
            "source_pages": [],
            "retrieved_chunks": len(retrieved_chunks),
            "answer_validation": validation,
            "insufficient_evidence": True,
            "document_id": document_id,
        }

    # STEP 2: Build context for the configured LLM provider.
    # Retrieved chunks are expanded to complete evidence pages without
    # changing the retrieval ranking itself.
    context, context_pages = build_grounded_context(
        document_id=document_id,
        retrieved_chunks=retrieved_chunks,
    )
    if not context or not context_pages:
        context = "\n\n".join(
            f"Page {chunk['page']}:\n{chunk['text']}"
            for chunk in retrieved_chunks
        )
        context_pages = [
            {"page": chunk["page"], "text": chunk["text"]}
            for chunk in retrieved_chunks
            if isinstance(chunk.get("page"), int)
            and isinstance(chunk.get("text"), str)
        ]

    # STEP 3: Generate answer
    try:
        answer = generate_answer(
            question=question,
            context=context
        )

    except OllamaUnavailableError as error:
        print(f"LLM unavailable error: {type(error).__name__}")
        raise HTTPException(
            status_code=503,
            detail="Local Ollama server is unavailable. Start Ollama and retry."
        )

    except OllamaTimeoutError as error:
        print(f"LLM timeout error: {type(error).__name__}")
        raise HTTPException(
            status_code=504,
            detail="The configured LLM provider timed out while generating an answer"
        )

    except Exception as error:
        print(f"LLM error: {type(error).__name__}")
        raise HTTPException(
            status_code=502,
            detail="The configured LLM provider could not generate an answer"
        )

    # STEP 4: Prepare source excerpts from the evidence actually supplied.
    # Keep expanded evidence pages that support the answer even when the model
    # cited only a subset; drop unrelated uncited pages from response metadata.
    evidence_pages = sorted({
        entry["page"]
        for entry in context_pages
        if isinstance(entry, dict)
        and isinstance(entry.get("page"), int)
        and not isinstance(entry.get("page"), bool)
    })
    sources = []
    for entry in select_answer_sources(answer, context_pages):
        source = {
            "page": entry["page"],
            "excerpt": entry["text"],
        }
        notes = entry.get("extraction_notes")
        if notes:
            source["extraction_notes"] = list(notes)
        sources.append(source)
    source_pages = sorted({
        source["page"] for source in sources
    })

    # Deterministic checks cover page availability, citation presence,
    # complexity/math consistency, requested-item enumeration, lexical
    # citation/qualification support, and numeric literal support.
    validation = validate_answer(
        answer=answer,
        available_pages=evidence_pages,
        context=context,
        question=question,
    )

    # A deterministic warning is a failed grounding check, not merely a
    # diagnostic. In particular, an attribution warning catches the known
    # failure mode where a name from a bibliography is attached to an
    # invention claim by the model. Never return that generation as an answer.
    failed_grounding = bool(
        validation.get("attribution_warnings")
        or validation.get("invalid_citations")
        or validation.get("missing_citations")
        or validation.get("numeric_warnings")
    )
    if failed_grounding or validation.get("is_insufficient_context"):
        answer = INSUFFICIENT_EVIDENCE_MESSAGE
        sources = []
        source_pages = []
        if failed_grounding:
            # Keep the failed-generation diagnostics. Replacing the text with
            # an abstention must not erase the reason that caused the
            # rejection.
            validation["rejected_generation"] = True
            validation["abstention_reason"] = (
                "Generated answer failed deterministic grounding validation."
            )
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "source_pages": source_pages,
            "retrieved_chunks": len(retrieved_chunks),
            "answer_validation": validation,
            "insufficient_evidence": True,
            "document_id": document_id,
        }

    # STEP 5: Verify every factual claim against same-document evidence.
    # Deterministic checks above already rejected clear citation/numeric
    # failures without spending a verification call. Remaining claims are
    # checked locally first and only ambiguous paraphrases are batched into a
    # single schema-validated judge request; malformed or failed verification
    # output fails closed to the exact abstention message.
    claim_verification = verify_answer_claims(
        answer=answer,
        pages=context_pages,
        document_id=document_id,
        context="",
        question=question,
    )
    validation["semantic_validation_performed"] = True
    validation["semantic_validation_method"] = claim_verification[
        "verification_method"
    ]
    validation["claim_verification_counts"] = claim_verification[
        "status_counts"
    ]
    if not claim_verification["all_claims_supported"]:
        answer = INSUFFICIENT_EVIDENCE_MESSAGE
        sources = []
        source_pages = []
        validation["rejected_generation"] = True
        validation["abstention_reason"] = (
            "Generated answer failed semantic claim verification."
        )
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "source_pages": source_pages,
            "retrieved_chunks": len(retrieved_chunks),
            "answer_validation": validation,
            "claim_verification": claim_verification,
            "insufficient_evidence": True,
            "document_id": document_id,
        }

    # STEP 6: Return final response
    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "source_pages": source_pages,
        "retrieved_chunks": len(retrieved_chunks),
        "answer_validation": validation,
        "claim_verification": claim_verification,
        "insufficient_evidence": False,
        "document_id": document_id
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
