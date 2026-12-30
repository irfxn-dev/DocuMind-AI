import http from "node:http";

const PORT = Number(process.env.MOCK_BACKEND_PORT || 8010);
const ABSTENTION = "The provided context is insufficient to answer this.";

function corsHeaders(request) {
  const origin = request.headers.origin || "http://127.0.0.1:4173";
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Headers": "Content-Type, Accept",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    Vary: "Origin",
  };
}

function sendJson(request, response, status, payload) {
  const body = JSON.stringify(payload);
  response.writeHead(status, {
    ...corsHeaders(request),
    "Content-Type": "application/json",
    "Content-Length": Buffer.byteLength(body),
  });
  response.end(body);
}

function readBody(request) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    request.on("data", (chunk) => chunks.push(chunk));
    request.on("end", () => resolve(Buffer.concat(chunks)));
    request.on("error", reject);
  });
}

function uploadResponse(filename) {
  const isBeta = /beta|second/i.test(filename);
  const documentId = isBeta ? "doc-beta" : "doc-orion";
  return {
    filename,
    total_pages: 2,
    extracted_pages: 2,
    empty_pages: [],
    total_chunks: isBeta ? 2 : 3,
    document_id: documentId,
    extraction_notes: {},
    message: "PDF processed and indexed successfully",
  };
}

function baseValidation(extra = {}) {
  return {
    cited_pages: [],
    invalid_citations: [],
    missing_citations: false,
    is_insufficient_context: false,
    numeric_warnings: [],
    citation_warnings: [],
    uncited_claim_warnings: [],
    enumeration_warnings: [],
    math_warnings: [],
    unsupported_expressions: [],
    ...extra,
  };
}

function answerPayload(question, documentId) {
  const normalized = question.toLowerCase();
  const base = {
    question,
    document_id: documentId,
    retrieved_chunks: 2,
    insufficient_evidence: false,
  };

  if (normalized.includes("unanswerable")) {
    return {
      ...base,
      answer: ABSTENTION,
      sources: [],
      source_pages: [],
      insufficient_evidence: true,
      answer_validation: baseValidation({
        rejected_generation: true,
        abstention_reason:
          "Generated answer failed semantic claim verification.",
      }),
      claim_verification: {
        all_claims_supported: false,
        verification_method: "local",
        claim_count: 1,
        status_counts: {
          SUPPORTED: 0,
          UNSUPPORTED: 0,
          CONTRADICTED: 0,
          INSUFFICIENT_EVIDENCE: 1,
        },
        claims: [],
      },
    };
  }

  if (normalized.includes("metrics")) {
    return {
      ...base,
      answer:
        "The launch is scheduled for **14 March 2025** (Page 1).\n\n" +
        "| Metric | Value |\n| --- | --- |\n| Budget | 4200 dollars |\n| Instruments | 3 |\n\n" +
        "$$E = mc^2$$\n\nSource pages: 1, 2 (Page 1, Page 2).",
      sources: [
        { page: 1, excerpt: "Project Orion is scheduled to launch on 14 March 2025. The total approved budget is 4200 dollars." },
        { page: 2, excerpt: "The satellite carries three instruments: a radiometer, a spectrometer, and a magnetometer." },
      ],
      source_pages: [1, 2],
      answer_validation: baseValidation({ cited_pages: [1, 2] }),
    };
  }

  if (documentId === "doc-beta") {
    return {
      ...base,
      answer: "The Beta project uses calibration on 2 February 2024 (Page 2).",
      sources: [{ page: 2, excerpt: "Beta calibration was completed on 2 February 2024." }],
      source_pages: [2],
      answer_validation: baseValidation({ cited_pages: [2] }),
    };
  }

  return {
    ...base,
    answer: "Project Orion is scheduled to launch on 14 March 2025 (Page 1).",
    sources: [{ page: 1, excerpt: "Project Orion is scheduled to launch on 14 March 2025 from the North Site." }],
    source_pages: [1],
    answer_validation: baseValidation({ cited_pages: [1] }),
  };
}

const server = http.createServer(async (request, response) => {
  const url = new URL(request.url, `http://127.0.0.1:${PORT}`);

  if (request.method === "OPTIONS") {
    response.writeHead(204, corsHeaders(request));
    response.end();
    return;
  }

  if (request.method === "GET" && url.pathname === "/health") {
    sendJson(request, response, 200, { status: "healthy" });
    return;
  }

  if (request.method === "POST" && url.pathname === "/upload-pdf") {
    const body = await readBody(request);
    const multipart = body.toString("latin1");
    const filenameMatch = multipart.match(/filename="([^"]+)"/);
    const filename = filenameMatch ? filenameMatch[1] : "uploaded.pdf";
    const isPdf = body.includes(Buffer.from("%PDF-"));
    if (!isPdf || /broken|invalid/i.test(filename)) {
      sendJson(request, response, 400, {
        detail:
          "Could not extract text from this PDF. The file may be corrupted, encrypted, or unreadable.",
      });
      return;
    }
    sendJson(request, response, 200, uploadResponse(filename));
    return;
  }

  if (request.method === "GET" && url.pathname === "/ask") {
    const question = (url.searchParams.get("question") || "").trim();
    const documentId = (url.searchParams.get("document_id") || "").trim();
    if (!question || !documentId) {
      sendJson(request, response, 400, {
        detail: "question and document_id must not be empty",
      });
      return;
    }

    const normalized = question.toLowerCase();
    if (normalized.includes("server-error")) {
      sendJson(request, response, 503, {
        detail: "Local Ollama server is unavailable. Start Ollama and retry.",
      });
      return;
    }
    if (normalized.includes("provider-error")) {
      sendJson(request, response, 502, {
        detail: "The configured LLM provider could not generate an answer",
      });
      return;
    }

    const payload = answerPayload(question, documentId);
    const delayMs = normalized.includes("slow") ? 600 : 0;
    setTimeout(
      () => sendJson(request, response, 200, payload),
      delayMs
    );
    return;
  }

  sendJson(request, response, 404, { detail: "Not found" });
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`Mock backend listening on http://127.0.0.1:${PORT}`);
});
