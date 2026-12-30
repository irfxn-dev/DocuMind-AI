
import axios, { isAxiosError } from "axios";

const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim();

// FastAPI Backend URL. A deployment can point the built frontend at another
// origin with VITE_API_BASE_URL without editing source code.
export const API_BASE_URL = (
  configuredBaseUrl || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const api = axios.create({
  baseURL: API_BASE_URL,
  // Ollama uses a bounded 600s read timeout for CPU-only model loading and
  // generation. Keep the browser slightly above that bound so it receives
  // the backend's 504 response instead of aborting first, while still
  // preventing an orphaned request from waiting forever.
  timeout: 610_000,
  headers: {
    Accept: "application/json",
  },
});

// PDF Upload API
export async function uploadPdf(file: File) {
  const formData = new FormData();

  formData.append("file", file);

  const response = await api.post("/upload-pdf", formData);

  return response.data;
}

// Ask Question API
export async function askQuestion(
  question: string,
  documentId: string
) {
  const response = await api.get("/ask", {
    params: {
      question: question,
      document_id: documentId,
    },
  });

  return response.data;
}

// Health Check API
export async function checkBackend() {
  const response = await api.get("/health");

  return response.data;
}

// Prefer the backend's clear error detail (for example an insufficient
// context response or a failed PDF extraction message) over a generic error.
export function getApiErrorMessage(
  error: unknown,
  fallback: string
): string {
  if (isAxiosError(error)) {
    const detail = (
      error.response?.data as { detail?: unknown } | undefined
    )?.detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail.trim();
    }
    return fallback;
  }
  if (error instanceof Error && error.message.trim()) {
    return error.message.trim();
  }
  return fallback;
}

export default api;
