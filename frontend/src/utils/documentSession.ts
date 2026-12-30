export interface ActiveDocument {
  documentId: string;
  fileName: string;
}

export interface SessionStorageLike {
  getItem: (key: string) => string | null;
  setItem: (key: string, value: string) => void;
  removeItem: (key: string) => void;
}

export const ACTIVE_DOCUMENT_STORAGE_KEY =
  "documind.activeDocument.v1";

function normalizeDocument(value: unknown): ActiveDocument | null {
  if (!value || typeof value !== "object") {
    return null;
  }
  const record = value as Record<string, unknown>;
  const documentId =
    typeof record.documentId === "string"
      ? record.documentId.trim()
      : "";
  const fileName =
    typeof record.fileName === "string"
      ? record.fileName.trim()
      : "";
  if (!documentId || !fileName) {
    return null;
  }
  return { documentId, fileName };
}

// Restore only the most recently saved document. Invalid or incomplete state
// is discarded instead of silently falling back to an older upload.
export function loadActiveDocument(
  storage: Pick<SessionStorageLike, "getItem" | "removeItem"> | null | undefined
): ActiveDocument | null {
  if (!storage) {
    return null;
  }
  try {
    const raw = storage.getItem(ACTIVE_DOCUMENT_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const active = normalizeDocument(JSON.parse(raw));
    if (!active) {
      storage.removeItem(ACTIVE_DOCUMENT_STORAGE_KEY);
      return null;
    }
    return active;
  } catch {
    try {
      storage.removeItem(ACTIVE_DOCUMENT_STORAGE_KEY);
    } catch {
      // Ignore storage access failures (private mode, quota, etc.).
    }
    return null;
  }
}

export function saveActiveDocument(
  storage: Pick<SessionStorageLike, "setItem" | "removeItem"> | null | undefined,
  active: ActiveDocument | null
): void {
  if (!storage) {
    return;
  }
  try {
    if (!active) {
      storage.removeItem(ACTIVE_DOCUMENT_STORAGE_KEY);
      return;
    }
    const normalized = normalizeDocument(active);
    if (!normalized) {
      storage.removeItem(ACTIVE_DOCUMENT_STORAGE_KEY);
      return;
    }
    storage.setItem(
      ACTIVE_DOCUMENT_STORAGE_KEY,
      JSON.stringify(normalized)
    );
  } catch {
    // A failed persistence attempt must never break an otherwise successful
    // upload or crash the app.
  }
}

export function getBrowserStorage(): SessionStorageLike | null {
  try {
    if (typeof window === "undefined") {
      return null;
    }
    return window.localStorage;
  } catch {
    return null;
  }
}
