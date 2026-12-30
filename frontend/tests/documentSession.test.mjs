import assert from "node:assert/strict";
import test from "node:test";

import {
  ACTIVE_DOCUMENT_STORAGE_KEY,
  loadActiveDocument,
  saveActiveDocument,
} from "../src/utils/documentSession.ts";

function createMemoryStorage() {
  const values = new Map();
  return {
    values,
    getItem(key) {
      return values.has(key) ? values.get(key) : null;
    },
    setItem(key, value) {
      values.set(key, String(value));
    },
    removeItem(key) {
      values.delete(key);
    },
  };
}

test("refresh restores the active document saved before reload", () => {
  const storage = createMemoryStorage();

  saveActiveDocument(storage, {
    documentId: "doc-beta",
    fileName: "second.pdf",
  });

  // A new load simulates a page refresh: storage survives, React state does not.
  const restored = loadActiveDocument(storage);

  assert.deepEqual(restored, {
    documentId: "doc-beta",
    fileName: "second.pdf",
  });
});

test("new upload replaces the previous active document after refresh", () => {
  const storage = createMemoryStorage();

  saveActiveDocument(storage, {
    documentId: "doc-alpha",
    fileName: "first.pdf",
  });
  saveActiveDocument(storage, {
    documentId: "doc-beta",
    fileName: "second.pdf",
  });

  assert.deepEqual(loadActiveDocument(storage), {
    documentId: "doc-beta",
    fileName: "second.pdf",
  });
  assert.equal(storage.values.size, 1);
});

test("corrupt active-document state is cleared without restoring an older PDF", () => {
  const storage = createMemoryStorage();
  storage.setItem(ACTIVE_DOCUMENT_STORAGE_KEY, "{not valid json");

  assert.equal(loadActiveDocument(storage), null);
  assert.equal(storage.getItem(ACTIVE_DOCUMENT_STORAGE_KEY), null);
});

test("incomplete active-document state is rejected", () => {
  const storage = createMemoryStorage();
  storage.setItem(
    ACTIVE_DOCUMENT_STORAGE_KEY,
    JSON.stringify({ documentId: "doc-beta", fileName: "   " })
  );

  assert.equal(loadActiveDocument(storage), null);
  assert.equal(storage.getItem(ACTIVE_DOCUMENT_STORAGE_KEY), null);
});

test("a failed upload can leave previous active state untouched and storage errors do not throw", () => {
  const storage = createMemoryStorage();
  saveActiveDocument(storage, {
    documentId: "doc-alpha",
    fileName: "first.pdf",
  });

  // Failed uploads never call onUploadSuccess/saveActiveDocument, so the
  // previous document remains restorable.
  assert.deepEqual(loadActiveDocument(storage), {
    documentId: "doc-alpha",
    fileName: "first.pdf",
  });

  const throwingStorage = {
    getItem() {
      throw new Error("blocked");
    },
    setItem() {
      throw new Error("quota");
    },
    removeItem() {
      throw new Error("blocked");
    },
  };

  assert.doesNotThrow(() => {
    saveActiveDocument(throwingStorage, {
      documentId: "doc-beta",
      fileName: "second.pdf",
    });
  });
  assert.equal(loadActiveDocument(throwingStorage), null);
});
