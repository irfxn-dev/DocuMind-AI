
import { useEffect, useState } from "react";
import Header, { type BackendStatus } from "./components/Header";
import UploadPanel from "./components/UploadPanel";
import ChatPanel from "./components/ChatPanel";
import { checkBackend } from "./services/api";
import {
  getBrowserStorage,
  loadActiveDocument,
  saveActiveDocument,
  type ActiveDocument,
} from "./utils/documentSession";
import "./App.css";

function App() {
  const [activeDocument, setActiveDocument] =
    useState<ActiveDocument | null>(() =>
      loadActiveDocument(getBrowserStorage())
    );
  const [backendStatus, setBackendStatus] =
    useState<BackendStatus>("checking");

  useEffect(() => {
    let active = true;

    const updateBackendStatus = () => {
      checkBackend()
        .then(() => {
          if (active) {
            setBackendStatus("online");
          }
        })
        .catch(() => {
          if (active) {
            setBackendStatus("offline");
          }
        });
    };

    updateBackendStatus();
    const intervalId = window.setInterval(updateBackendStatus, 30_000);

    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, []);

  const handleUploadSuccess = (
    id: string,
    name: string
  ) => {
    const nextDocument: ActiveDocument = {
      documentId: id,
      fileName: name,
    };
    setActiveDocument(nextDocument);
    saveActiveDocument(getBrowserStorage(), nextDocument);
  };

  const documentId = activeDocument?.documentId ?? null;
  const fileName = activeDocument?.fileName ?? "";

  return (
    <div className="app">
      <Header backendStatus={backendStatus} />

      <div className="workspace">
        <UploadPanel
          onUploadSuccess={handleUploadSuccess}
          fileName={fileName}
        />

        <ChatPanel
          key={documentId ?? "no-document"}
          documentId={documentId}
        />
      </div>
    </div>
  );
}

export default App;
