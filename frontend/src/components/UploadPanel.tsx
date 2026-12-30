
import { useState } from "react";
import { FileUp, FileText, ShieldCheck, CheckCircle, AlertCircle, Loader2 } from "lucide-react";
import { getApiErrorMessage, uploadPdf } from "../services/api";

interface UploadPanelProps {
  onUploadSuccess: (id: string, name: string) => void;
  fileName: string;
}

export default function UploadPanel({
  onUploadSuccess,
  fileName,
}: UploadPanelProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const handleFileUpload = async (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0];

    if (!file) return;

    setError("");
    setSuccess("");

    if (
      file.type !== "application/pdf" &&
      !file.name.toLowerCase().endsWith(".pdf")
    ) {
      setError("Please select a valid PDF file.");
      event.target.value = "";
      return;
    }

    try {
      setLoading(true);

      const response = await uploadPdf(file);

      if (!response?.document_id || !response?.filename) {
        throw new Error(
          "The server did not return an active document ID."
        );
      }

      const chunkCount =
        response.total_chunks ?? response.chunks;
      const chunkMessage =
        typeof chunkCount === "number"
          ? `${chunkCount} chunks created.`
          : "Document indexed.";

      onUploadSuccess(response.document_id, response.filename);

      setSuccess(`PDF uploaded successfully! ${chunkMessage}`);
    } catch (err) {
      console.error("Upload error:", err);
      setError(
        getApiErrorMessage(
          err,
          "PDF upload failed. Please check your backend server."
        )
      );
    } finally {
      setLoading(false);
      event.target.value = "";
    }
  };

  return (
    <aside
      className="upload-panel"
      aria-labelledby="documents-heading"
      aria-busy={loading}
    >
      <div className="section-heading">
        <h2 id="documents-heading">Your documents</h2>
        <p>Upload a PDF to get started</p>
      </div>

      <label className="upload-box" htmlFor="pdf-upload-input">
        {loading ? (
          <Loader2
            size={32}
            className="upload-icon spin"
            aria-hidden="true"
          />
        ) : (
          <FileUp size={32} aria-hidden="true" />
        )}

        <strong>
          {loading ? "Uploading PDF..." : "Upload your PDF"}
        </strong>

        <span id="upload-help">
          {loading
            ? "Please wait..."
            : "Click to browse files"}
        </span>

        <small>PDF files only</small>

        <input
          id="pdf-upload-input"
          className="sr-only"
          type="file"
          accept=".pdf,application/pdf"
          disabled={loading}
          aria-label="Upload your PDF"
          aria-describedby="upload-help upload-status"
          onChange={handleFileUpload}
        />
      </label>

      <div id="upload-status">
        {loading && (
          <p className="upload-message" role="status" aria-live="polite">
            Processing your document...
          </p>
        )}

        {success && (
          <div
            className="upload-success"
            role="status"
            aria-live="polite"
          >
            <CheckCircle size={18} aria-hidden="true" />
            <span>{success}</span>
          </div>
        )}

        {error && (
          <div
            className="upload-error"
            role="alert"
            aria-live="assertive"
          >
            <AlertCircle size={18} aria-hidden="true" />
            <span>{error}</span>
          </div>
        )}
      </div>

      <div className="privacy-note">
        <ShieldCheck size={18} aria-hidden="true" />
        <span>
          Your documents are processed securely.
        </span>
      </div>

      <div className="empty-document" aria-live="polite">
        <FileText size={25} aria-hidden="true" />

        {fileName ? (
          <p>{fileName}</p>
        ) : (
          <p>No document uploaded yet</p>
        )}
      </div>
    </aside>
  );
}
