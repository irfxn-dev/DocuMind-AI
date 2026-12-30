
import { FileText, Sparkles } from "lucide-react";

export type BackendStatus = "checking" | "online" | "offline";

interface HeaderProps {
  backendStatus: BackendStatus;
}

const STATUS_LABELS: Record<BackendStatus, string> = {
  checking: "Checking backend...",
  online: "Backend online",
  offline: "Backend offline",
};

export default function Header({ backendStatus }: HeaderProps) {
  return (
    <header className="header">
      <div className="brand">
        <div className="brand-icon" aria-hidden="true">
          <FileText size={23} />
        </div>

        <div>
          <h1>DocuMind AI</h1>
          <p>Intelligent document assistant</p>
        </div>
      </div>

      <div
        className={`header-status ${backendStatus}`}
        role="status"
        aria-live="polite"
      >
        <span
          className={`status-dot ${backendStatus}`}
          aria-hidden="true"
        />
        <span>{STATUS_LABELS[backendStatus]}</span>
        <Sparkles size={16} aria-hidden="true" />
      </div>
    </header>
  );
}
