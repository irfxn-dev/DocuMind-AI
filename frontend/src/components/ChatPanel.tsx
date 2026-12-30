
import { useRef, useState } from "react";
import { Bot, Send, Sparkles, User, Loader2 } from "lucide-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { askQuestion, getApiErrorMessage } from "../services/api";

interface ChatPanelProps {
  documentId: string | null;
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  pages?: number[];
  insufficientEvidence?: boolean;
  abstentionReason?: string;
}

// Convert LaTeX's \(...\) and \[...\] delimiters into the $ / $$ forms
// understood by remark-math, while leaving code fences and inline code alone.
function normalizeMathDelimiters(content: string): string {
  const segments = content.split(/(```[\s\S]*?```|`[^`\n]*`)/g);
  return segments
    .map((segment, index) => {
      if (index % 2 === 1) {
        return segment;
      }
      return segment
        .replace(/\\\[([\s\S]*?)\\\]/g, (_, expression: string) => {
          return `\n$$\n${expression.trim()}\n$$\n`;
        })
        .replace(/\\\(([\s\S]*?)\\\)/g, (_, expression: string) => {
          return `$${expression.trim()}$`;
        });
    })
    .join("");
}

function AnswerMarkdown({ content }: { content: string }) {
  return (
    <div className="message-markdown">
      <Markdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
      >
        {normalizeMathDelimiters(content)}
      </Markdown>
    </div>
  );
}

// Keying by document ID gives each upload fresh chat state and isolates any
// in-flight request for the previous document from the new conversation.
export default function ChatPanel(props: ChatPanelProps) {
  return (
    <ChatSession
      key={props.documentId ?? "no-document"}
      documentId={props.documentId}
    />
  );
}

function ChatSession({
  documentId,
}: ChatPanelProps) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const documentIdRef = useRef(documentId);

  const handleAskQuestion = async (
    event: React.FormEvent<HTMLFormElement>
  ) => {
    event.preventDefault();

    if (!question.trim() || !documentId || loading) {
      return;
    }

    const currentQuestion = question.trim();
    const requestedDocumentId = documentId;

    setMessages((previous) => [
      ...previous,
      {
        role: "user",
        content: currentQuestion,
      },
    ]);

    setQuestion("");
    setError("");
    setLoading(true);

    try {
      const response = await askQuestion(
        currentQuestion,
        requestedDocumentId
      );

      // Ignore a late response from the previous document after a new upload.
      if (documentIdRef.current !== requestedDocumentId) {
        return;
      }

      const insufficientEvidence = Boolean(
        response.insufficient_evidence
      );
      const validation = response.answer_validation as
        | {
            abstention_reason?: unknown;
            rejected_generation?: unknown;
          }
        | undefined;
      const abstentionReason =
        typeof validation?.abstention_reason === "string" &&
        validation.abstention_reason.trim()
          ? validation.abstention_reason.trim()
          : "";

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: response.answer,
          pages: response.source_pages || [],
          insufficientEvidence,
          abstentionReason:
            insufficientEvidence && validation?.rejected_generation
              ? abstentionReason
              : undefined,
        },
      ]);
    } catch (err) {
      console.error("Chat error:", err);
      if (documentIdRef.current !== requestedDocumentId) {
        return;
      }
      setError(
        getApiErrorMessage(
          err,
          "Unable to get an answer. Please check your backend and try again."
        )
      );
    } finally {
      if (documentIdRef.current === requestedDocumentId) {
        setLoading(false);
      }
    }
  };

  return (
    <main className="chat-panel" aria-labelledby="chat-heading">
      <div className="chat-heading">
        <div>
          <h2 id="chat-heading">Chat with your document</h2>
          <p>
            Ask questions and discover insights from your PDF.
          </p>
        </div>

        <span className="model-label">
          <Sparkles size={14} aria-hidden="true" />
          Document AI
        </span>
      </div>

      <div className="chat-content">
        {messages.length === 0 ? (
          <div className="welcome-message">
            <div className="bot-icon" aria-hidden="true">
              <Bot size={30} />
            </div>

            <h2>Your AI document assistant</h2>

            <p>
              {documentId
                ? "Your document is ready. Ask any question about its content."
                : "Upload a PDF and ask questions about its content. I'll provide answers with source page references."}
            </p>

            <div className="suggestion">
              "What is the main objective of this document?"
            </div>
          </div>
        ) : (
          <div
            className="message-list"
            role="log"
            aria-live="polite"
            aria-relevant="additions text"
            aria-label="Document conversation"
          >
            {messages.map((message, index) => (
              <article
                className={
                  `message ${message.role}` +
                  (message.insufficientEvidence
                    ? " insufficient"
                    : "")
                }
                key={index}
                aria-label={
                  message.role === "user"
                    ? "Your question"
                    : "DocuMind AI answer"
                }
              >
                <div className="message-icon" aria-hidden="true">
                  {message.role === "user" ? (
                    <User size={18} />
                  ) : (
                    <Bot size={18} />
                  )}
                </div>

                <div className="message-body">
                  <strong>
                    {message.role === "user"
                      ? "You"
                      : "DocuMind AI"}
                  </strong>

                  {message.role === "assistant" ? (
                    <>
                      {message.insufficientEvidence && (
                        <span className="evidence-badge">
                          Insufficient evidence
                        </span>
                      )}
                      <AnswerMarkdown content={message.content} />
                      {message.abstentionReason && (
                        <p className="abstention-note">
                          Answer withheld during grounding checks:{" "}
                          {message.abstentionReason}
                        </p>
                      )}
                    </>
                  ) : (
                    <p>{message.content}</p>
                  )}

                  {message.pages &&
                    message.pages.length > 0 && (
                      <small>
                        Source pages:{" "}
                        {message.pages.join(", ")}
                      </small>
                    )}
                </div>
              </article>
            ))}

            {loading && (
              <div
                className="message assistant"
                role="status"
                aria-live="polite"
              >
                <div className="message-icon" aria-hidden="true">
                  <Bot size={18} />
                </div>

                <div className="message-body">
                  <Loader2
                    size={18}
                    className="spin"
                    aria-hidden="true"
                  />
                  <p>Thinking...</p>
                </div>
              </div>
            )}

            {error && (
              <p
                className="chat-error"
                role="alert"
                aria-live="assertive"
              >
                {error}
              </p>
            )}
          </div>
        )}
      </div>

      <form
        className="chat-input-area"
        onSubmit={handleAskQuestion}
      >
        <label htmlFor="chat-question" className="sr-only">
          Ask a question about the document
        </label>
        <input
          id="chat-question"
          type="text"
          placeholder={
            documentId
              ? "Ask something about your PDF..."
              : "Upload a document to start chatting..."
          }
          value={question}
          onChange={(event) =>
            setQuestion(event.target.value)
          }
          disabled={!documentId || loading}
        />

        <button
          type="submit"
          aria-label="Send question"
          disabled={
            !documentId || !question.trim() || loading
          }
        >
          <Send size={19} aria-hidden="true" />
        </button>
      </form>

      <p className="disclaimer">
        AI-generated answers may contain mistakes.
        Verify important information.
      </p>
    </main>
  );
}
