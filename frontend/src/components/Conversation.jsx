import { useEffect, useRef } from "react";

import Icon from "./Icon.jsx";
import MarkdownContent from "./MarkdownContent.jsx";

function SourcePanel({ response }) {
  if (!response?.sources?.length) return null;

  return (
    <div className="answer-evidence">
      <div className="source-list" aria-label="Answer sources">
        {response.sources.map((source) => (
          <span className="source-chip" key={source.filename}>
            <Icon name="file" size={14} />
            <span>{source.filename}</span>
            {source.page_numbers.length > 0 && (
              <span className="source-pages">
                p. {source.page_numbers.join(", ")}
              </span>
            )}
          </span>
        ))}
      </div>
      {response.passages?.length > 0 && (
        <details className="passage-disclosure">
          <summary>
            View {response.passages.length} retrieved{" "}
            {response.passages.length === 1 ? "passage" : "passages"}
          </summary>
          <div className="passage-list">
            {response.passages.map((passage) => (
              <article className="passage" key={passage.chunk_id}>
                <div className="passage-reference">
                  <Icon name="file" size={13} />
                  <span>{passage.filename}</span>
                  {passage.page_number != null && (
                    <span>Page {passage.page_number}</span>
                  )}
                </div>
                <p>{passage.text}</p>
              </article>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

function AssistantMessage({ message }) {
  return (
    <article className="message assistant-message">
      <div className="assistant-mark" aria-hidden="true">
        <span />
        <span />
      </div>
      <div className="message-body">
        <span className="message-author">DocuMind</span>
        {message.loading ? (
          <div className="thinking-state" role="status" aria-live="polite">
            <span className="thinking-dots" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
            <span>Reading your sources…</span>
          </div>
        ) : message.error ? (
          <div className="message-error" role="alert">
            <strong>We couldn’t answer that.</strong>
            <p>{message.error}</p>
          </div>
        ) : (
          <>
            <MarkdownContent className="answer-text">
              {message.response?.answer || ""}
            </MarkdownContent>
            <SourcePanel response={message.response} />
          </>
        )}
      </div>
    </article>
  );
}

function Welcome({ documents, onUpload, selectedFilename, onSelectDocument }) {
  return (
    <section className="welcome-panel">
      <div className="paper-illustration" aria-hidden="true">
        <div className="paper-back" />
        <div className="paper-front">
          <span className="paper-rule paper-rule-short" />
          <span className="paper-rule" />
          <span className="paper-rule paper-rule-mid" />
          <span className="paper-rule" />
          <span className="paper-accent" />
        </div>
      </div>
      <h1>
        {selectedFilename
          ? "A clear page, ready for your questions."
          : "Find clarity in your documents."}
      </h1>
      <p className="welcome-copy">
        {selectedFilename
          ? `This conversation is private to ${selectedFilename}. Ask a question to begin.`
          : "Choose a document in your library to open its conversation. Each document keeps its own history."}
      </p>
      {documents.length === 0 ? (
        <div className="welcome-empty">
          <p>Your library is empty. Add a document to begin.</p>
          <button className="primary-button" type="button" onClick={onUpload}>
            <Icon name="upload" size={16} />
            Add your first document
          </button>
        </div>
      ) : !selectedFilename ? (
        <div className="welcome-documents">
          <span className="suggestion-label">Open a conversation</span>
          <div className="suggestion-list">
            {documents.map((document) => (
              <button
                type="button"
                key={document.filename}
                onClick={() => onSelectDocument(document.filename)}
              >
                {document.filename}
              </button>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}

export default function Conversation({
  messages,
  documents,
  onUpload,
  selectedFilename,
  isLoading,
  onSelectDocument,
}) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  if (isLoading || messages.length === 0) {
    return (
      <div className="conversation-scroll empty-conversation">
        {isLoading ? (
          <div className="conversation-loading" role="status">
            Loading this document’s conversation…
          </div>
        ) : (
          <Welcome
            documents={documents}
            selectedFilename={selectedFilename}
            onUpload={onUpload}
            onSelectDocument={onSelectDocument}
          />
        )}
      </div>
    );
  }

  return (
    <div className="conversation-scroll">
      <div className="conversation-thread">
        {messages.map((message) =>
          message.role === "user" ? (
            <article className="message user-message" key={message.id}>
              <p>{message.text}</p>
            </article>
          ) : (
            <AssistantMessage key={message.id} message={message} />
          ),
        )}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
