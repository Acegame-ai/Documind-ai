import { useEffect, useState } from "react";

import Icon from "./Icon.jsx";
import MarkdownContent from "./MarkdownContent.jsx";
import { summarizeDocument } from "../lib/api.js";

export default function SummaryDialog({ filename, onClose }) {
  const [result, setResult] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let active = true;

    setIsLoading(true);
    setResult(null);
    setError("");
    setCopied(false);

    summarizeDocument(filename)
      .then((response) => {
        if (active) setResult(response);
      })
      .catch((summaryError) => {
        if (active) setError(summaryError.message);
      })
      .finally(() => {
        if (active) setIsLoading(false);
      });

    return () => {
      active = false;
    };
  }, [filename]);

  useEffect(() => {
    function handleKeyDown(event) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  async function copySummary() {
    if (!result?.summary) return;
    try {
      await navigator.clipboard.writeText(result.summary);
      setCopied(true);
    } catch {
      setError("Copying was blocked by your browser.");
    }
  }

  return (
    <div
      className="dialog-scrim summary-scrim"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        className="dialog summary-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="summary-title"
      >
        <header className="summary-header">
          <div className="summary-title-group">
            <span className="summary-mark" aria-hidden="true">
              <Icon name="spark" size={18} />
            </span>
            <div>
              <span className="summary-kicker">Document summary</span>
              <h2 id="summary-title">{filename}</h2>
            </div>
          </div>
          <button
            className="icon-button summary-close"
            type="button"
            aria-label="Close summary"
            onClick={onClose}
          >
            <Icon name="close" />
          </button>
        </header>

        <div className="summary-content" aria-busy={isLoading}>
          {isLoading ? (
            <div className="summary-loading" role="status" aria-live="polite">
              <span className="summary-loader" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              <div>
                <strong>Reading the whole document</strong>
                <p>Connecting the key ideas and details…</p>
              </div>
            </div>
          ) : error ? (
            <div className="summary-error" role="alert">
              <strong>Couldn’t create the summary</strong>
              <p>{error}</p>
            </div>
          ) : result ? (
            <>
              <article className="summary-paper">
                <MarkdownContent className="summary-text">
                  {result.summary}
                </MarkdownContent>
              </article>
              <footer className="summary-footer">
                <div className="summary-meta">
                  <span>{result.chunk_count} passages read</span>
                  {result.page_numbers?.length > 0 && (
                    <span>
                      Pages {result.page_numbers.join(", ")}
                    </span>
                  )}
                </div>
                <button
                  className="copy-summary-button"
                  type="button"
                  onClick={copySummary}
                >
                  <Icon name={copied ? "check" : "copy"} size={16} />
                  <span>{copied ? "Copied" : "Copy summary"}</span>
                </button>
              </footer>
            </>
          ) : null}
        </div>
      </section>
    </div>
  );
}
