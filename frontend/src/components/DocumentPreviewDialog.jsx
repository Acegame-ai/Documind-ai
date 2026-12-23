import { useEffect, useState } from "react";

import Icon from "./Icon.jsx";
import {
  getDocumentDownloadBlob,
  getDocumentPreviewBlob,
  getDocumentPreviewText,
} from "../lib/api.js";

function getExtension(filename) {
  return filename.split(".").pop()?.toLowerCase() || "";
}

function getFormatLabel(extension) {
  if (extension === "pdf") return "PDF · Original document";
  if (extension === "docx") return "DOCX · Extracted text";
  return "TXT · Original text";
}

export default function DocumentPreviewDialog({
  filename,
  documents,
  onNavigate,
  onClose,
}) {
  const extension = getExtension(filename);
  const documentIndex = documents.findIndex(
    (document) => document.filename === filename,
  );
  const [text, setText] = useState("");
  const [isLoading, setIsLoading] = useState(extension !== "pdf");
  const [error, setError] = useState("");
  const [previewUrl, setPreviewUrl] = useState("");

  useEffect(() => {
    function handleKeyDown(event) {
      if (event.key === "Escape") onClose();
    }

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  useEffect(() => {
    if (extension === "pdf") {
      setIsLoading(false);
      setText("");
      setError("");
      if (typeof getDocumentPreviewBlob !== "function") {
        setPreviewUrl("");
        return undefined;
      }
      let active = true;
      getDocumentPreviewBlob(filename)
        .then((blob) => {
          if (!active) return;
          setPreviewUrl(URL.createObjectURL(blob));
        })
        .catch((previewError) => {
          if (active) setError(previewError.message);
        });
      return () => {
        active = false;
        setPreviewUrl((current) => {
          if (current) URL.revokeObjectURL(current);
          return "";
        });
      };
    }

    let active = true;
    setIsLoading(true);
    setText("");
    setError("");
    getDocumentPreviewText(filename)
      .then((previewText) => {
        if (active) setText(previewText);
      })
      .catch((previewError) => {
        if (active) setError(previewError.message);
      })
      .finally(() => {
        if (active) setIsLoading(false);
      });

    return () => {
      active = false;
    };
  }, [extension, filename]);

  return (
    <div
      className="dialog-scrim reader-scrim"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        className="dialog reader-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="document-preview-title"
      >
        <header className="reader-header">
          <div className="reader-title">
            <span className="reader-file-mark" aria-hidden="true">
              <Icon name="file" size={19} />
            </span>
            <div>
              <h2 id="document-preview-title">{filename}</h2>
              <p>{getFormatLabel(extension)}</p>
            </div>
          </div>

          <div className="reader-controls">
            <div className="reader-navigation">
              <button
                className="reader-nav-button"
                type="button"
                aria-label="Previous document"
                disabled={documentIndex <= 0}
                onClick={() =>
                  onNavigate(documents[documentIndex - 1].filename)
                }
              >
                Previous
              </button>
              <button
                className="reader-nav-button"
                type="button"
                aria-label="Next document"
                disabled={
                  documentIndex < 0 || documentIndex >= documents.length - 1
                }
                onClick={() =>
                  onNavigate(documents[documentIndex + 1].filename)
                }
              >
                Next
              </button>
            </div>
            <button
              className="reader-download"
              type="button"
              onClick={async () => {
                if (typeof getDocumentDownloadBlob !== "function") return;
                try {
                  const blob = await getDocumentDownloadBlob(filename);
                  const url = URL.createObjectURL(blob);
                  const link = document.createElement("a");
                  link.href = url;
                  link.download = filename;
                  link.click();
                  URL.revokeObjectURL(url);
                } catch (downloadError) {
                  setError(downloadError.message);
                }
              }}
            >
              <Icon name="download" size={16} />
              <span>Download original</span>
            </button>
            <button
              className="icon-button reader-close"
              type="button"
              aria-label="Close preview"
              onClick={onClose}
            >
              <Icon name="close" />
            </button>
          </div>
        </header>

        <div className="reader-content">
          {extension === "pdf" ? (
            previewUrl ? (
              <iframe
                className="reader-pdf"
                src={previewUrl}
                title={`PDF preview: ${filename}`}
              />
            ) : error ? (
              <div className="reader-state reader-error" role="alert">
                <strong>Preview unavailable</strong>
                <p>{error}</p>
              </div>
            ) : (
              <p className="reader-state" role="status">
                Loading document preview…
              </p>
            )
          ) : isLoading ? (
            <p className="reader-state" role="status">
              Reading document…
            </p>
          ) : error ? (
            <div className="reader-state reader-error" role="alert">
              <strong>Preview unavailable</strong>
              <p>{error}</p>
            </div>
          ) : (
            <pre className="reader-text">{text}</pre>
          )}
        </div>
      </section>
    </div>
  );
}
