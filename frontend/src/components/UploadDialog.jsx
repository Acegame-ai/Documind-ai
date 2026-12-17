import { useRef, useState } from "react";

import { uploadDocument } from "../lib/api.js";
import Icon from "./Icon.jsx";

const supportedFile = /\.(pdf|docx|txt)$/i;

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function UploadDialog({ onClose, onUploaded }) {
  const [uploads, setUploads] = useState([]);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const inputRef = useRef(null);

  function addFiles(fileList) {
    const newUploads = Array.from(fileList).map((file, index) => ({
      id: `${file.name}-${file.size}-${Date.now()}-${index}`,
      file,
      status: supportedFile.test(file.name) ? "queued" : "invalid",
      error: supportedFile.test(file.name)
        ? ""
        : "Use a PDF, DOCX, or TXT file.",
    }));
    setUploads((current) => [...current, ...newUploads]);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    if (event.dataTransfer.files.length) {
      addFiles(event.dataTransfer.files);
    }
  }

  function updateUpload(id, updates) {
    setUploads((current) =>
      current.map((upload) =>
        upload.id === id ? { ...upload, ...updates } : upload,
      ),
    );
  }

  async function uploadQueuedFiles() {
    const queued = uploads.filter(
      (upload) => upload.status === "queued" || upload.status === "error",
    );
    if (!queued.length || isUploading) return;

    setIsUploading(true);
    for (const upload of queued) {
      if (!supportedFile.test(upload.file.name)) continue;
      updateUpload(upload.id, { status: "uploading", error: "" });
      try {
        const result = await uploadDocument(upload.file);
        updateUpload(upload.id, { status: "uploaded", result });
        await onUploaded(result);
      } catch (error) {
        updateUpload(upload.id, {
          status: "error",
          error: error.message,
        });
      }
    }
    setIsUploading(false);
  }

  function removeUpload(id) {
    setUploads((current) => current.filter((upload) => upload.id !== id));
  }

  return (
    <div
      className="dialog-scrim"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !isUploading) onClose();
      }}
    >
      <section
        className="dialog upload-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="upload-title"
        onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => event.preventDefault()}
      >
        <div className="dialog-heading">
          <div>
            <span className="dialog-kicker">Your library</span>
            <h2 id="upload-title">Add documents</h2>
            <p>Bring your files in. We’ll index them for questions.</p>
          </div>
          <button
            className="icon-button"
            type="button"
            onClick={onClose}
            aria-label="Close upload dialog"
            disabled={isUploading}
          >
            <Icon name="close" />
          </button>
        </div>

        <button
          className={`drop-zone${isDragging ? " is-dragging" : ""}`}
          type="button"
          onClick={() => inputRef.current?.click()}
          onDragEnter={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget)) {
              setIsDragging(false);
            }
          }}
          onDrop={handleDrop}
          disabled={isUploading}
        >
          <span className="drop-icon">
            <Icon name="upload" size={20} />
          </span>
          <strong>Drop files here, or browse</strong>
          <span>PDF, DOCX or TXT · Up to 10 MB per file</span>
        </button>
        <input
          ref={inputRef}
          className="sr-only"
          type="file"
          accept=".pdf,.docx,.txt,application/pdf,text/plain"
          multiple
          onChange={(event) => {
            if (event.target.files?.length) addFiles(event.target.files);
            event.target.value = "";
          }}
        />

        {uploads.length > 0 && (
          <div className="upload-queue" aria-live="polite">
            <div className="queue-heading">
              <span>Selected files</span>
              <span>{uploads.length}</span>
            </div>
            <ul>
              {uploads.map((upload) => (
                <li className={`upload-item is-${upload.status}`} key={upload.id}>
                  <span className="queue-file-icon">
                    <Icon
                      name={upload.status === "uploaded" ? "check" : "file"}
                      size={16}
                    />
                  </span>
                  <span className="queue-file-copy">
                    <strong>{upload.file.name}</strong>
                    <small>
                      {upload.status === "uploading"
                        ? "Reading and indexing…"
                        : upload.status === "uploaded"
                          ? `${upload.result.chunks_created} passages added`
                          : upload.status === "error" ||
                              upload.status === "invalid"
                            ? upload.error
                            : formatBytes(upload.file.size)}
                    </small>
                  </span>
                  {upload.status !== "uploading" && (
                    <button
                      className="icon-button queue-remove"
                      type="button"
                      aria-label={`Remove ${upload.file.name} from upload list`}
                      onClick={() => removeUpload(upload.id)}
                      disabled={isUploading}
                    >
                      <Icon name="close" size={15} />
                    </button>
                  )}
                  {upload.status === "uploading" && (
                    <span className="mini-spinner" aria-label="Uploading" />
                  )}
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="dialog-footer">
          <span className="privacy-note">
            Files stay in your DocuMind library.
          </span>
          <button
            className="primary-button"
            type="button"
            onClick={uploadQueuedFiles}
            disabled={
              isUploading ||
              !uploads.some(
                (upload) =>
                  upload.status === "queued" || upload.status === "error",
              )
            }
          >
            {isUploading ? (
              <>
                <span className="mini-spinner" />
                Indexing…
              </>
            ) : uploads.some((upload) => upload.status === "uploaded") &&
              !uploads.some(
                (upload) =>
                  upload.status === "queued" || upload.status === "error",
              ) ? (
              <>
                <Icon name="check" size={16} />
                Uploaded
              </>
            ) : (
              "Upload selected"
            )}
          </button>
        </div>
      </section>
    </div>
  );
}
