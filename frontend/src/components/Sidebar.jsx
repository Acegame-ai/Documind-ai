import Icon from "./Icon.jsx";

function BrandMark() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <span />
      <span />
      <i />
    </span>
  );
}

function DocumentRow({
  document,
  active,
  onSelect,
  onPreview,
  onDelete,
  deleting,
  onSummarise,
}) {
  const pageLabel = document.page_numbers.length
    ? `${document.page_numbers.length} ${document.page_numbers.length === 1 ? "page" : "pages"}`
    : "Unpaginated";

  return (
    <li className={`document-row${active ? " is-active" : ""}`}>
      <button
        className="document-select"
        type="button"
        onClick={() => onSelect(document.filename)}
        aria-label={`Open conversation for ${document.filename}`}
        title={`Open conversation for ${document.filename}`}
        aria-current={active ? "page" : undefined}
      >
        <Icon name="file" size={17} />
        <span className="document-copy">
          <span className="document-name">{document.filename}</span>
          <span className="document-meta">
            {document.chunk_count} {document.chunk_count === 1 ? "passage" : "passages"}
            <span aria-hidden="true"> / </span>
            {pageLabel}
          </span>
        </span>
      </button>
      <div className="document-actions">
        <button
          className="icon-button document-action document-preview"
          type="button"
          aria-label={`Preview ${document.filename}`}
          title={`Preview ${document.filename}`}
          onClick={() => onPreview(document.filename)}
        >
          <Icon name="eye" size={15} />
        </button>
        <button
          className="icon-button document-action document-summary"
          type="button"
          aria-label={`Summarise ${document.filename}`}
          title={`Summarise ${document.filename}`}
          onClick={() => onSummarise(document.filename)}
        >
          <Icon name="spark" size={15} />
        </button>
        <button
          className="icon-button document-action document-delete"
          type="button"
          aria-label={`Delete ${document.filename}`}
          title={`Delete ${document.filename}`}
          disabled={deleting}
          onClick={() => onDelete(document.filename)}
        >
          <Icon name="trash" size={15} />
        </button>
      </div>
    </li>
  );
}

export default function Sidebar({
  documents,
  documentState,
  selectedFilename,
  onSelectDocument,
  onOpenPreview,
  onNewChat,
  onOpenUpload,
  onOpenSettings,
  onDeleteDocument,
  deletingFilename,
  backendStatus,
  isOpen,
  onClose,
  onRetryDocuments,
  onSummariseDocument,
  theme,
  onToggleTheme,
  onSignOut,
}) {
  return (
    <>
      {isOpen && (
        <button
          className="sidebar-scrim"
          type="button"
          aria-label="Close navigation"
          onClick={onClose}
        />
      )}
      <aside className={`sidebar${isOpen ? " is-open" : ""}`}>
        <div className="sidebar-top">
          <div className="brand">
            <BrandMark />
            <span>
              <strong>DocuMind</strong>
              <small>AI document assistant</small>
            </span>
          </div>
          <button
            className="icon-button sidebar-close"
            type="button"
            aria-label="Close navigation"
            onClick={onClose}
          >
            <Icon name="close" />
          </button>

          <button className="new-chat-button" type="button" onClick={onNewChat}>
            <Icon name="add" size={17} />
            <span>Welcome</span>
          </button>

          <div className="library-heading">
            <span className="section-label">Your library</span>
            <span className="document-count">{documents.length}</span>
          </div>
          <button
            className={`library-all${selectedFilename ? "" : " is-selected"}`}
            type="button"
            onClick={() => onSelectDocument(null)}
          >
            <Icon name="book" size={17} />
            <span>Welcome</span>
          </button>
        </div>

        <div className="document-list-wrap">
          {documentState.loading ? (
            <p className="sidebar-note">Loading your library…</p>
          ) : documentState.error ? (
            <div className="sidebar-error">
              <p>{documentState.error}</p>
              <button type="button" onClick={onRetryDocuments}>
                Try again
              </button>
            </div>
          ) : documents.length ? (
            <ul className="document-list">
              {documents.map((document) => (
                <DocumentRow
                  key={document.filename}
                  document={document}
                  active={selectedFilename === document.filename}
                  onSelect={onSelectDocument}
                  onPreview={onOpenPreview}
                  onDelete={onDeleteDocument}
                  deleting={deletingFilename === document.filename}
                  onSummarise={onSummariseDocument}
                />
              ))}
            </ul>
          ) : (
            <div className="library-empty">
              <p>No documents yet.</p>
              <span>Add a file to start asking questions.</span>
            </div>
          )}
        </div>

        <div className="sidebar-bottom">
          <button
            className="sidebar-action"
            type="button"
            onClick={onOpenUpload}
          >
            <Icon name="upload" size={17} />
            <span>Add documents</span>
            <Icon className="action-arrow" name="arrow" size={15} />
          </button>
          <button
            className="settings-button"
            type="button"
            onClick={onOpenSettings}
          >
            <Icon name="settings" size={17} />
            <span>Settings</span>
          </button>
          <button
            className="settings-button theme-toggle"
            type="button"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            aria-pressed={theme === "dark"}
          >
            <Icon name={theme === "dark" ? "sun" : "moon"} size={17} />
            <span>{theme === "dark" ? "Light mode" : "Dark mode"}</span>
          </button>
          {onSignOut && (
            <button
              className="settings-button"
              type="button"
              onClick={onSignOut}
            >
              <Icon name="logout" size={17} />
              <span>Sign out</span>
            </button>
          )}
          <div className="connection-status">
            <span className={`status-dot is-${backendStatus}`} />
            <span>
              {backendStatus === "online"
                ? "Backend connected"
                : backendStatus === "checking"
                  ? "Checking connection"
                  : "Backend unavailable"}
            </span>
          </div>
        </div>
      </aside>
    </>
  );
}
