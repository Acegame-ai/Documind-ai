import Icon from "./Icon.jsx";

export default function SettingsDialog({
  onClose,
  apiBaseUrl,
  backendStatus,
  onCheckConnection,
  isChecking,
}) {
  return (
    <div
      className="dialog-scrim"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !isChecking) onClose();
      }}
    >
      <section
        className="dialog settings-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
      >
        <div className="dialog-heading">
          <div>
            <span className="dialog-kicker">Workspace</span>
            <h2 id="settings-title">Settings</h2>
            <p>Connection details for this DocuMind workspace.</p>
          </div>
          <button
            className="icon-button"
            type="button"
            onClick={onClose}
            aria-label="Close settings"
          >
            <Icon name="close" />
          </button>
        </div>
        <div className="settings-row">
          <div>
            <strong>Backend API</strong>
            <span>{apiBaseUrl}</span>
          </div>
          <span className={`settings-status is-${backendStatus}`}>
            <span className={`status-dot is-${backendStatus}`} />
            {backendStatus === "online"
              ? "Connected"
              : backendStatus === "checking"
                ? "Checking"
                : "Unavailable"}
          </span>
        </div>
        <div className="settings-note">
          <Icon name="file" size={17} />
          <p>
            API addresses are configured with{" "}
            <code>VITE_API_BASE_URL</code>. Gemini credentials stay on the
            backend.
          </p>
        </div>
        <div className="dialog-footer">
          <span className="privacy-note">No API keys are stored in this app.</span>
          <button
            className="secondary-button"
            type="button"
            onClick={onCheckConnection}
            disabled={isChecking}
          >
            {isChecking ? "Checking…" : "Check connection"}
          </button>
        </div>
      </section>
    </div>
  );
}
