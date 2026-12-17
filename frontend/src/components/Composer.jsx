import { useRef, useState } from "react";

import Icon from "./Icon.jsx";

export default function Composer({ onSubmit, disabled, selectedFilename }) {
  const [question, setQuestion] = useState("");
  const textareaRef = useRef(null);

  function submit(event) {
    event.preventDefault();
    const value = question.trim();
    if (!value || disabled) return;
    onSubmit(value);
    setQuestion("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  }

  function resize(event) {
    setQuestion(event.target.value);
    event.target.style.height = "auto";
    event.target.style.height = `${Math.min(event.target.scrollHeight, 144)}px`;
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  return (
    <form className="composer" onSubmit={submit}>
      <label className="sr-only" htmlFor="question-input">
        Ask a question about the selected document
      </label>
      <textarea
        id="question-input"
        ref={textareaRef}
        value={question}
        onChange={resize}
        onKeyDown={handleKeyDown}
        placeholder={
          selectedFilename
            ? `Ask about ${selectedFilename}`
            : "Choose a document to start a conversation"
        }
        maxLength={10_000}
        rows={1}
        disabled={disabled}
      />
      <div className="composer-footer">
        <span className="composer-hint">
          {selectedFilename ? (
            <>Searching in <strong>{selectedFilename}</strong></>
          ) : (
            "Choose a document to start a private conversation"
          )}
        </span>
        <div className="composer-actions">
          <span className="keyboard-hint">Enter to send · Shift + Enter for a new line</span>
          <button
            className="send-button"
            type="submit"
            aria-label="Send question"
            disabled={disabled || !question.trim()}
          >
            <Icon name="send" size={17} />
          </button>
        </div>
      </div>
    </form>
  );
}
