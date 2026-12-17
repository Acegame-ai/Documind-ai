import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";

const api = vi.hoisted(() => ({
  API_BASE_URL: "http://localhost:8000",
  appendConversationMessage: vi.fn(),
  askQuestion: vi.fn(),
  deleteDocument: vi.fn(),
  getDocumentConversation: vi.fn(),
  getHealth: vi.fn(),
  listDocuments: vi.fn(),
}));

vi.mock("./lib/api.js", () => api);
vi.mock("./components/Icon.jsx", () => ({
  default: () => <span aria-hidden="true" />,
}));
vi.mock("./components/Sidebar.jsx", () => ({
  default: ({
    documents,
    selectedFilename,
    onSelectDocument,
    onOpenPreview,
    onOpenUpload,
    onDeleteDocument,
    theme,
    onToggleTheme,
  }) => (
    <aside>
      <span data-testid="selected-document">{selectedFilename || "none"}</span>
      <span data-testid="theme">{theme}</span>
      <button onClick={onToggleTheme}>Toggle theme</button>
      <button onClick={onOpenUpload}>Open upload</button>
      {documents.map((document) => (
        <div key={document.filename}>
          <button onClick={() => onSelectDocument(document.filename)}>
            Open {document.filename}
          </button>
          <button onClick={() => onOpenPreview(document.filename)}>
            Preview {document.filename}
          </button>
          <button onClick={() => onDeleteDocument(document.filename)}>
            Delete {document.filename}
          </button>
        </div>
      ))}
    </aside>
  ),
}));
vi.mock("./components/Conversation.jsx", () => ({
  default: ({ messages, selectedFilename }) => (
    <section>
      <span data-testid="conversation-document">{selectedFilename || "welcome"}</span>
      {messages.map((message) => (
        <p key={message.id}>{message.text || message.response?.answer}</p>
      ))}
    </section>
  ),
}));
vi.mock("./components/Composer.jsx", () => ({
  default: ({ onSubmit, disabled }) => (
    <button disabled={disabled} onClick={() => onSubmit("What does it say?")}>
      Ask test question
    </button>
  ),
}));
vi.mock("./components/UploadDialog.jsx", () => ({
  default: ({ onUploaded }) => (
    <button
      onClick={() =>
        onUploaded({
          filename: "new.pdf",
          page_count: 1,
          characters_extracted: 10,
          chunks_created: 1,
        })
      }
    >
      Finish upload
    </button>
  ),
}));
vi.mock("./components/SettingsDialog.jsx", () => ({ default: () => null }));
vi.mock("./components/DocumentPreviewDialog.jsx", () => ({
  default: ({ filename }) => <div role="dialog">Previewing {filename}</div>,
}));
vi.mock("./components/SummaryDialog.jsx", () => ({ default: () => null }));

import App from "./App.jsx";

const documents = [
  { filename: "first.pdf", chunk_count: 2, page_numbers: [1, 2] },
  { filename: "second.pdf", chunk_count: 1, page_numbers: [1] },
];

function conversation(filename, messages = []) {
  return {
    document_id: `doc-${filename}`,
    conversation_id: `chat-${filename}`,
    filename,
    messages,
  };
}

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  localStorage.clear();
  delete document.documentElement.dataset.theme;
  vi.unstubAllGlobals();
});

beforeEach(() => {
  vi.stubGlobal("confirm", vi.fn(() => true));
});

function configureDefaultApi() {
  api.getHealth.mockResolvedValue({ status: "ok" });
  api.listDocuments.mockResolvedValue({ documents });
  api.getDocumentConversation.mockImplementation(async (filename) =>
    conversation(filename),
  );
  api.appendConversationMessage.mockImplementation(async (_id, message) => ({
    ...message,
    id: `saved-${message.role}-${Date.now()}-${Math.random()}`,
  }));
  api.askQuestion.mockResolvedValue({
    answer: "A grounded answer. [Source: first.pdf, page 1]",
    sources: [{ filename: "first.pdf", page_numbers: [1] }],
    passages: [
      {
        chunk_id: "p1",
        filename: "first.pdf",
        page_number: 1,
        text: "Grounded passage",
      },
    ],
  });
  api.deleteDocument.mockResolvedValue({ status: "deleted" });
}

describe("document conversations", () => {
  it("opens an empty conversation after upload and keeps preview separate", async () => {
    configureDefaultApi();
    api.listDocuments
      .mockResolvedValueOnce({ documents })
      .mockResolvedValue({ documents: [...documents, {
        filename: "new.pdf",
        chunk_count: 1,
        page_numbers: [1],
      }] });

    render(<App />);
    fireEvent.click(await screen.findByText("Open upload"));
    fireEvent.click(screen.getByText("Finish upload"));

    await waitFor(() => {
      expect(screen.getByTestId("selected-document").textContent).toBe("new.pdf");
      expect(screen.getByTestId("conversation-document").textContent).toBe("new.pdf");
    });
    expect(api.getDocumentConversation).toHaveBeenCalledWith("new.pdf");

    fireEvent.click(screen.getByText("Preview first.pdf"));
    expect(screen.getByRole("dialog").textContent).toContain("Previewing first.pdf");
    expect(screen.getByTestId("selected-document").textContent).toBe("new.pdf");
  });

  it("restores isolated histories and sends questions with the exact filename filter", async () => {
    configureDefaultApi();
    api.getDocumentConversation.mockImplementation(async (filename) =>
      conversation(filename, [
        { id: `prior-${filename}`, role: "user", text: `History ${filename}` },
      ]),
    );
    render(<App />);

    fireEvent.click(await screen.findByText("Open first.pdf"));
    expect(await screen.findByText("History first.pdf")).toBeTruthy();
    fireEvent.click(screen.getByText("Ask test question"));

    await waitFor(() => {
      expect(api.askQuestion).toHaveBeenCalledWith(
        "What does it say?",
        "first.pdf",
      );
    });
    await screen.findByText("A grounded answer. [Source: first.pdf, page 1]");

    fireEvent.click(screen.getByText("Open second.pdf"));
    expect(await screen.findByText("History second.pdf")).toBeTruthy();
    expect(screen.queryByText("History first.pdf")).toBeNull();
    fireEvent.click(screen.getByText("Open first.pdf"));
    expect(await screen.findByText("History first.pdf")).toBeTruthy();
  });

  it("restores the selected document conversation after refresh", async () => {
    configureDefaultApi();
    localStorage.setItem("documind-active-document", "second.pdf");
    api.getDocumentConversation.mockResolvedValue(
      conversation("second.pdf", [
        { id: "stored-message", role: "user", text: "Restored after refresh" },
      ]),
    );

    render(<App />);

    expect(await screen.findByText("Restored after refresh")).toBeTruthy();
    expect(api.getDocumentConversation).toHaveBeenCalledWith("second.pdf");
    expect(screen.getByTestId("selected-document").textContent).toBe("second.pdf");
  });

  it("persists and restores the theme preference", async () => {
    configureDefaultApi();
    render(<App />);
    await screen.findByText("Open first.pdf");
    fireEvent.click(screen.getByText("Toggle theme"));

    await waitFor(() => {
      expect(document.documentElement.dataset.theme).toBe("dark");
      expect(localStorage.getItem("documind-theme")).toBe("dark");
    });
  });

  it("initializes with the previously selected dark theme", async () => {
    configureDefaultApi();
    localStorage.setItem("documind-theme", "dark");

    render(<App />);

    await screen.findByText("Open first.pdf");
    expect(screen.getByTestId("theme").textContent).toBe("dark");
    expect(document.documentElement.dataset.theme).toBe("dark");
  });

  it("clears the active conversation when its document is deleted", async () => {
    configureDefaultApi();
    render(<App />);
    fireEvent.click(await screen.findByText("Open first.pdf"));
    await screen.findByTestId("conversation-document");
    fireEvent.click(screen.getByText("Delete first.pdf"));

    await waitFor(() => {
      expect(api.deleteDocument).toHaveBeenCalledWith("first.pdf");
      expect(screen.getByTestId("selected-document").textContent).toBe("none");
    });
  });
});
