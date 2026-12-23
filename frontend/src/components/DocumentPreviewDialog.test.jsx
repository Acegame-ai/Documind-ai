import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";

const api = vi.hoisted(() => ({
  getDocumentDownloadBlob: vi.fn(),
  getDocumentPreviewBlob: vi.fn(),
  getDocumentDownloadUrl: vi.fn(
    (filename) =>
      `http://127.0.0.1:8000/documents/${encodeURIComponent(filename)}/download`,
  ),
  getDocumentPreviewText: vi.fn(),
  getDocumentPreviewUrl: vi.fn(
    (filename) =>
      `http://127.0.0.1:8000/documents/${encodeURIComponent(filename)}/preview`,
  ),
}));

vi.mock("../lib/api.js", () => api);

import DocumentPreviewDialog from "./DocumentPreviewDialog.jsx";

const documents = [
  { filename: "notes.docx" },
  { filename: "research.pdf" },
  { filename: "summary.txt" },
];

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

beforeEach(() => {
  api.getDocumentPreviewBlob.mockResolvedValue(
    new Blob(["pdf"], { type: "application/pdf" }),
  );
  vi.stubGlobal("URL", {
    ...URL,
    createObjectURL: vi.fn(() => "blob:authenticated-preview"),
    revokeObjectURL: vi.fn(),
  });
});

describe("DocumentPreviewDialog", () => {
  it("shows extracted DOCX text and links to the original download", async () => {
    api.getDocumentPreviewText.mockResolvedValue(
      "A readable paragraph from the document.",
    );
    render(
      <DocumentPreviewDialog
        filename="notes.docx"
        documents={documents}
        onNavigate={vi.fn()}
        onClose={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(
        document.querySelector(".reader-text")?.textContent,
      ).toBe("A readable paragraph from the document.");
    });
    expect(api.getDocumentPreviewText).toHaveBeenCalledWith("notes.docx");
    expect(
      screen.getByRole("button", { name: "Download original" }),
    ).toBeTruthy();
    expect(screen.getByText("DOCX · Extracted text")).toBeTruthy();
  });

  it("embeds PDFs and navigates to another library document", async () => {
    api.getDocumentPreviewText.mockResolvedValue("Plain text preview.");
    const onNavigate = vi.fn();
    const onClose = vi.fn();
    const { rerender } = render(
      <DocumentPreviewDialog
        filename="research.pdf"
        documents={documents}
        onNavigate={onNavigate}
        onClose={onClose}
      />,
    );

    await waitFor(() => {
      expect(
        screen.getByTitle("PDF preview: research.pdf").getAttribute("src"),
      ).toBe("blob:authenticated-preview");
    });
    expect(api.getDocumentPreviewText).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Next document" }));
    expect(onNavigate).toHaveBeenCalledWith("summary.txt");
    rerender(
      <DocumentPreviewDialog
        filename="summary.txt"
        documents={documents}
        onNavigate={onNavigate}
        onClose={onClose}
      />,
    );
    await screen.findByText("Plain text preview.");

    fireEvent.click(screen.getByRole("button", { name: "Close preview" }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("shows preview errors instead of a blank reader", async () => {
    api.getDocumentPreviewText.mockRejectedValue(
      new Error("The original file is unavailable."),
    );
    render(
      <DocumentPreviewDialog
        filename="summary.txt"
        documents={documents}
        onNavigate={vi.fn()}
        onClose={vi.fn()}
      />,
    );

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("The original file is unavailable.");
  });
});
