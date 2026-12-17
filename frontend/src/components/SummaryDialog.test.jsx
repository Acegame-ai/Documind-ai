import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";

const api = vi.hoisted(() => ({
  summarizeDocument: vi.fn(),
}));

vi.mock("../lib/api.js", () => api);

import SummaryDialog from "./SummaryDialog.jsx";

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  delete globalThis.navigator.clipboard;
});

describe("SummaryDialog", () => {
  it("shows loading, then a successful structured summary", async () => {
    let resolveRequest;
    api.summarizeDocument.mockReturnValue(
      new Promise((resolve) => {
        resolveRequest = resolve;
      }),
    );

    render(
      <SummaryDialog filename="policy.pdf" onClose={vi.fn()} />,
    );

    expect(screen.getByRole("status").textContent).toContain(
      "Reading the whole document",
    );

    resolveRequest({
      filename: "policy.pdf",
      summary: "**Overview:** A clear policy.\n**Key points:**\n- Returns within 30 days.",
      chunk_count: 4,
      page_numbers: [1, 2],
    });

    expect(await screen.findByText("Overview:")).toBeTruthy();
    expect(screen.getByRole("listitem").textContent).toContain(
      "Returns within 30 days.",
    );
    expect(screen.getByText("4 passages read")).toBeTruthy();
    expect(screen.getByText("Pages 1, 2")).toBeTruthy();
  });

  it("shows summarisation errors", async () => {
    api.summarizeDocument.mockRejectedValue(
      new Error("Gemini could not generate the summary."),
    );

    render(
      <SummaryDialog filename="broken.pdf" onClose={vi.fn()} />,
    );

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Couldn’t create the summary");
    expect(alert.textContent).toContain("Gemini could not generate");
  });

  it("copies the summary and updates the button", async () => {
    api.summarizeDocument.mockResolvedValue({
      filename: "notes.txt",
      summary: "**Overview:** Three items were approved.",
      chunk_count: 1,
      page_numbers: [],
    });
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(globalThis.navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });

    render(
      <SummaryDialog filename="notes.txt" onClose={vi.fn()} />,
    );

    fireEvent.click(
      await screen.findByRole("button", { name: "Copy summary" }),
    );
    await screen.findByRole("button", { name: "Copied" });
    expect(writeText).toHaveBeenCalledWith(
      "**Overview:** Three items were approved.",
    );
  });
});
