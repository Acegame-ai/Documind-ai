import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";

import Sidebar from "./Sidebar.jsx";

afterEach(cleanup);

describe("Sidebar document actions", () => {
  it("keeps document conversation navigation separate from preview", () => {
    const onSelectDocument = vi.fn();
    const onOpenPreview = vi.fn();
    render(
      <Sidebar
        documents={[
          { filename: "policy.pdf", page_numbers: [1], chunk_count: 2 },
        ]}
        documentState={{ loading: false, error: "" }}
        selectedFilename={null}
        onSelectDocument={onSelectDocument}
        onOpenPreview={onOpenPreview}
        onNewChat={vi.fn()}
        onOpenUpload={vi.fn()}
        onOpenSettings={vi.fn()}
        onDeleteDocument={vi.fn()}
        deletingFilename=""
        backendStatus="online"
        isOpen={false}
        onClose={vi.fn()}
        onRetryDocuments={vi.fn()}
        onSummariseDocument={vi.fn()}
        theme="light"
        onToggleTheme={vi.fn()}
      />,
    );

    fireEvent.click(
      screen.getByRole("button", { name: "Preview policy.pdf" }),
    );
    expect(onOpenPreview).toHaveBeenCalledWith("policy.pdf");
    expect(onSelectDocument).not.toHaveBeenCalled();

    fireEvent.click(
      screen.getByRole("button", {
        name: "Open conversation for policy.pdf",
      }),
    );
    expect(onSelectDocument).toHaveBeenCalledWith("policy.pdf");
  });
});
