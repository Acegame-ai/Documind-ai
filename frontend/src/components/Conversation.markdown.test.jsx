import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";

import Conversation from "./Conversation.jsx";

afterEach(() => {
  cleanup();
  delete Element.prototype.scrollIntoView;
});

describe("Conversation Markdown answers", () => {
  it("renders Gemini Markdown while retaining source citations", () => {
    Element.prototype.scrollIntoView = () => {};
    render(
      <Conversation
        messages={[
          {
            id: "answer",
            role: "assistant",
            response: {
              answer:
                "## Result\n\nThe increase is **15%**. [Source: report.pdf, page 2]",
              sources: [{ filename: "report.pdf", page_numbers: [2] }],
              passages: [],
            },
          },
        ]}
        documents={[]}
        selectedFilename="report.pdf"
        isLoading={false}
        onUpload={() => {}}
        onSelectDocument={() => {}}
      />,
    );

    expect(screen.getByRole("heading", { name: "Result" })).toBeTruthy();
    expect(screen.getByText("15%").tagName).toBe("STRONG");
    expect(
      screen.getByText((_content, element) =>
        element.tagName === "P" &&
        element.textContent.includes("[Source: report.pdf, page 2]"),
      ),
    ).toBeTruthy();
    expect(screen.getByText("p. 2")).toBeTruthy();
  });
});
