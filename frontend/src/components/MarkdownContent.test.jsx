import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";

import MarkdownContent from "./MarkdownContent.jsx";

afterEach(cleanup);

describe("MarkdownContent", () => {
  it("renders headings, emphasis, lists, quotes, links and citations", () => {
    render(
      <MarkdownContent>
        {`## Findings

The **deadline** is *important*. [Source: policy.pdf, page 4]

- Keep the original figures.
- Include \`inline code\`.

1. First step
2. Second step

> A cited conclusion.

[Read the report](https://example.com/report)`}
      </MarkdownContent>,
    );

    expect(screen.getByRole("heading", { name: "Findings" })).toBeTruthy();
    expect(screen.getByText("deadline").tagName).toBe("STRONG");
    expect(screen.getByText("important").tagName).toBe("EM");
    expect(screen.getAllByRole("list")[0].tagName).toBe("UL");
    expect(screen.getAllByRole("list")[1].tagName).toBe("OL");
    expect(screen.getByText("inline code").tagName).toBe("CODE");
    expect(screen.getByRole("blockquote").textContent).toContain(
      "A cited conclusion.",
    );
    expect(
      screen.getByText((_content, element) =>
        element.tagName === "P" &&
        element.textContent.includes("[Source: policy.pdf, page 4]"),
      ),
    ).toBeTruthy();
    expect(screen.getByRole("link", { name: "Read the report" }).getAttribute("rel"))
      .toBe("noopener noreferrer");
  });

  it("renders fenced code and GFM tables", () => {
    render(
      <MarkdownContent>
        {`~~~js
const answer = 42;
~~~

| Metric | Value |
| --- | ---: |
| Growth | 15% |`}
      </MarkdownContent>,
    );

    expect(screen.getByText("const answer = 42;").closest("pre")).toBeTruthy();
    expect(screen.getByRole("table")).toBeTruthy();
    expect(screen.getByRole("columnheader", { name: "Metric" })).toBeTruthy();
    expect(screen.getByRole("cell", { name: "15%" })).toBeTruthy();
  });

  it("keeps ordinary text readable and does not interpret raw HTML", () => {
    const rawHtml =
      '<img src=x onerror="alert(1)"><script>alert("unsafe")</script>';
    render(
      <MarkdownContent>
        {`Plain text: 2 * 3 = 6\n\n${rawHtml}`}
      </MarkdownContent>,
    );

    expect(screen.getByText("Plain text: 2 * 3 = 6")).toBeTruthy();
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.queryByRole("script")).toBeNull();
    expect(screen.getByText(rawHtml)).toBeTruthy();
  });

  it("does not create links from unsafe URL schemes", () => {
    render(
      <MarkdownContent>
        {"[Run this](javascript:alert%281%29) and [keep this](mailto:team@example.com)."}
      </MarkdownContent>,
    );

    expect(screen.queryByRole("link", { name: "Run this" })).toBeNull();
    expect(screen.getByText("Run this").tagName).toBe("SPAN");
    expect(
      screen.getByRole("link", { name: "keep this" }).getAttribute("href"),
    ).toBe("mailto:team@example.com");
  });
});
