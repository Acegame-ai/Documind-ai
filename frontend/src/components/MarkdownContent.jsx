import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

function isSafeLink(href) {
  if (!href) return false;
  try {
    const url = new URL(href, "https://documind.local");
    return ["http:", "https:", "mailto:"].includes(url.protocol);
  } catch {
    return false;
  }
}

function MarkdownLink({ href, children }) {
  if (!isSafeLink(href)) {
    return <span className="markdown-link-disabled">{children}</span>;
  }
  const isExternal = /^https?:/i.test(href);
  return (
    <a
      href={href}
      {...(isExternal
        ? { target: "_blank", rel: "noopener noreferrer" }
        : {})}
    >
      {children}
    </a>
  );
}

function MarkdownTable({ children }) {
  return (
    <div className="markdown-table-wrap">
      <table>{children}</table>
    </div>
  );
}

export default function MarkdownContent({ children, className = "" }) {
  return (
    <div className={`markdown-content ${className}`.trim()}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        urlTransform={(url) => (isSafeLink(url) ? url : "")}
        components={{
          a: MarkdownLink,
          table: MarkdownTable,
          img: ({ alt }) => (
            <span className="markdown-image-alt">
              {alt ? `[Image: ${alt}]` : "[Image]"}
            </span>
          ),
        }}
      >
        {typeof children === "string" ? children : ""}
      </ReactMarkdown>
    </div>
  );
}
