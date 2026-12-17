"""Hierarchical summarisation of complete documents."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.gemini_service import (
    GeminiConfigurationError,
    GeminiServiceError,
)
from app.vector_store import DocumentChunk


MAX_BATCH_CHARACTERS = 12_000


@dataclass(frozen=True)
class DocumentSummary:
    filename: str
    summary: str
    chunk_count: int
    page_numbers: tuple[int, ...]


SummaryFunction = Callable[[str, str], str]


class DocumentSummarizationError(RuntimeError):
    """Raised when a complete-document summary cannot be generated."""


def summarize_document(
    chunks: Sequence[DocumentChunk],
    summary_function: SummaryFunction,
) -> DocumentSummary:
    """Summarise every chunk in order using hierarchical batching."""
    if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)):
        raise TypeError("chunks must be a sequence.")
    if not chunks:
        raise DocumentSummarizationError("The document has no indexed chunks.")

    filename = chunks[0].filename
    if any(chunk.filename != filename for chunk in chunks):
        raise DocumentSummarizationError(
            "All summarisation chunks must belong to one document."
        )

    ordered = sorted(chunks, key=lambda chunk: chunk.chunk_index)
    if len({chunk.chunk_index for chunk in ordered}) != len(ordered):
        raise DocumentSummarizationError("Document chunk indexes are not unique.")

    page_numbers = tuple(
        sorted(
            {
                chunk.page_number
                for chunk in ordered
                if chunk.page_number is not None
            }
        )
    )
    batches = _batch_chunks(ordered)

    if len(batches) == 1:
        summary = _call_summary(summary_function, filename, batches[0])
    else:
        section_summaries: list[str] = []
        for batch_number, batch in enumerate(batches, start=1):
            section = _call_summary(
                summary_function,
                filename,
                batch,
                purpose=(
                    f"Create a detailed fact-preserving intermediate summary "
                    f"for document section {batch_number} of {len(batches)}."
                ),
            )
            section_summaries.append(section)

        combined = "\n\n".join(
            f"[Section {index}]\n{text}"
            for index, text in enumerate(section_summaries, start=1)
        )
        summary = _call_summary(
            summary_function,
            filename,
            combined,
            purpose=(
                "Synthesize these intermediate summaries into the final "
                "moderate-length summary."
            ),
        )

    if not isinstance(summary, str) or not summary.strip():
        raise DocumentSummarizationError("Gemini returned an empty summary.")
    return DocumentSummary(
        filename=filename,
        summary=summary.strip(),
        chunk_count=len(ordered),
        page_numbers=page_numbers,
    )


def _batch_chunks(
    chunks: Sequence[DocumentChunk],
) -> list[list[DocumentChunk]]:
    batches: list[list[DocumentChunk]] = []
    current: list[DocumentChunk] = []
    current_size = 0

    for chunk in chunks:
        chunk_size = len(chunk.text)
        if current and current_size + chunk_size > MAX_BATCH_CHARACTERS:
            batches.append(current)
            current = []
            current_size = 0
        current.append(chunk)
        current_size += chunk_size + 2

    if current:
        batches.append(current)
    return batches


def _call_summary(
    summary_function: SummaryFunction,
    filename: str,
    batch: str | Sequence[DocumentChunk],
    purpose: str | None = None,
) -> str:
    context = batch if isinstance(batch, str) else _format_chunks(batch)
    instruction = purpose or "Create the final summary for the complete document."
    try:
        return summary_function(
            filename,
            f"{instruction}\n\nDocument content:\n{context}",
        )
    except (GeminiConfigurationError, GeminiServiceError) as error:
        raise DocumentSummarizationError(
            "Gemini could not generate the document summary."
        ) from error


def _format_chunks(chunks: Sequence[DocumentChunk]) -> str:
    formatted: list[str] = []
    previous_text = ""
    for chunk in chunks:
        chunk_text = chunk.text.strip()
        chunk_text = _remove_leading_overlap(previous_text, chunk_text)
        reference = f"[Source: {chunk.filename}"
        if chunk.page_number is not None:
            reference += f", page {chunk.page_number}"
        reference += "]"
        formatted.append(f"{reference}\n{chunk_text}")
        previous_text = chunk.text.strip()
    return "\n\n".join(formatted)


def _remove_leading_overlap(previous_text: str, current_text: str) -> str:
    """Remove repeated text carried into a chunk by the chunk overlap."""
    previous_words = previous_text.split()
    current_words = current_text.split()
    maximum = min(25, len(previous_words), len(current_words))

    for overlap in range(maximum, 0, -1):
        if previous_words[-overlap:] == current_words[:overlap]:
            return " ".join(current_words[overlap:]).strip()
    return current_text
