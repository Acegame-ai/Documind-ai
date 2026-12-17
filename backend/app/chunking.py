"""Split extracted document text into metadata-preserving word chunks."""

from dataclasses import dataclass
from typing import Sequence

from app.document_processor import ExtractedPage


@dataclass(frozen=True)
class TextChunk:
    """A chunk of document text with ChromaDB-compatible source metadata."""

    text: str
    filename: str
    page_number: int | None
    chunk_index: int

    @property
    def metadata(self) -> dict[str, str | int]:
        """Return metadata values that can be stored in ChromaDB."""
        values: dict[str, str | int] = {
            "filename": self.filename,
            "chunk_index": self.chunk_index,
        }
        if self.page_number is not None:
            values["page_number"] = self.page_number
        return values


def chunk_document(
    pages: Sequence[ExtractedPage],
    filename: str,
    chunk_size: int = 150,
    chunk_overlap: int = 25,
) -> list[TextChunk]:
    """Split extracted pages into overlapping chunks measured in words.

    Each chunk belongs to a single extracted page, so PDF citations remain
    accurate. DOCX extraction provides one unpaginated unit with no page number.
    """
    if not isinstance(filename, str):
        raise TypeError("filename must be a string.")
    if not filename or not filename.strip():
        raise ValueError("filename must not be empty.")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")
    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
        raise TypeError("chunk_overlap must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be at least zero and smaller than chunk_size."
        )
    if isinstance(pages, (str, bytes)) or not isinstance(pages, Sequence):
        raise TypeError("pages must be a sequence of ExtractedPage objects.")

    chunks: list[TextChunk] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        if not isinstance(page, ExtractedPage):
            raise TypeError("pages must contain only ExtractedPage objects.")

        words = page.text.split()
        for start in range(0, len(words), step):
            text = " ".join(words[start : start + chunk_size])
            if any(character.isalnum() for character in text):
                chunks.append(
                    TextChunk(
                        text=text,
                        filename=filename,
                        page_number=page.page_number,
                        chunk_index=len(chunks),
                    )
                )

    return chunks
