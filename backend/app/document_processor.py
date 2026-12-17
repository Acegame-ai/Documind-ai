"""Extract searchable text from PDF, DOCX, and TXT documents."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import pymupdf
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph


class DocumentProcessingError(ValueError):
    """Raised when a supported document cannot be processed."""


class UnsupportedDocumentTypeError(DocumentProcessingError):
    """Raised when a document's file extension is not supported."""


class EmptyDocumentError(DocumentProcessingError):
    """Raised when a document contains no extractable text."""


@dataclass(frozen=True)
class ExtractedPage:
    """A text-bearing document unit and its source page, if available."""

    page_number: int | None
    text: str


def extract_document(file_bytes: bytes, filename: str) -> list[ExtractedPage]:
    """Extract text from a PDF, DOCX, or TXT byte string.

    PDF page numbers are one-based. DOCX and TXT pagination is layout-dependent,
    so each complete document is returned as one unit with ``page_number=None``.
    """
    if not isinstance(file_bytes, bytes):
        raise TypeError("file_bytes must be bytes.")
    if not isinstance(filename, str):
        raise TypeError("filename must be a string.")
    if not filename or not filename.strip():
        raise ValueError("filename must not be empty.")
    if not file_bytes:
        raise DocumentProcessingError("The uploaded document is empty.")

    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        return _extract_pdf(file_bytes)
    if extension == ".docx":
        return _extract_docx(file_bytes)
    if extension == ".txt":
        return _extract_txt(file_bytes)
    raise UnsupportedDocumentTypeError(
        "Unsupported document type. Please provide a PDF, DOCX, or TXT file."
    )


def _extract_pdf(file_bytes: bytes) -> list[ExtractedPage]:
    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except pymupdf.FileDataError as error:
        raise DocumentProcessingError(
            "The PDF is invalid or damaged and could not be opened."
        ) from error

    with document:
        if document.needs_pass:
            raise DocumentProcessingError(
                "Password-protected PDFs are not supported."
            )

        pages = [
            ExtractedPage(page_number=index + 1, text=page.get_text("text").strip())
            for index, page in enumerate(document)
        ]

    if not any(page.text for page in pages):
        raise EmptyDocumentError(
            "No extractable text was found in the PDF. Scanned PDFs require OCR."
        )
    return pages


def _extract_docx(file_bytes: bytes) -> list[ExtractedPage]:
    try:
        document = Document(BytesIO(file_bytes))
    except (BadZipFile, PackageNotFoundError) as error:
        raise DocumentProcessingError(
            "The DOCX is invalid or damaged and could not be opened."
        ) from error

    blocks: list[str] = []
    for element in document.element.body.iterchildren():
        if isinstance(element, CT_P):
            text = Paragraph(element, document).text.strip()
            if text:
                blocks.append(text)
        elif isinstance(element, CT_Tbl):
            table = Table(element, document)
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    blocks.append(" | ".join(cells))

    text = "\n".join(blocks).strip()
    if not text:
        raise EmptyDocumentError("No extractable text was found in the DOCX.")
    return [ExtractedPage(page_number=None, text=text)]


def _extract_txt(file_bytes: bytes) -> list[ExtractedPage]:
    try:
        text = file_bytes.decode("utf-8-sig").strip()
    except UnicodeDecodeError as error:
        raise DocumentProcessingError(
            "The TXT file must use UTF-8 encoding."
        ) from error

    if not text:
        raise EmptyDocumentError("No extractable text was found in the TXT file.")
    return [ExtractedPage(page_number=None, text=text)]
