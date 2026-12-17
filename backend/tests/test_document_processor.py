import unittest
from io import BytesIO

import pymupdf
from docx import Document

from app.document_processor import (
    DocumentProcessingError,
    EmptyDocumentError,
    ExtractedPage,
    UnsupportedDocumentTypeError,
    extract_document,
)


def make_pdf(*page_texts: str) -> bytes:
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def make_docx() -> bytes:
    document = Document()
    document.add_paragraph("Introduction")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    document.add_paragraph("Conclusion")
    data = BytesIO()
    document.save(data)
    return data.getvalue()


class ExtractDocumentTests(unittest.TestCase):
    def test_pdf_text_keeps_one_based_page_numbers_and_blank_pages(self) -> None:
        pages = extract_document(make_pdf("First page", "", "Third page"), "report.PDF")

        self.assertEqual(
            pages,
            [
                ExtractedPage(page_number=1, text="First page"),
                ExtractedPage(page_number=2, text=""),
                ExtractedPage(page_number=3, text="Third page"),
            ],
        )

    def test_docx_extracts_paragraphs_and_tables_in_document_order(self) -> None:
        pages = extract_document(make_docx(), "report.docx")

        self.assertEqual(len(pages), 1)
        self.assertIsNone(pages[0].page_number)
        self.assertEqual(
            pages[0].text,
            "Introduction\nName | Value\nConclusion",
        )

    def test_txt_extracts_utf8_text_without_a_page_number(self) -> None:
        pages = extract_document(
            b"\xef\xbb\xbf  Plain text document.\r\nSecond line.  ",
            "report.txt",
        )

        self.assertEqual(
            pages,
            [
                ExtractedPage(
                    page_number=None,
                    text="Plain text document.\r\nSecond line.",
                )
            ],
        )

    def test_txt_rejects_non_utf8_and_empty_content(self) -> None:
        with self.assertRaises(DocumentProcessingError):
            extract_document(b"\xff", "report.txt")
        with self.assertRaises(EmptyDocumentError):
            extract_document(b"  \r\n ", "blank.txt")

    def test_rejects_unsupported_extensions(self) -> None:
        with self.assertRaises(UnsupportedDocumentTypeError):
            extract_document(b"data", "report.csv")

    def test_rejects_malformed_documents(self) -> None:
        with self.assertRaises(DocumentProcessingError):
            extract_document(b"not a pdf", "report.pdf")
        with self.assertRaises(DocumentProcessingError):
            extract_document(b"not a docx", "report.docx")

    def test_rejects_documents_with_no_extractable_text(self) -> None:
        with self.assertRaises(EmptyDocumentError):
            extract_document(make_pdf(""), "blank.pdf")

        empty_docx = Document()
        data = BytesIO()
        empty_docx.save(data)
        with self.assertRaises(EmptyDocumentError):
            extract_document(data.getvalue(), "blank.docx")

    def test_rejects_empty_uploads(self) -> None:
        with self.assertRaises(DocumentProcessingError):
            extract_document(b"", "report.pdf")

    def test_validates_input_types(self) -> None:
        with self.assertRaises(TypeError):
            extract_document(bytearray(b"data"), "report.pdf")
        with self.assertRaises(TypeError):
            extract_document(b"data", None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
