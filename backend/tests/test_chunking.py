import unittest

from app.chunking import TextChunk, chunk_document
from app.document_processor import ExtractedPage


class ChunkDocumentTests(unittest.TestCase):
    def test_chunks_a_normal_document_without_exceeding_configured_size(self) -> None:
        pages = [ExtractedPage(page_number=1, text="one two three four five six")]

        chunks = chunk_document(pages, "report.pdf", chunk_size=3, chunk_overlap=0)

        self.assertEqual(
            [chunk.text for chunk in chunks],
            ["one two three", "four five six"],
        )
        self.assertTrue(all(len(chunk.text.split()) <= 3 for chunk in chunks))

    def test_short_document_is_returned_as_a_single_chunk(self) -> None:
        pages = [ExtractedPage(page_number=1, text="A short document.")]

        chunks = chunk_document(pages, "short.pdf", chunk_size=10, chunk_overlap=2)

        self.assertEqual(
            chunks,
            [
                TextChunk(
                    text="A short document.",
                    filename="short.pdf",
                    page_number=1,
                    chunk_index=0,
                )
            ],
        )

    def test_long_document_is_split_into_overlapping_chunks(self) -> None:
        words = [f"word{index}" for index in range(11)]
        pages = [ExtractedPage(page_number=2, text=" ".join(words))]

        chunks = chunk_document(pages, "long.pdf", chunk_size=4, chunk_overlap=1)

        self.assertEqual(
            [chunk.text for chunk in chunks],
            [
                "word0 word1 word2 word3",
                "word3 word4 word5 word6",
                "word6 word7 word8 word9",
                "word9 word10",
            ],
        )
        self.assertTrue(all(len(chunk.text.split()) <= 4 for chunk in chunks))

    def test_overlap_zero_and_invalid_overlap_are_handled(self) -> None:
        pages = [ExtractedPage(page_number=1, text="one two three four")]

        self.assertEqual(
            [chunk.text for chunk in chunk_document(
                pages, "report.pdf", chunk_size=2, chunk_overlap=0
            )],
            ["one two", "three four"],
        )
        with self.assertRaises(ValueError):
            chunk_document(pages, "report.pdf", chunk_size=2, chunk_overlap=2)
        with self.assertRaises(ValueError):
            chunk_document(pages, "report.pdf", chunk_size=2, chunk_overlap=-1)

    def test_each_chunk_keeps_its_source_page_and_chromadb_metadata(self) -> None:
        pages = [
            ExtractedPage(page_number=1, text="first page text"),
            ExtractedPage(page_number=2, text="second page text"),
        ]

        chunks = chunk_document(pages, "report.pdf", chunk_size=2, chunk_overlap=0)

        self.assertEqual(
            [(chunk.filename, chunk.page_number, chunk.chunk_index) for chunk in chunks],
            [
                ("report.pdf", 1, 0),
                ("report.pdf", 1, 1),
                ("report.pdf", 2, 2),
                ("report.pdf", 2, 3),
            ],
        )
        self.assertEqual(
            chunks[0].metadata,
            {"filename": "report.pdf", "page_number": 1, "chunk_index": 0},
        )

    def test_unpaginated_and_empty_pages_do_not_create_empty_chunks(self) -> None:
        pages = [
            ExtractedPage(page_number=None, text=""),
            ExtractedPage(page_number=None, text="   !!!   "),
            ExtractedPage(page_number=None, text="DOCX text"),
        ]

        chunks = chunk_document(pages, "report.docx", chunk_size=2, chunk_overlap=0)

        self.assertEqual([chunk.text for chunk in chunks], ["DOCX text"])
        self.assertIsNone(chunks[0].page_number)
        self.assertEqual(
            chunks[0].metadata,
            {"filename": "report.docx", "chunk_index": 0},
        )

    def test_rejects_invalid_chunk_size_and_page_inputs(self) -> None:
        pages = [ExtractedPage(page_number=1, text="some text")]

        with self.assertRaises(ValueError):
            chunk_document(pages, "report.pdf", chunk_size=0)
        with self.assertRaises(TypeError):
            chunk_document(pages, "report.pdf", chunk_size=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            chunk_document(["not a page"], "report.pdf")  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
