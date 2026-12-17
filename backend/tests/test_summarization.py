import unittest
from unittest.mock import Mock

from app.gemini_service import GeminiServiceError
from app.summarization import (
    DocumentSummarizationError,
    summarize_document,
)
from app.vector_store import DocumentChunk


class DocumentSummarizationTests(unittest.TestCase):
    @staticmethod
    def chunk(
        index: int,
        text: str,
        page: int,
    ) -> DocumentChunk:
        return DocumentChunk(
            id=f"chunk-{index}",
            text=text,
            filename="policy.pdf",
            page_number=page,
            chunk_index=index,
        )

    def test_short_document_is_summarised_with_facts_and_pages(self) -> None:
        summary_function = Mock(
            return_value=(
                "**Overview:** The policy establishes a 30-day return period.\n"
                "**Key points:**\n- Customers have 30 days. [Source: policy.pdf, page 2]\n"
                "**Sources:** [Source: policy.pdf, page 2]"
            )
        )

        result = summarize_document(
            [self.chunk(1, "Returns are accepted within 30 days.", 2),
             self.chunk(0, "The policy begins on 1 January 2026.", 1)],
            summary_function,
        )

        self.assertEqual(result.filename, "policy.pdf")
        self.assertEqual(result.chunk_count, 2)
        self.assertEqual(result.page_numbers, (1, 2))
        self.assertIn("30-day", result.summary)
        call_context = summary_function.call_args.args[1]
        self.assertLess(call_context.index("1 January 2026"), call_context.index("30 days"))
        self.assertIn("[Source: policy.pdf, page 1]", call_context)
        self.assertIn("[Source: policy.pdf, page 2]", call_context)

    def test_long_document_uses_hierarchical_intermediate_summaries(self) -> None:
        def generate_summary(_filename: str, prompt: str) -> str:
            if "Synthesize these intermediate summaries" in prompt:
                return (
                    "**Overview:** The plan covers growth to 2027.\n"
                    "**Key points:**\n- 15% increase\n- 300 staff\n"
                    "**Important details:** Approved for 2027."
                )
            return "Section summary: 15% increase and a 2027 deadline."

        summary_function = Mock(side_effect=generate_summary)
        chunks = [
            self.chunk(index, f"Page {index + 1} " + "important detail " * 50, index // 20 + 1)
            for index in range(100)
        ]

        result = summarize_document(chunks, summary_function)

        self.assertGreater(summary_function.call_count, 2)
        final_context = summary_function.call_args_list[-1].args[1]
        self.assertIn("[Section 1]", final_context)
        self.assertIn("[Section 2]", final_context)
        self.assertIn("15% increase", result.summary)

    def test_overlapping_chunk_text_is_deduplicated_before_gemini(self) -> None:
        summary_function = Mock(return_value="A concise summary.")
        overlap = "the deadline is 2027"

        summarize_document(
            [
                self.chunk(0, f"Work begins. {overlap}", 1),
                self.chunk(1, f"{overlap} on 1 January.", 2),
            ],
            summary_function,
        )

        context = summary_function.call_args.args[1]
        self.assertEqual(context.count("the deadline is 2027"), 1)
        self.assertIn("on 1 January", context)

    def test_rejects_empty_chunks_and_duplicate_indexes(self) -> None:
        with self.assertRaises(DocumentSummarizationError):
            summarize_document([], Mock())

        duplicate = [
            self.chunk(0, "First", 1),
            self.chunk(0, "Second", 2),
        ]
        with self.assertRaises(DocumentSummarizationError):
            summarize_document(duplicate, Mock())

    def test_translates_gemini_failures(self) -> None:
        summary_function = Mock(
            side_effect=GeminiServiceError("Gemini unavailable")
        )

        with self.assertRaises(DocumentSummarizationError) as raised:
            summarize_document(
                [self.chunk(0, "Document text", 1)],
                summary_function,
            )

        self.assertIsInstance(raised.exception.__cause__, GeminiServiceError)


if __name__ == "__main__":
    unittest.main()
