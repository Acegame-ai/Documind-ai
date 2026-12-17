import unittest
from unittest.mock import Mock

from app.gemini_service import GeminiServiceError
from app.rag import (
    DEFAULT_RESULT_COUNT,
    NO_DOCUMENTS_ANSWER,
    NO_RELEVANT_CHUNKS_ANSWER,
    RAGPipeline,
    RAGPipelineError,
    RAGResponse,
    RAGSource,
    RetrievedPassage,
)
from app.vector_store import RetrievedChunk


class RAGPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vector_store = Mock()
        self.embedding_function = Mock(return_value=[[0.1, 0.2, 0.3]])
        self.answer_function = Mock(
            return_value=(
                "The policy is 30 days. [Source: policy.pdf, page 2]"
            )
        )
        self.pipeline = RAGPipeline(
            vector_store=self.vector_store,
            embedding_function=self.embedding_function,
            answer_function=self.answer_function,
        )

    @staticmethod
    def make_chunk(
        filename: str = "policy.pdf",
        page_number: int | None = 2,
        text: str = "Returns are accepted for 30 days.",
        chunk_id: str = "chunk-1",
        distance: float = 0.1,
    ) -> RetrievedChunk:
        metadata: dict[str, str | int] = {"filename": filename}
        if page_number is not None:
            metadata["page_number"] = page_number
        return RetrievedChunk(
            id=chunk_id,
            text=text,
            metadata=metadata,
            distance=distance,
        )

    def test_runs_embedding_retrieval_and_generation_in_order(self) -> None:
        chunk = self.make_chunk()
        self.vector_store.search.return_value = [chunk]

        response = self.pipeline.answer_question("  What is the return period?  ")

        self.embedding_function.assert_called_once_with(["What is the return period?"])
        self.vector_store.search.assert_called_once_with(
            query_embedding=[0.1, 0.2, 0.3],
            n_results=DEFAULT_RESULT_COUNT,
            filename_filter=None,
        )
        self.answer_function.assert_called_once_with(
            "What is the return period?",
            [chunk],
        )
        self.assertEqual(
            response,
            RAGResponse(
                answer="The policy is 30 days. [Source: policy.pdf, page 2]",
                sources=(RAGSource("policy.pdf", (2,)),),
                passages=(
                    RetrievedPassage(
                        chunk_id="chunk-1",
                        text="Returns are accepted for 30 days.",
                        filename="policy.pdf",
                        page_number=2,
                        distance=0.1,
                    ),
                ),
            ),
        )

    def test_applies_filename_filter_and_custom_result_count(self) -> None:
        self.vector_store.search.return_value = [self.make_chunk()]

        self.pipeline.answer_question(
            "Question?",
            filename_filter="policy.pdf",
            n_results=3,
        )

        self.vector_store.search.assert_called_once_with(
            query_embedding=[0.1, 0.2, 0.3],
            n_results=3,
            filename_filter="policy.pdf",
        )

    def test_returns_a_fallback_when_no_documents_or_chunks_are_found(self) -> None:
        self.vector_store.search.return_value = []
        self.vector_store.count_chunks.return_value = 4

        response = self.pipeline.answer_question("Question?")

        self.assertEqual(response.answer, NO_RELEVANT_CHUNKS_ANSWER)
        self.assertEqual(response.sources, ())
        self.assertEqual(response.passages, ())
        self.answer_function.assert_not_called()

    def test_reports_when_no_documents_have_been_uploaded(self) -> None:
        self.vector_store.search.return_value = []
        self.vector_store.count_chunks.return_value = 0

        response = self.pipeline.answer_question("Question?")

        self.assertEqual(response.answer, NO_DOCUMENTS_ANSWER)
        self.assertEqual(response.sources, ())
        self.answer_function.assert_not_called()

    def test_groups_sources_and_keeps_unpaginated_passages(self) -> None:
        self.vector_store.search.return_value = [
            self.make_chunk(page_number=2, chunk_id="page-2"),
            self.make_chunk(page_number=1, chunk_id="page-1"),
            self.make_chunk(
                filename="notes.docx",
                page_number=None,
                chunk_id="docx",
            ),
        ]

        response = self.pipeline.answer_question("Question?")

        self.assertEqual(
            response.sources,
            (
                RAGSource("policy.pdf", (1, 2)),
                RAGSource("notes.docx", ()),
            ),
        )
        self.assertIsNone(response.passages[2].page_number)

    def test_removes_citations_not_supported_by_retrieved_chunks(self) -> None:
        self.vector_store.search.return_value = [self.make_chunk()]
        self.answer_function.return_value = (
            "The policy is 30 days. [Source: fake.pdf, page 9] "
            "[source: other.pdf, page 1] "
            "[Source: policy.pdf, page 2]"
        )

        response = self.pipeline.answer_question("Question?")

        self.assertEqual(
            response.answer,
            "The policy is 30 days. [Source: policy.pdf, page 2]",
        )
        self.assertEqual(
            [source.filename for source in response.sources],
            ["policy.pdf"],
        )

    def test_rejects_empty_question_and_invalid_search_options(self) -> None:
        with self.assertRaises(ValueError):
            self.pipeline.answer_question(" ")
        with self.assertRaises(ValueError):
            self.pipeline.answer_question("Question?", filename_filter=" ")
        with self.assertRaises(ValueError):
            self.pipeline.answer_question("Question?", n_results=0)

        self.embedding_function.assert_not_called()
        self.vector_store.search.assert_not_called()

    def test_surfaces_gemini_failures_without_exposing_credentials(self) -> None:
        self.vector_store.search.return_value = [self.make_chunk()]
        self.answer_function.side_effect = GeminiServiceError(
            "Gemini could not generate an answer."
        )

        with self.assertRaises(RAGPipelineError) as raised:
            self.pipeline.answer_question("Question?")

        self.assertNotIn("api_key", str(raised.exception).lower())
        self.assertIsInstance(raised.exception.__cause__, GeminiServiceError)

    def test_rejects_missing_source_metadata_in_retrieved_chunks(self) -> None:
        self.vector_store.search.return_value = [
            RetrievedChunk(
                id="missing-source",
                text="Some passage",
                metadata={},
                distance=0.1,
            )
        ]

        with self.assertRaises(RAGPipelineError):
            self.pipeline.answer_question("Question?")

        self.answer_function.assert_not_called()

    def test_rejects_invalid_embedding_output(self) -> None:
        self.embedding_function.return_value = []

        with self.assertRaises(RAGPipelineError):
            self.pipeline.answer_question("Question?")

        self.vector_store.search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
