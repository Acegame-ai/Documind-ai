"""Orchestrate retrieval and grounded answer generation."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable

from app.embeddings import generate_embeddings
from app.gemini_service import (
    GeminiConfigurationError,
    GeminiServiceError,
    RetrievedContext,
    generate_answer,
)
from app.vector_store import RetrievedChunk, VectorStore, VectorStoreBackend


DEFAULT_RESULT_COUNT = 5
NO_DOCUMENTS_ANSWER = "No documents have been uploaded yet."
NO_RELEVANT_CHUNKS_ANSWER = (
    "I couldn't find relevant information in the uploaded documents."
)
_SOURCE_CITATION_PATTERN = re.compile(
    r"\[\s*source\s*:[^\]\r\n]*\]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RAGSource:
    """A source filename and the retrieved pages used for an answer."""

    filename: str
    page_numbers: tuple[int, ...]


@dataclass(frozen=True)
class RetrievedPassage:
    """A retrieved passage with its original source information."""

    chunk_id: str
    text: str
    filename: str
    page_number: int | None
    distance: float | None


@dataclass(frozen=True)
class RAGResponse:
    """The answer and source material used to generate it."""

    answer: str
    sources: tuple[RAGSource, ...]
    passages: tuple[RetrievedPassage, ...]


class RAGPipelineError(RuntimeError):
    """Raised when a pipeline stage cannot produce a valid grounded result."""


EmbeddingFunction = Callable[[Sequence[str]], list[list[float]]]
AnswerFunction = Callable[[str, Sequence[RetrievedContext]], str]


class RAGPipeline:
    """Connect query embedding, ChromaDB retrieval, and Gemini generation."""

    def __init__(
        self,
        vector_store: VectorStoreBackend | None = None,
        embedding_function: EmbeddingFunction | None = None,
        answer_function: AnswerFunction | None = None,
    ) -> None:
        self._vector_store = (
            vector_store if vector_store is not None else VectorStore()
        )
        self._embedding_function = (
            embedding_function
            if embedding_function is not None
            else generate_embeddings
        )
        self._answer_function = (
            answer_function if answer_function is not None else generate_answer
        )

    def answer_question(
        self,
        question: str,
        filename_filter: str | None = None,
        n_results: int = DEFAULT_RESULT_COUNT,
    ) -> RAGResponse:
        """Retrieve relevant passages and answer using those passages only."""
        if not isinstance(question, str):
            raise TypeError("question must be a string.")
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question must not be empty.")
        if filename_filter is not None:
            if not isinstance(filename_filter, str):
                raise TypeError("filename_filter must be a string or None.")
            if not filename_filter.strip():
                raise ValueError("filename_filter must not be empty.")
        if not isinstance(n_results, int) or isinstance(n_results, bool):
            raise TypeError("n_results must be an integer.")
        if n_results <= 0:
            raise ValueError("n_results must be greater than zero.")

        embeddings = self._embedding_function([normalized_question])
        if not isinstance(embeddings, Sequence) or len(embeddings) != 1:
            raise RAGPipelineError(
                "The embedding service did not return one query embedding."
            )
        query_embedding = embeddings[0]
        if not isinstance(query_embedding, Sequence) or not query_embedding:
            raise RAGPipelineError("The query embedding is empty or invalid.")

        chunks = self._vector_store.search(
            query_embedding=query_embedding,
            n_results=n_results,
            filename_filter=filename_filter,
        )
        if not chunks:
            answer = (
                NO_DOCUMENTS_ANSWER
                if self._vector_store.count_chunks() == 0
                else NO_RELEVANT_CHUNKS_ANSWER
            )
            return RAGResponse(
                answer=answer,
                sources=(),
                passages=(),
            )

        passages, sources = _build_sources_and_passages(chunks)
        try:
            generated_answer = self._answer_function(normalized_question, chunks)
        except (GeminiConfigurationError, GeminiServiceError) as error:
            raise RAGPipelineError(
                "The answer service could not generate a response."
            ) from error

        if not isinstance(generated_answer, str) or not generated_answer.strip():
            raise RAGPipelineError("The answer service returned an empty response.")

        answer = _remove_unretrieved_citations(
            generated_answer.strip(),
            passages,
        )
        if not answer:
            raise RAGPipelineError(
                "The answer contained no text after removing unsupported citations."
            )
        return RAGResponse(answer=answer, sources=sources, passages=passages)


def _build_sources_and_passages(
    chunks: Sequence[RetrievedChunk],
) -> tuple[tuple[RetrievedPassage, ...], tuple[RAGSource, ...]]:
    passages: list[RetrievedPassage] = []
    source_pages: dict[str, list[int]] = {}

    for chunk in chunks:
        if not isinstance(chunk, RetrievedChunk):
            raise RAGPipelineError("The vector store returned an invalid chunk.")
        if not isinstance(chunk.metadata, Mapping):
            raise RAGPipelineError(
                "A retrieved chunk is missing its source metadata."
            )
        filename = chunk.metadata.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            raise RAGPipelineError(
                "A retrieved chunk is missing its source filename."
            )
        if not isinstance(chunk.text, str) or not chunk.text.strip():
            raise RAGPipelineError("The vector store returned an empty passage.")

        page_number = chunk.metadata.get("page_number")
        if page_number is not None and (
            not isinstance(page_number, int)
            or isinstance(page_number, bool)
            or page_number <= 0
        ):
            raise RAGPipelineError(
                "A retrieved chunk has an invalid source page number."
            )

        filename = filename.strip()
        passages.append(
            RetrievedPassage(
                chunk_id=chunk.id,
                text=chunk.text,
                filename=filename,
                page_number=page_number,
                distance=chunk.distance,
            )
        )
        pages = source_pages.setdefault(filename, [])
        if page_number is not None and page_number not in pages:
            pages.append(page_number)

    sources = tuple(
        RAGSource(filename=filename, page_numbers=tuple(sorted(pages)))
        for filename, pages in source_pages.items()
    )
    return tuple(passages), sources


def _remove_unretrieved_citations(
    answer: str,
    passages: Sequence[RetrievedPassage],
) -> str:
    valid_citations = {
        _format_citation(passage.filename, passage.page_number)
        for passage in passages
    }

    def keep_if_retrieved(match: re.Match[str]) -> str:
        citation = match.group(0)
        return citation if citation in valid_citations else ""

    cleaned = _SOURCE_CITATION_PATTERN.sub(keep_if_retrieved, answer)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _format_citation(filename: str, page_number: int | None) -> str:
    reference = f"[Source: {filename}"
    if page_number is not None:
        reference += f", page {page_number}"
    return f"{reference}]"


__all__ = [
    "DEFAULT_RESULT_COUNT",
    "RAGPipeline",
    "RAGPipelineError",
    "RAGResponse",
    "RAGSource",
    "RetrievedPassage",
]
