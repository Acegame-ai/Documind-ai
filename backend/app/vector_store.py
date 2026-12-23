"""Persistent ChromaDB storage and retrieval for document chunks."""

import hashlib
import json
import math
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import chromadb
from chromadb.api import ClientAPI, Collection

from app.chunking import TextChunk


COLLECTION_NAME = "documind_documents"
PERSIST_DIRECTORY_ENV = "CHROMA_PERSIST_DIRECTORY"
DEFAULT_PERSIST_DIRECTORY = Path(__file__).resolve().parents[1] / "chroma_db"
DEFAULT_RESULT_COUNT = 5

_DATABASE_ERRORS = (chromadb.errors.ChromaError, OSError, sqlite3.Error)


class VectorStoreError(RuntimeError):
    """Raised when a ChromaDB operation fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A stored text chunk returned by a vector similarity search."""

    id: str
    text: str
    metadata: dict[str, object]
    distance: float | None


@dataclass(frozen=True)
class DocumentChunk:
    """A document chunk with the metadata needed for ordered summarisation."""

    id: str
    text: str
    filename: str
    page_number: int | None
    chunk_index: int


@dataclass(frozen=True)
class StoredDocument:
    """A document summarized from its stored chunk metadata."""

    filename: str
    chunk_count: int
    page_numbers: tuple[int, ...]


class VectorStoreBackend(Protocol):
    """Operations shared by local ChromaDB and owner-scoped PostgreSQL."""

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> list[str]: ...

    def search(
        self,
        query_embedding: Sequence[float],
        n_results: int = DEFAULT_RESULT_COUNT,
        filename_filter: str | None = None,
    ) -> list[RetrievedChunk]: ...

    def get_document_chunks(self, filename: str) -> list[DocumentChunk]: ...

    def delete_document(self, filename: str) -> None: ...

    def count_chunks(self) -> int: ...

    def list_documents(self) -> list[StoredDocument]: ...


class VectorStore:
    """Manage a persistent DocuMind AI collection in ChromaDB."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        client: ClientAPI | None = None,
    ) -> None:
        configured_directory = persist_directory
        if configured_directory is None:
            configured_directory = os.environ.get(PERSIST_DIRECTORY_ENV)
        if configured_directory is None:
            configured_directory = DEFAULT_PERSIST_DIRECTORY
        if not str(configured_directory).strip():
            raise ValueError("persist_directory must not be empty.")

        self.persist_directory = Path(configured_directory).expanduser().resolve()
        try:
            if client is None:
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_directory)
                )
            else:
                self._client = client
            self._collection: Collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
        except _DATABASE_ERRORS as error:
            raise VectorStoreError(
                f"Could not open the ChromaDB collection at "
                f"'{self.persist_directory}'."
            ) from error

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> list[str]:
        """Store chunks and their embeddings, updating matching IDs safely."""
        self._validate_sequence(chunks, "chunks")
        self._validate_sequence(embeddings, "embeddings")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return []

        vectors = _validate_embeddings(embeddings)
        if len({len(vector) for vector in vectors}) != 1:
            raise ValueError("All embeddings must have the same dimensions.")

        records: dict[str, tuple[str, dict[str, str | int], list[float]]] = {}
        for chunk, vector in zip(chunks, vectors):
            if not isinstance(chunk, TextChunk):
                raise TypeError("chunks must contain only TextChunk objects.")
            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise ValueError("Chunk text must not be empty.")
            if not isinstance(chunk.filename, str) or not chunk.filename.strip():
                raise ValueError("Chunk filename metadata must not be empty.")
            if (
                not isinstance(chunk.chunk_index, int)
                or isinstance(chunk.chunk_index, bool)
                or chunk.chunk_index < 0
            ):
                raise ValueError("Chunk chunk_index must be a non-negative integer.")
            if chunk.page_number is not None and (
                not isinstance(chunk.page_number, int)
                or isinstance(chunk.page_number, bool)
                or chunk.page_number <= 0
            ):
                raise ValueError(
                    "Chunk page_number must be a positive integer or None."
                )

            metadata = chunk.metadata
            if metadata.get("filename") != chunk.filename:
                raise ValueError(
                    "Each chunk must include its source filename metadata."
                )
            chunk_id = _chunk_id(chunk)
            records[chunk_id] = (chunk.text, metadata, vector)

        ids = list(records)
        try:
            self._collection.upsert(
                ids=ids,
                documents=[record[0] for record in records.values()],
                metadatas=[record[1] for record in records.values()],
                embeddings=[record[2] for record in records.values()],
            )
        except _DATABASE_ERRORS as error:
            raise VectorStoreError(
                "Could not store document chunks in ChromaDB."
            ) from error
        return ids

    def search(
        self,
        query_embedding: Sequence[float],
        n_results: int = DEFAULT_RESULT_COUNT,
        filename_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return the nearest chunks for one already-generated query embedding."""
        if not isinstance(n_results, int) or isinstance(n_results, bool):
            raise TypeError("n_results must be an integer.")
        if n_results <= 0:
            raise ValueError("n_results must be greater than zero.")
        if filename_filter is not None:
            if not isinstance(filename_filter, str):
                raise TypeError("filename_filter must be a string or None.")
            if not filename_filter.strip():
                raise ValueError("filename_filter must not be empty.")

        query_vector = _validate_embeddings([query_embedding])[0]
        try:
            if filename_filter is None:
                result = self._collection.query(
                    query_embeddings=[query_vector],
                    n_results=n_results,
                    include=["documents", "metadatas", "distances"],
                )
            else:
                result = self._collection.query(
                    query_embeddings=[query_vector],
                    n_results=n_results,
                    where={"filename": filename_filter},
                    include=["documents", "metadatas", "distances"],
                )
        except _DATABASE_ERRORS as error:
            raise VectorStoreError(
                "Could not search the ChromaDB collection."
            ) from error

        return _parse_search_results(result)

    def get_document_chunks(self, filename: str) -> list[DocumentChunk]:
        """Get every chunk for a document, ordered by its original chunk index."""
        if not isinstance(filename, str):
            raise TypeError("filename must be a string.")
        if not filename.strip():
            raise ValueError("filename must not be empty.")

        try:
            result = self._collection.get(
                where={"filename": filename},
                include=["documents", "metadatas"],
            )
        except _DATABASE_ERRORS as error:
            raise VectorStoreError(
                f"Could not retrieve chunks for '{filename}'."
            ) from error

        ids = result.get("ids")
        documents = result.get("documents")
        metadatas = result.get("metadatas")
        if not isinstance(ids, list) or not isinstance(documents, list):
            raise VectorStoreError("ChromaDB returned malformed document chunks.")
        if metadatas is not None and not isinstance(metadatas, list):
            raise VectorStoreError("ChromaDB returned malformed chunk metadata.")

        chunks: list[DocumentChunk] = []
        metadata_list = metadatas if isinstance(metadatas, list) else []
        for index, chunk_id in enumerate(ids):
            if not isinstance(chunk_id, str) or index >= len(documents):
                raise VectorStoreError("ChromaDB returned an invalid chunk.")
            text = documents[index]
            metadata = (
                metadata_list[index]
                if index < len(metadata_list)
                else None
            )
            if not isinstance(text, str) or not text.strip():
                raise VectorStoreError("ChromaDB returned an empty document chunk.")
            if not isinstance(metadata, dict):
                raise VectorStoreError("A document chunk is missing metadata.")

            chunk_index = metadata.get("chunk_index")
            if (
                not isinstance(chunk_index, int)
                or isinstance(chunk_index, bool)
                or chunk_index < 0
            ):
                raise VectorStoreError("A document chunk has an invalid chunk_index.")
            page_number = metadata.get("page_number")
            if page_number is not None and (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number <= 0
            ):
                raise VectorStoreError("A document chunk has an invalid page number.")

            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    text=text,
                    filename=filename,
                    page_number=page_number,
                    chunk_index=chunk_index,
                )
            )

        chunks.sort(key=lambda chunk: chunk.chunk_index)
        if len({chunk.chunk_index for chunk in chunks}) != len(chunks):
            raise VectorStoreError("Document chunk indexes are not unique.")
        return chunks

    def delete_document(self, filename: str) -> None:
        """Delete every stored chunk whose source filename matches."""
        if not isinstance(filename, str):
            raise TypeError("filename must be a string.")
        if not filename.strip():
            raise ValueError("filename must not be empty.")

        try:
            self._collection.delete(where={"filename": filename})
        except _DATABASE_ERRORS as error:
            raise VectorStoreError(
                f"Could not delete chunks for '{filename}' from ChromaDB."
            ) from error

    def count_chunks(self) -> int:
        """Return the number of stored chunks in the collection."""
        try:
            count = self._collection.count()
        except _DATABASE_ERRORS as error:
            raise VectorStoreError("Could not count ChromaDB chunks.") from error
        if not isinstance(count, int) or count < 0:
            raise VectorStoreError("ChromaDB returned an invalid chunk count.")
        return count

    def list_documents(self) -> list[StoredDocument]:
        """Group stored chunk metadata into per-document summaries."""
        try:
            result = self._collection.get(include=["metadatas"])
        except _DATABASE_ERRORS as error:
            raise VectorStoreError("Could not list ChromaDB documents.") from error

        metadatas = result.get("metadatas")
        if not isinstance(metadatas, list):
            raise VectorStoreError("ChromaDB returned malformed document metadata.")

        summaries: dict[str, tuple[int, set[int]]] = {}
        for metadata in metadatas:
            if not isinstance(metadata, dict):
                continue
            filename = metadata.get("filename")
            if not isinstance(filename, str) or not filename.strip():
                continue

            filename = filename.strip()
            chunk_count, pages = summaries.setdefault(filename, (0, set()))
            page_number = metadata.get("page_number")
            if (
                isinstance(page_number, int)
                and not isinstance(page_number, bool)
                and page_number > 0
            ):
                pages.add(page_number)
            summaries[filename] = (chunk_count + 1, pages)

        return [
            StoredDocument(
                filename=filename,
                chunk_count=chunk_count,
                page_numbers=tuple(sorted(pages)),
            )
            for filename, (chunk_count, pages) in sorted(summaries.items())
        ]

    @staticmethod
    def _validate_sequence(value: object, name: str) -> None:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError(f"{name} must be a sequence.")


def _chunk_id(chunk: TextChunk) -> str:
    identity = json.dumps(
        [
            chunk.filename,
            chunk.page_number,
            chunk.chunk_index,
            chunk.text,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()


def _validate_embeddings(
    embeddings: Sequence[Sequence[float]],
) -> list[list[float]]:
    VectorStore._validate_sequence(embeddings, "embeddings")
    if not embeddings:
        raise ValueError("At least one embedding is required.")

    vectors: list[list[float]] = []
    for vector_index, embedding in enumerate(embeddings):
        VectorStore._validate_sequence(embedding, f"embeddings[{vector_index}]")
        if not embedding:
            raise ValueError(f"embeddings[{vector_index}] must not be empty.")

        vector: list[float] = []
        for value_index, value in enumerate(embedding):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"embeddings[{vector_index}][{value_index}] must be numeric."
                )
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError("Embedding values must be finite numbers.")
            vector.append(numeric_value)
        vectors.append(vector)
    return vectors


def _parse_search_results(result: dict[str, object]) -> list[RetrievedChunk]:
    result_ids = result.get("ids")
    if not isinstance(result_ids, list) or not result_ids:
        return []

    ids = result_ids[0]
    if not isinstance(ids, list):
        raise VectorStoreError("ChromaDB returned malformed search results.")
    if not ids:
        return []

    documents = _first_result_group(result, "documents")
    metadatas = _first_result_group(result, "metadatas")
    distances = _first_result_group(result, "distances")

    retrieved: list[RetrievedChunk] = []
    for index, chunk_id in enumerate(ids):
        if not isinstance(chunk_id, str):
            raise VectorStoreError("ChromaDB returned a result without a valid ID.")
        if index >= len(documents) or not isinstance(documents[index], str):
            raise VectorStoreError("ChromaDB returned a result without chunk text.")

        metadata = metadatas[index] if index < len(metadatas) else None
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise VectorStoreError("ChromaDB returned malformed chunk metadata.")

        distance = distances[index] if index < len(distances) else None
        if distance is not None and not isinstance(distance, (int, float)):
            raise VectorStoreError("ChromaDB returned a malformed distance value.")

        retrieved.append(
            RetrievedChunk(
                id=chunk_id,
                text=documents[index],
                metadata=metadata,
                distance=float(distance) if distance is not None else None,
            )
        )
    return retrieved


def _first_result_group(result: dict[str, object], key: str) -> list[object]:
    groups = result.get(key)
    if not isinstance(groups, list) or not groups or groups[0] is None:
        return []
    group = groups[0]
    if not isinstance(group, list):
        raise VectorStoreError(f"ChromaDB returned malformed {key}.")
    return group
