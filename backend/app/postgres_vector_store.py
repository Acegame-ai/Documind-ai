"""Owner-scoped PostgreSQL storage and pgvector retrieval for document chunks."""

import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from typing import Iterator

from psycopg import Connection
from psycopg.types.json import Jsonb

from app.database import DatabaseOperationError, PostgresDatabase
from app.chunking import TextChunk
from app.vector_store import (
    DEFAULT_RESULT_COUNT,
    DocumentChunk,
    RetrievedChunk,
    StoredDocument,
    VectorStore,
    VectorStoreError,
    _validate_embeddings,
)


EMBEDDING_DIMENSION = 384


class PostgresVectorStore:
    """Store vectors for one verified Firebase UID.

    Construct this store only from the UID produced by the authentication
    dependency. The UID is never accepted from an API request payload.
    """

    def __init__(
        self,
        database: PostgresDatabase,
        owner_uid: str,
    ) -> None:
        self.owner_uid = _validate_owner_uid(owner_uid)
        self._database = database

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> list[str]:
        """Atomically replace all chunks for one existing owned document."""
        VectorStore._validate_sequence(chunks, "chunks")
        VectorStore._validate_sequence(embeddings, "embeddings")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return []

        vectors = _validate_embeddings(embeddings)
        if any(len(vector) != EMBEDDING_DIMENSION for vector in vectors):
            raise ValueError(
                f"Embeddings must have exactly {EMBEDDING_DIMENSION} dimensions."
            )
        if len({len(vector) for vector in vectors}) != 1:
            raise ValueError("All embeddings must have the same dimensions.")

        filename = self._validate_chunks(chunks)
        if len({chunk.chunk_index for chunk in chunks}) != len(chunks):
            raise ValueError("Chunk indexes must be unique within a document.")

        ids: list[str] = []
        with self._connection("replace document chunks") as connection:
            document = connection.execute(
                """
                SELECT id
                FROM public.documents
                WHERE owner_uid = %s AND original_filename = %s
                FOR UPDATE
                """,
                (self.owner_uid, filename),
            ).fetchone()
            if document is None:
                raise VectorStoreError(
                    "The document was not found for this authenticated user."
                )
            document_id = document[0]

            connection.execute(
                """
                DELETE FROM public.document_chunks
                WHERE owner_uid = %s AND document_id = %s
                """,
                (self.owner_uid, document_id),
            )
            for chunk, vector in zip(chunks, vectors):
                result = connection.execute(
                    """
                    INSERT INTO public.document_chunks (
                        owner_uid, document_id, content, page_number,
                        chunk_index, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s::extensions.vector, %s)
                    RETURNING id::text
                    """,
                    (
                        self.owner_uid,
                        document_id,
                        chunk.text,
                        chunk.page_number,
                        chunk.chunk_index,
                        _format_vector(vector),
                        Jsonb(chunk.metadata),
                    ),
                ).fetchone()
                if result is None or not isinstance(result[0], str):
                    raise VectorStoreError(
                        "PostgreSQL did not return a stored chunk ID."
                    )
                ids.append(result[0])

        return ids

    def search(
        self,
        query_embedding: Sequence[float],
        n_results: int = DEFAULT_RESULT_COUNT,
        filename_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search only the selected document owned by this user."""
        if not isinstance(n_results, int) or isinstance(n_results, bool):
            raise TypeError("n_results must be an integer.")
        if n_results <= 0:
            raise ValueError("n_results must be greater than zero.")
        if not isinstance(filename_filter, str) or not filename_filter.strip():
            raise ValueError(
                "filename_filter is required for PostgreSQL document search."
            )

        query_vector = _validate_embeddings([query_embedding])[0]
        if len(query_vector) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Query embeddings must have exactly {EMBEDDING_DIMENSION} "
                "dimensions."
            )

        with self._connection("search document chunks") as connection:
            rows = connection.execute(
                """
                SELECT
                    chunks.id::text,
                    chunks.content,
                    chunks.page_number,
                    chunks.chunk_index,
                    chunks.metadata,
                    chunks.embedding OPERATOR(extensions.<=>)
                        %s::extensions.vector AS distance,
                    documents.original_filename
                FROM public.document_chunks AS chunks
                JOIN public.documents AS documents
                  ON documents.id = chunks.document_id
                 AND documents.owner_uid = chunks.owner_uid
                WHERE chunks.owner_uid = %s
                  AND documents.owner_uid = %s
                  AND documents.original_filename = %s
                ORDER BY distance, chunks.id
                LIMIT %s
                """,
                (
                    _format_vector(query_vector),
                    self.owner_uid,
                    self.owner_uid,
                    filename_filter,
                    n_results,
                ),
            ).fetchall()

        return [_parse_retrieved_chunk(row) for row in rows]

    def get_document_chunks(self, filename: str) -> list[DocumentChunk]:
        """Return all chunks for one owned document in source order."""
        _validate_filename(filename)
        with self._connection("retrieve document chunks") as connection:
            rows = connection.execute(
                """
                SELECT chunks.id::text, chunks.content, chunks.page_number,
                       chunks.chunk_index
                FROM public.document_chunks AS chunks
                JOIN public.documents AS documents
                  ON documents.id = chunks.document_id
                 AND documents.owner_uid = chunks.owner_uid
                WHERE chunks.owner_uid = %s
                  AND documents.owner_uid = %s
                  AND documents.original_filename = %s
                ORDER BY chunks.chunk_index
                """,
                (self.owner_uid, self.owner_uid, filename),
            ).fetchall()

        result: list[DocumentChunk] = []
        for row in rows:
            if (
                len(row) != 4
                or not isinstance(row[0], str)
                or not isinstance(row[1], str)
                or not row[1].strip()
                or not _is_valid_page_number(row[2])
                or not isinstance(row[3], int)
                or isinstance(row[3], bool)
                or row[3] < 0
            ):
                raise VectorStoreError(
                    "PostgreSQL returned malformed document chunks."
                )
            result.append(
                DocumentChunk(
                    id=row[0],
                    text=row[1],
                    filename=filename,
                    page_number=row[2],
                    chunk_index=row[3],
                )
            )
        return result

    def delete_document(self, filename: str) -> None:
        """Delete chunks only for the named document owned by this user."""
        _validate_filename(filename)
        with self._connection("delete document chunks") as connection:
            connection.execute(
                """
                DELETE FROM public.document_chunks AS chunks
                USING public.documents AS documents
                WHERE chunks.document_id = documents.id
                  AND chunks.owner_uid = documents.owner_uid
                  AND chunks.owner_uid = %s
                  AND documents.owner_uid = %s
                  AND documents.original_filename = %s
                """,
                (self.owner_uid, self.owner_uid, filename),
            )

    def count_chunks(self) -> int:
        """Count chunks visible to this owner."""
        with self._connection("count document chunks") as connection:
            row = connection.execute(
                """
                SELECT count(*)
                FROM public.document_chunks
                WHERE owner_uid = %s
                """,
                (self.owner_uid,),
            ).fetchone()
        if row is None or not isinstance(row[0], int) or row[0] < 0:
            raise VectorStoreError("PostgreSQL returned an invalid chunk count.")
        return row[0]

    def list_documents(self) -> list[StoredDocument]:
        """List only documents and page metadata belonging to this owner."""
        with self._connection("list documents") as connection:
            rows = connection.execute(
                """
                SELECT documents.original_filename,
                       count(chunks.id),
                       coalesce(
                           array_agg(DISTINCT chunks.page_number)
                               FILTER (WHERE chunks.page_number IS NOT NULL),
                           ARRAY[]::integer[]
                       )
                FROM public.documents AS documents
                LEFT JOIN public.document_chunks AS chunks
                  ON chunks.document_id = documents.id
                 AND chunks.owner_uid = documents.owner_uid
                WHERE documents.owner_uid = %s
                GROUP BY documents.id, documents.original_filename
                ORDER BY documents.original_filename
                """,
                (self.owner_uid,),
            ).fetchall()

        documents: list[StoredDocument] = []
        for row in rows:
            if (
                len(row) != 3
                or not isinstance(row[0], str)
                or not isinstance(row[1], int)
                or row[1] < 0
                or not isinstance(row[2], (list, tuple))
            ):
                raise VectorStoreError(
                    "PostgreSQL returned malformed document metadata."
                )
            pages = row[2]
            if any(not _is_valid_page_number(page) for page in pages):
                raise VectorStoreError(
                    "PostgreSQL returned an invalid document page number."
                )
            documents.append(
                StoredDocument(
                    filename=row[0],
                    chunk_count=row[1],
                    page_numbers=tuple(sorted(set(pages))),
                )
            )
        return documents

    @contextmanager
    def _connection(self, operation: str) -> Iterator[Connection]:
        try:
            with self._database.connection() as connection:
                yield connection
        except DatabaseOperationError as error:
            raise VectorStoreError(
                f"Could not {operation} in PostgreSQL."
            ) from error

    @staticmethod
    def _validate_chunks(chunks: Sequence[TextChunk]) -> str:
        filename: str | None = None
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, TextChunk):
                raise TypeError("chunks must contain only TextChunk objects.")
            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise ValueError("Chunk text must not be empty.")
            _validate_filename(chunk.filename)
            if filename is None:
                filename = chunk.filename
            elif chunk.filename != filename:
                raise ValueError("All chunks must belong to one document.")
            if (
                not isinstance(chunk.chunk_index, int)
                or isinstance(chunk.chunk_index, bool)
                or chunk.chunk_index < 0
            ):
                raise ValueError(
                    f"chunks[{index}].chunk_index must be non-negative."
                )
            if not _is_valid_page_number(chunk.page_number):
                raise ValueError(
                    f"chunks[{index}].page_number must be positive or None."
                )

        if filename is None:
            raise ValueError("At least one document chunk is required.")
        return filename


def _validate_owner_uid(owner_uid: str) -> str:
    if (
        not isinstance(owner_uid, str)
        or not owner_uid.strip()
        or owner_uid != owner_uid.strip()
        or len(owner_uid) > 128
    ):
        raise ValueError("owner_uid must be a non-empty Firebase UID.")
    return owner_uid


def _validate_filename(filename: str) -> None:
    if not isinstance(filename, str):
        raise TypeError("filename must be a string.")
    if not filename.strip():
        raise ValueError("filename must not be empty.")


def _is_valid_page_number(value: object) -> bool:
    return value is None or (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
    )


def _format_vector(vector: Sequence[float]) -> str:
    return "[" + ",".join(repr(value) for value in vector) + "]"


def _parse_retrieved_chunk(row: Sequence[object]) -> RetrievedChunk:
    if len(row) != 7:
        raise VectorStoreError("PostgreSQL returned malformed search results.")
    chunk_id, text, page_number, chunk_index, raw_metadata, distance, filename = row
    if (
        not isinstance(chunk_id, str)
        or not isinstance(text, str)
        or not text.strip()
        or not _is_valid_page_number(page_number)
        or not isinstance(chunk_index, int)
        or isinstance(chunk_index, bool)
        or chunk_index < 0
        or not isinstance(raw_metadata, Mapping)
        or not isinstance(filename, str)
        or not isinstance(distance, (int, float))
        or isinstance(distance, bool)
        or not math.isfinite(float(distance))
    ):
        raise VectorStoreError("PostgreSQL returned malformed search results.")

    metadata = dict(raw_metadata)
    metadata["filename"] = filename
    metadata["chunk_index"] = chunk_index
    if page_number is None:
        metadata.pop("page_number", None)
    else:
        metadata["page_number"] = page_number

    return RetrievedChunk(
        id=chunk_id,
        text=text,
        metadata=metadata,
        distance=float(distance),
    )
