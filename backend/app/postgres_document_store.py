"""Owner-scoped document metadata operations for PostgreSQL."""

from dataclasses import dataclass

from app.database import DatabaseOperationError, PostgresDatabase
from app.vector_store import VectorStoreError


class DuplicateDocumentError(RuntimeError):
    """Raised when a user already owns a document with the same filename."""


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    filename: str
    storage_path: str
    file_type: str
    file_size_bytes: int


class PostgresDocumentStore:
    """Create, find, and delete document records for one verified Firebase UID."""

    def __init__(self, database: PostgresDatabase, owner_uid: str) -> None:
        if (
            not isinstance(owner_uid, str)
            or not owner_uid.strip()
            or owner_uid != owner_uid.strip()
            or len(owner_uid) > 128
            or "/" in owner_uid
            or "\\" in owner_uid
        ):
            raise ValueError("owner_uid must be a non-empty Firebase UID.")
        self._database = database
        self.owner_uid = owner_uid

    def create(
        self,
        document_id: str,
        filename: str,
        storage_path: str,
        file_type: str,
        file_size_bytes: int,
    ) -> DocumentRecord:
        """Insert a document row and its profile atomically."""
        if file_type not in {"pdf", "docx", "txt"}:
            raise ValueError("file_type must be pdf, docx, or txt.")
        if not isinstance(file_size_bytes, int) or file_size_bytes <= 0:
            raise ValueError("file_size_bytes must be positive.")
        try:
            with self._database.connection() as connection:
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"{self.owner_uid}:{filename.casefold()}",),
                )
                existing = connection.execute(
                    """
                    SELECT 1 FROM public.documents
                    WHERE owner_uid = %s AND lower(original_filename) = lower(%s)
                    """,
                    (self.owner_uid, filename),
                ).fetchone()
                if existing is not None:
                    raise DuplicateDocumentError(filename)

                connection.execute(
                    """
                    INSERT INTO public.profiles (firebase_uid)
                    VALUES (%s)
                    ON CONFLICT (firebase_uid) DO NOTHING
                    """,
                    (self.owner_uid,),
                )
                row = connection.execute(
                    """
                    INSERT INTO public.documents (
                        id, owner_uid, original_filename, storage_path,
                        file_type, file_size_bytes
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id::text
                    """,
                    (
                        document_id,
                        self.owner_uid,
                        filename,
                        storage_path,
                        file_type,
                        file_size_bytes,
                    ),
                ).fetchone()
                if row is None or not isinstance(row[0], str):
                    raise VectorStoreError(
                        "PostgreSQL did not return a document ID."
                    )
                return DocumentRecord(
                    id=row[0],
                    filename=filename,
                    storage_path=storage_path,
                    file_type=file_type,
                    file_size_bytes=file_size_bytes,
                )
        except DuplicateDocumentError:
            raise
        except DatabaseOperationError as error:
            raise VectorStoreError(
                "Could not create document metadata in PostgreSQL."
            ) from error

    def get_by_filename(self, filename: str) -> DocumentRecord | None:
        """Find a document only within the current verified owner's records."""
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("filename must not be empty.")
        try:
            with self._database.connection() as connection:
                row = connection.execute(
                    """
                    SELECT id::text, original_filename, storage_path, file_type,
                           file_size_bytes
                    FROM public.documents
                    WHERE owner_uid = %s AND original_filename = %s
                    """,
                    (self.owner_uid, filename),
                ).fetchone()
        except DatabaseOperationError as error:
            raise VectorStoreError(
                "Could not retrieve document metadata from PostgreSQL."
            ) from error
        if row is None:
            return None
        if (
            len(row) != 5
            or not all(isinstance(value, str) for value in row[:4])
            or not isinstance(row[4], int)
        ):
            raise VectorStoreError(
                "PostgreSQL returned malformed document metadata."
            )
        return DocumentRecord(*row)

    def delete(self, document_id: str) -> None:
        """Delete an owned document; foreign keys cascade chunks and chats."""
        try:
            with self._database.connection() as connection:
                connection.execute(
                    """
                    DELETE FROM public.documents
                    WHERE owner_uid = %s AND id = %s
                    """,
                    (self.owner_uid, document_id),
                )
        except DatabaseOperationError as error:
            raise VectorStoreError(
                "Could not delete document metadata from PostgreSQL."
            ) from error
