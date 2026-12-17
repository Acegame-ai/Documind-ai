"""Persist and safely resolve uploaded original documents."""

import os
import uuid
from pathlib import Path


DOCUMENT_STORAGE_DIRECTORY_ENV = "DOCUMENT_STORAGE_DIRECTORY"
DEFAULT_DOCUMENT_STORAGE_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "uploads"
)
SUPPORTED_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt"}
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}


class DocumentStorageError(RuntimeError):
    """Raised when original document storage cannot complete an operation."""


class InvalidDocumentFilename(ValueError):
    """Raised when a filename is not a safe supported document name."""


class StoredDocumentNotFound(FileNotFoundError):
    """Raised when a stored original document does not exist."""


class DocumentStorage:
    """Store originals under one configured directory without accepting paths."""

    def __init__(
        self,
        storage_directory: str | Path | None = None,
    ) -> None:
        configured_directory = storage_directory
        if configured_directory is None:
            configured_directory = os.environ.get(
                DOCUMENT_STORAGE_DIRECTORY_ENV
            )
        if configured_directory is None:
            configured_directory = DEFAULT_DOCUMENT_STORAGE_DIRECTORY
        if not str(configured_directory).strip():
            raise ValueError("storage_directory must not be empty.")

        try:
            self.directory = Path(configured_directory).expanduser().resolve()
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise DocumentStorageError(
                "Could not initialize original document storage."
            ) from error

    @staticmethod
    def validate_filename(filename: str) -> None:
        """Reject path syntax and names unsafe for supported filesystems."""
        if not isinstance(filename, str):
            raise TypeError("filename must be a string.")
        if (
            not filename
            or filename != filename.strip()
            or filename in {".", ".."}
            or len(filename) > 255
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or any(ord(character) < 32 for character in filename)
            or filename.endswith((" ", "."))
        ):
            raise InvalidDocumentFilename("Invalid document filename.")

        path = Path(filename)
        if (
            path.name != filename
            or path.suffix.lower() not in SUPPORTED_DOCUMENT_EXTENSIONS
            or path.stem.upper() in _WINDOWS_RESERVED_NAMES
        ):
            raise InvalidDocumentFilename("Invalid document filename.")

    def save(self, filename: str, content: bytes) -> Path:
        """Atomically persist an uploaded original and return its safe path."""
        self._validate_content(content)
        destination = self._path_for(filename)
        temporary_path = self.directory / f".documind-{uuid.uuid4().hex}.tmp"

        try:
            with temporary_path.open("xb") as temporary_file:
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, destination)
        except OSError as error:
            raise DocumentStorageError(
                "Could not save the original document."
            ) from error
        finally:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as error:
                raise DocumentStorageError(
                    "Could not clean up temporary document storage."
                ) from error

        return destination

    def get_path(self, filename: str) -> Path:
        """Return a path only for an existing regular file inside storage."""
        path = self._path_for(filename)
        try:
            is_file = path.is_file()
        except OSError as error:
            raise DocumentStorageError(
                "Could not access the original document."
            ) from error
        if not is_file:
            raise StoredDocumentNotFound(filename)
        return path

    def read_bytes(self, filename: str) -> bytes:
        """Read a stored original without resolving user-controlled paths."""
        path = self.get_path(filename)
        try:
            return path.read_bytes()
        except OSError as error:
            raise DocumentStorageError(
                "Could not read the original document."
            ) from error

    def delete(self, filename: str) -> None:
        """Remove a stored original; missing originals are already deleted."""
        path = self._path_for(filename)
        try:
            if path.exists():
                path.unlink()
        except OSError as error:
            raise DocumentStorageError(
                "Could not delete the original document."
            ) from error

    def _path_for(self, filename: str) -> Path:
        self.validate_filename(filename)
        candidate = self.directory / filename
        try:
            if candidate.is_symlink():
                raise InvalidDocumentFilename("Invalid document filename.")
            resolved = candidate.resolve(strict=False)
        except OSError as error:
            raise DocumentStorageError(
                "Could not resolve the original document path."
            ) from error

        if resolved.parent != self.directory:
            raise InvalidDocumentFilename("Invalid document filename.")
        return resolved

    @staticmethod
    def _validate_content(content: bytes) -> None:
        if not isinstance(content, bytes):
            raise TypeError("content must be bytes.")
        if not content:
            raise ValueError("content must not be empty.")
