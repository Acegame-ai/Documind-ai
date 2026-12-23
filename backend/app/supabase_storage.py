"""Private Supabase Storage access for owner-scoped original documents."""

import os
import uuid
from dataclasses import dataclass, field
from urllib.parse import quote, urlsplit

import httpx

from app.document_storage import (
    DocumentStorage,
    DocumentStorageError,
    InvalidDocumentFilename,
    StoredDocumentNotFound,
)


SUPABASE_URL_ENV = "SUPABASE_URL"
SUPABASE_SERVICE_ROLE_KEY_ENV = "SUPABASE_SERVICE_ROLE_KEY"
SUPABASE_STORAGE_BUCKET_ENV = "SUPABASE_STORAGE_BUCKET"
DEFAULT_STORAGE_BUCKET = "documind-private-documents"
MAX_FILENAME_LENGTH = 255


class SupabaseStorageConfigurationError(RuntimeError):
    """Raised when private Supabase Storage is not completely configured."""


@dataclass(frozen=True)
class SupabaseStorageSettings:
    """Private server-side Storage connection configuration."""

    project_url: str
    service_role_key: str = field(repr=False)
    bucket: str = DEFAULT_STORAGE_BUCKET

    @classmethod
    def from_environment(cls) -> "SupabaseStorageSettings":
        project_url = os.environ.get(SUPABASE_URL_ENV, "").strip().rstrip("/")
        service_role_key = os.environ.get(
            SUPABASE_SERVICE_ROLE_KEY_ENV,
            "",
        ).strip()
        bucket = os.environ.get(
            SUPABASE_STORAGE_BUCKET_ENV,
            DEFAULT_STORAGE_BUCKET,
        ).strip()
        parsed_url = urlsplit(project_url)

        if (
            parsed_url.scheme != "https"
            or not parsed_url.netloc
            or parsed_url.username is not None
            or parsed_url.password is not None
            or not service_role_key
            or not bucket
            or "/" in bucket
        ):
            raise SupabaseStorageConfigurationError(
                "Supabase Storage requires a valid HTTPS project URL, "
                "service-role key, and bucket name."
            )

        return cls(
            project_url=project_url,
            service_role_key=service_role_key,
            bucket=bucket,
        )


class SupabaseDocumentStorage:
    """Store private originals with paths scoped to a trusted owner and ID."""

    def __init__(
        self,
        settings: SupabaseStorageSettings,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._client = client or httpx.Client(timeout=30.0)
        self._owns_client = client is None

    @staticmethod
    def validate_filename(filename: str) -> None:
        DocumentStorage.validate_filename(filename)

    @staticmethod
    def object_path(owner_uid: str, document_id: str, filename: str) -> str:
        """Create a non-user-enumerable path under the verified owner's prefix."""
        _validate_owner_uid(owner_uid)
        _validate_document_id(document_id)
        DocumentStorage.validate_filename(filename)
        return f"{owner_uid}/{document_id}/{filename}"

    def save(
        self,
        filename: str,
        content: bytes,
        *,
        owner_uid: str,
        storage_path: str,
        replace: bool = False,
    ) -> str:
        """Upload an original to the configured private bucket."""
        self._validate_object_path(owner_uid, storage_path)
        self._validate_content(content)
        DocumentStorage.validate_filename(filename)
        self._assert_private_bucket()
        headers = self._headers(
            {
                "Content-Type": _media_type(filename),
                "x-upsert": "true" if replace else "false",
            }
        )
        try:
            response = self._client.post(
                self._object_url(storage_path),
                content=content,
                headers=headers,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 409:
                raise DocumentStorageError(
                    "The document storage path already exists."
                ) from None
            raise DocumentStorageError(
                "Could not save the original document to private storage."
            ) from None
        except httpx.RequestError:
            raise DocumentStorageError(
                "Could not reach private document storage."
            ) from None
        return storage_path

    def read_bytes(self, storage_path: str, *, owner_uid: str) -> bytes:
        """Read an original only from the authenticated owner's object prefix."""
        self._validate_object_path(owner_uid, storage_path)
        self._assert_private_bucket()
        try:
            response = self._client.get(
                self._object_url(storage_path),
                headers=self._headers(),
            )
            if response.status_code == 404:
                raise StoredDocumentNotFound("The stored document was not found.")
            response.raise_for_status()
        except StoredDocumentNotFound:
            raise
        except httpx.HTTPStatusError:
            raise DocumentStorageError(
                "Could not read the original document from private storage."
            ) from None
        except httpx.RequestError:
            raise DocumentStorageError(
                "Could not reach private document storage."
            ) from None
        if not response.content:
            raise DocumentStorageError(
                "Private storage returned an empty original document."
            )
        return response.content

    def delete(self, storage_path: str, *, owner_uid: str) -> None:
        """Delete an original only from the authenticated owner's object prefix."""
        self._validate_object_path(owner_uid, storage_path)
        self._assert_private_bucket()
        try:
            response = self._client.delete(
                self._object_url(storage_path),
                headers=self._headers(),
            )
            if response.status_code == 404:
                return
            response.raise_for_status()
        except httpx.HTTPStatusError:
            raise DocumentStorageError(
                "Could not delete the original document from private storage."
            ) from None
        except httpx.RequestError:
            raise DocumentStorageError(
                "Could not reach private document storage."
            ) from None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _object_url(self, storage_path: str) -> str:
        encoded_bucket = quote(self._settings.bucket, safe="")
        encoded_path = quote(storage_path, safe="/")
        return (
            f"{self._settings.project_url}/storage/v1/object/"
            f"{encoded_bucket}/{encoded_path}"
        )

    def _assert_private_bucket(self) -> None:
        bucket_url = (
            f"{self._settings.project_url}/storage/v1/bucket/"
            f"{quote(self._settings.bucket, safe='')}"
        )
        try:
            response = self._client.get(
                bucket_url,
                headers=self._headers(),
            )
            response.raise_for_status()
            bucket_info = response.json()
        except (httpx.HTTPStatusError, httpx.RequestError, ValueError):
            raise DocumentStorageError(
                "Could not verify private document storage configuration."
            ) from None
        if not isinstance(bucket_info, dict) or bucket_info.get("public") is not False:
            raise DocumentStorageError(
                "The configured document storage bucket must be private."
            )

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._settings.service_role_key}",
            "apikey": self._settings.service_role_key,
        }
        if extra:
            headers.update(extra)
        return headers

    @staticmethod
    def _validate_content(content: bytes) -> None:
        if not isinstance(content, bytes):
            raise TypeError("content must be bytes.")
        if not content:
            raise ValueError("content must not be empty.")

    @staticmethod
    def _validate_object_path(owner_uid: str, storage_path: str) -> None:
        _validate_owner_uid(owner_uid)
        if not isinstance(storage_path, str):
            raise InvalidDocumentFilename("Invalid document storage path.")
        parts = storage_path.split("/")
        if (
            len(parts) != 3
            or parts[0] != owner_uid
            or "\\" in storage_path
            or any(ord(character) < 32 for character in storage_path)
        ):
            raise InvalidDocumentFilename("Invalid document storage path.")
        _validate_document_id(parts[1])
        DocumentStorage.validate_filename(parts[2])


def _validate_owner_uid(owner_uid: str) -> None:
    if (
        not isinstance(owner_uid, str)
        or not owner_uid.strip()
        or owner_uid != owner_uid.strip()
        or len(owner_uid) > 128
        or "/" in owner_uid
        or "\\" in owner_uid
    ):
        raise ValueError("owner_uid must be a non-empty Firebase UID.")


def _validate_document_id(document_id: str) -> None:
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must not be empty.")
    try:
        uuid.UUID(document_id)
    except (ValueError, AttributeError) as error:
        raise ValueError("document_id must be a UUID.") from error


def _media_type(filename: str) -> str:
    extension = filename.rsplit(".", 1)[-1].lower()
    return {
        "pdf": "application/pdf",
        "docx": (
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document"
        ),
        "txt": "text/plain; charset=utf-8",
    }[extension]
