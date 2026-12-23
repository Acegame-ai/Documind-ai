"""Owner-scoped conversation persistence in PostgreSQL."""

from datetime import datetime
from typing import Any

from psycopg.types.json import Jsonb

from app.conversation_storage import (
    ConversationNotFound,
    ConversationStorageError,
)
from app.database import DatabaseOperationError, PostgresDatabase


class PostgresConversationStorage:
    """Persist one conversation per owned document and its ordered messages."""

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

    def get_or_create(self, filename: str) -> dict[str, object]:
        """Return the document's conversation, creating it only for an owned file."""
        try:
            with self._database.connection() as connection:
                document = connection.execute(
                    """
                    SELECT id::text
                    FROM public.documents
                    WHERE owner_uid = %s AND original_filename = %s
                    """,
                    (self.owner_uid, filename),
                ).fetchone()
                if document is None:
                    raise ConversationNotFound(filename)

                conversation = connection.execute(
                    """
                    INSERT INTO public.conversations (owner_uid, document_id)
                    VALUES (%s, %s)
                    ON CONFLICT (owner_uid, document_id)
                    DO UPDATE SET updated_at = now()
                    RETURNING id::text
                    """,
                    (self.owner_uid, document[0]),
                ).fetchone()
                if conversation is None:
                    raise ConversationStorageError(
                        "PostgreSQL did not return a conversation."
                    )

                message_rows = connection.execute(
                    """
                    SELECT id::text, role, content, response, error, created_at
                    FROM public.messages
                    WHERE owner_uid = %s AND conversation_id = %s
                    ORDER BY position ASC
                    """,
                    (self.owner_uid, conversation[0]),
                ).fetchall()
                return {
                    "document_id": document[0],
                    "conversation_id": conversation[0],
                    "filename": filename,
                    "messages": [
                        _serialize_message(row) for row in message_rows
                    ],
                }
        except ConversationNotFound:
            raise
        except DatabaseOperationError as error:
            raise ConversationStorageError(
                "Could not load conversation history."
            ) from error

    def list_for_document(self, filename: str) -> list[dict[str, object]]:
        """List the stable conversation associated with an owned document."""
        try:
            with self._database.connection() as connection:
                rows = connection.execute(
                    """
                    SELECT conversations.id::text, documents.id::text,
                           documents.original_filename
                    FROM public.conversations
                    JOIN public.documents
                      ON documents.owner_uid = conversations.owner_uid
                     AND documents.id = conversations.document_id
                    WHERE conversations.owner_uid = %s
                      AND documents.original_filename = %s
                    ORDER BY conversations.created_at ASC
                    """,
                    (self.owner_uid, filename),
                ).fetchall()
                return [
                    {
                        "conversation_id": row[0],
                        "document_id": row[1],
                        "filename": row[2],
                    }
                    for row in rows
                ]
        except DatabaseOperationError as error:
            raise ConversationStorageError(
                "Could not list document conversations."
            ) from error

    def append_message(
        self,
        conversation_id: str,
        message: dict[str, object],
    ) -> dict[str, object]:
        """Append a user or assistant message to an owned conversation."""
        role = message.get("role")
        text = message.get("text")
        response = message.get("response")
        error_text = message.get("error")
        if role not in {"user", "assistant"}:
            raise ValueError("message role must be user or assistant.")
        if not isinstance(text, str) or not text:
            raise ValueError("message text must not be empty.")
        if response is not None and not isinstance(response, dict):
            raise ValueError("message response must be an object.")
        if error_text is not None and not isinstance(error_text, str):
            raise ValueError("message error must be text.")

        try:
            with self._database.connection() as connection:
                conversation = connection.execute(
                    """
                    SELECT id::text
                    FROM public.conversations
                    WHERE owner_uid = %s AND id = %s
                    FOR UPDATE
                    """,
                    (self.owner_uid, conversation_id),
                ).fetchone()
                if conversation is None:
                    raise ConversationNotFound(conversation_id)

                position_row = connection.execute(
                    """
                    SELECT COALESCE(MAX(position), -1) + 1
                    FROM public.messages
                    WHERE owner_uid = %s AND conversation_id = %s
                    """,
                    (self.owner_uid, conversation_id),
                ).fetchone()
                position = position_row[0]
                inserted = connection.execute(
                    """
                    INSERT INTO public.messages (
                        owner_uid, conversation_id, position, role, content,
                        response, error
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id::text, created_at
                    """,
                    (
                        self.owner_uid,
                        conversation_id,
                        position,
                        role,
                        text,
                        Jsonb(response) if response is not None else None,
                        error_text,
                    ),
                ).fetchone()
                connection.execute(
                    """
                    UPDATE public.conversations
                    SET updated_at = now()
                    WHERE owner_uid = %s AND id = %s
                    """,
                    (self.owner_uid, conversation_id),
                )
                if inserted is None:
                    raise ConversationStorageError(
                        "PostgreSQL did not return the saved message."
                    )
                stored_message: dict[str, object] = {
                    "id": inserted[0],
                    "role": role,
                    "text": text,
                }
                if response is not None:
                    stored_message["response"] = response
                if error_text is not None:
                    stored_message["error"] = error_text
                stored_message["created_at"] = _timestamp(inserted[1])
                return stored_message
        except ConversationNotFound:
            raise
        except DatabaseOperationError as error:
            raise ConversationStorageError(
                "Could not save conversation history."
            ) from error

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete an owned conversation; the database cascades to its messages."""
        try:
            with self._database.connection() as connection:
                deleted = connection.execute(
                    """
                    DELETE FROM public.conversations
                    WHERE owner_uid = %s AND id = %s
                    RETURNING id
                    """,
                    (self.owner_uid, conversation_id),
                ).fetchone()
                if deleted is None:
                    raise ConversationNotFound(conversation_id)
        except ConversationNotFound:
            raise
        except DatabaseOperationError as error:
            raise ConversationStorageError(
                "Could not delete the conversation."
            ) from error

    def delete_document(self, filename: str) -> None:
        """Delete conversations for an owned document without deleting the file."""
        try:
            with self._database.connection() as connection:
                connection.execute(
                    """
                    DELETE FROM public.conversations
                    USING public.documents
                    WHERE conversations.owner_uid = %s
                      AND conversations.owner_uid = documents.owner_uid
                      AND conversations.document_id = documents.id
                      AND documents.original_filename = %s
                    """,
                    (self.owner_uid, filename),
                )
        except DatabaseOperationError as error:
            raise ConversationStorageError(
                "Could not delete the document conversation."
            ) from error


def _serialize_message(row: tuple[Any, ...]) -> dict[str, object]:
    if len(row) != 6:
        raise ConversationStorageError(
            "PostgreSQL returned malformed conversation history."
        )
    message: dict[str, object] = {
        "id": row[0],
        "role": row[1],
        "text": row[2],
    }
    if row[3] is not None:
        message["response"] = row[3]
    if row[4] is not None:
        message["error"] = row[4]
    message["created_at"] = _timestamp(row[5])
    return message


def _timestamp(value: object) -> str:
    if not isinstance(value, datetime):
        raise ConversationStorageError(
            "PostgreSQL returned an invalid conversation timestamp."
        )
    return value.isoformat()
