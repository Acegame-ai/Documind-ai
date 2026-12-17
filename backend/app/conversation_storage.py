"""SQLite persistence for per-document conversations and chat messages."""

import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


CONVERSATION_DATABASE_ENV = "CONVERSATION_DATABASE_PATH"
DEFAULT_CONVERSATION_DATABASE = Path(__file__).resolve().parents[1] / "conversations.sqlite3"


class ConversationStorageError(RuntimeError):
    """Raised when conversation history cannot be read or written."""


class ConversationNotFound(FileNotFoundError):
    """Raised when a conversation does not exist."""


class ConversationStorage:
    """Store conversation metadata and messages in a local SQLite database."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        configured_path = database_path or os.environ.get(
            CONVERSATION_DATABASE_ENV,
            DEFAULT_CONVERSATION_DATABASE,
        )
        self.database_path = Path(configured_path).expanduser().resolve()
        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS document_identities (
                        document_id TEXT PRIMARY KEY,
                        filename TEXT NOT NULL UNIQUE
                    );
                    CREATE TABLE IF NOT EXISTS conversations (
                        conversation_id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL UNIQUE
                            REFERENCES document_identities(document_id)
                            ON DELETE CASCADE
                    );
                    CREATE TABLE IF NOT EXISTS conversation_messages (
                        message_id TEXT PRIMARY KEY,
                        conversation_id TEXT NOT NULL
                            REFERENCES conversations(conversation_id)
                            ON DELETE CASCADE,
                        position INTEGER NOT NULL,
                        message_json TEXT NOT NULL,
                        UNIQUE(conversation_id, position)
                    );
                    """
                )
        except sqlite3.Error as error:
            raise ConversationStorageError(
                "Could not initialize conversation storage."
            ) from error

    def get_or_create(self, filename: str) -> dict[str, object]:
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                identity = connection.execute(
                    "SELECT document_id FROM document_identities WHERE filename = ?",
                    (filename,),
                ).fetchone()
                if identity is None:
                    document_id = str(uuid.uuid4())
                    connection.execute(
                        "INSERT INTO document_identities(document_id, filename) "
                        "VALUES (?, ?)",
                        (document_id, filename),
                    )
                else:
                    document_id = identity[0]

                conversation = connection.execute(
                    "SELECT conversation_id FROM conversations WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
                if conversation is None:
                    conversation_id = str(uuid.uuid4())
                    connection.execute(
                        "INSERT INTO conversations(conversation_id, document_id) "
                        "VALUES (?, ?)",
                        (conversation_id, document_id),
                    )
                else:
                    conversation_id = conversation[0]
                messages = connection.execute(
                    "SELECT message_json FROM conversation_messages "
                    "WHERE conversation_id = ? ORDER BY position",
                    (conversation_id,),
                ).fetchall()
                return {
                    "document_id": document_id,
                    "conversation_id": conversation_id,
                    "filename": filename,
                    "messages": [json.loads(row[0]) for row in messages],
                }
        except (sqlite3.Error, json.JSONDecodeError) as error:
            raise ConversationStorageError(
                "Could not load conversation history."
            ) from error

    def append_message(
        self,
        conversation_id: str,
        message: dict[str, object],
    ) -> dict[str, object]:
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                exists = connection.execute(
                    "SELECT 1 FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
                if exists is None:
                    raise ConversationNotFound(conversation_id)

                position = connection.execute(
                    "SELECT COALESCE(MAX(position), -1) + 1 "
                    "FROM conversation_messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()[0]
                message_id = str(uuid.uuid4())
                stored_message = {**message, "id": message_id}
                connection.execute(
                    "INSERT INTO conversation_messages"
                    "(message_id, conversation_id, position, message_json) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        message_id,
                        conversation_id,
                        position,
                        json.dumps(stored_message, separators=(",", ":")),
                    ),
                )
                return stored_message
        except ConversationNotFound:
            raise
        except (sqlite3.Error, TypeError, ValueError) as error:
            raise ConversationStorageError(
                "Could not save conversation history."
            ) from error

    def delete_document(self, filename: str) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    "DELETE FROM document_identities WHERE filename = ?",
                    (filename,),
                )
        except sqlite3.Error as error:
            raise ConversationStorageError(
                "Could not delete the document conversation."
            ) from error

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
