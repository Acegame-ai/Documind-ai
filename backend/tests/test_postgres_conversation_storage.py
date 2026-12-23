import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from app.conversation_storage import ConversationNotFound, ConversationStorageError
from app.database import DatabaseOperationError
from app.main import get_conversation_storage
import app.main as main_module
from app.postgres_conversation_storage import PostgresConversationStorage
from app.auth import LOCAL_OWNER_UID


DOCUMENT_ID = "2eb1e4fd-569e-41f0-882d-f9252666fb38"
CONVERSATION_ID = "9b0f1966-bdb3-42c2-b645-b2c0372bb6bd"
MESSAGE_ID = "c265bcb8-4a2d-4c62-9439-1a803dbb8206"
CREATED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


class FakeResult:
    def __init__(self, rows=()):
        self.rows = list(rows)

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self):
        self.calls = []
        self.fail_on = None
        self.messages = []
        self.conversation_exists = True

    def execute(self, query, params=()):
        normalized = " ".join(query.split())
        self.calls.append((normalized, params))
        if self.fail_on and self.fail_on in normalized:
            raise DatabaseOperationError("database secret should not escape")
        if normalized.startswith("SELECT id::text FROM public.documents"):
            return FakeResult([(DOCUMENT_ID,)])
        if normalized.startswith("INSERT INTO public.conversations"):
            return FakeResult([(CONVERSATION_ID,)])
        if normalized.startswith("SELECT id::text, role, content, response"):
            rows = sorted(self.messages, key=lambda message: message[0])
            return FakeResult(
                [
                    (
                        message[1],
                        message[2],
                        message[3],
                        message[4],
                        message[5],
                        message[6],
                    )
                    for message in rows
                ]
            )
        if "JOIN public.documents" in normalized:
            return FakeResult([(CONVERSATION_ID, DOCUMENT_ID, "guide.pdf")])
        if normalized.startswith("SELECT id::text FROM public.conversations"):
            return FakeResult(
                [(CONVERSATION_ID,)] if self.conversation_exists else []
            )
        if normalized.startswith("SELECT COALESCE(MAX(position)"):
            return FakeResult([(len(self.messages),)])
        if normalized.startswith("INSERT INTO public.messages"):
            position = params[2]
            self.messages.append(
                (
                    position,
                    MESSAGE_ID,
                    params[3],
                    params[4],
                    params[5].obj if params[5] is not None else None,
                    params[6],
                    CREATED_AT,
                )
            )
            return FakeResult([(MESSAGE_ID, CREATED_AT)])
        if normalized.startswith("DELETE FROM public.conversations"):
            return FakeResult(
                [(CONVERSATION_ID,)] if self.conversation_exists else []
            )
        return FakeResult()


class FakeDatabase:
    def __init__(self):
        self.connection_instance = FakeConnection()
        self.commits = 0
        self.rollbacks = 0

    @contextmanager
    def connection(self):
        try:
            yield self.connection_instance
        except Exception:
            self.rollbacks += 1
            raise
        else:
            self.commits += 1


class PostgresConversationStorageTests(unittest.TestCase):
    def setUp(self):
        self.database = FakeDatabase()
        self.storage = PostgresConversationStorage(
            self.database,
            "firebase-owner-a",
        )

    def test_creates_and_retrieves_document_specific_conversation(self):
        conversation = self.storage.get_or_create("guide.pdf")

        calls = self.database.connection_instance.calls
        self.assertEqual(
            conversation,
            {
                "document_id": DOCUMENT_ID,
                "conversation_id": CONVERSATION_ID,
                "filename": "guide.pdf",
                "messages": [],
            },
        )
        self.assertEqual(calls[0][1], ("firebase-owner-a", "guide.pdf"))
        self.assertIn("ON CONFLICT (owner_uid, document_id)", calls[1][0])
        self.assertEqual(calls[1][1], ("firebase-owner-a", DOCUMENT_ID))
        self.assertEqual(calls[2][1], ("firebase-owner-a", CONVERSATION_ID))

    def test_retrieves_messages_in_position_order_with_existing_shape(self):
        connection = self.database.connection_instance
        connection.messages = [
            (1, "assistant-id", "assistant", "Answer", None, None, CREATED_AT),
            (0, "user-id", "user", "Question", None, None, CREATED_AT),
        ]

        conversation = self.storage.get_or_create("guide.pdf")

        self.assertEqual(
            [message["text"] for message in conversation["messages"]],
            ["Question", "Answer"],
        )
        self.assertEqual(
            conversation["messages"][0]["created_at"],
            CREATED_AT.isoformat(),
        )

    def test_appends_owner_scoped_user_and_assistant_messages_chronologically(self):
        user_message = self.storage.append_message(
            CONVERSATION_ID,
            {"role": "user", "text": "Question"},
        )
        assistant_message = self.storage.append_message(
            CONVERSATION_ID,
            {
                "role": "assistant",
                "text": "Answer",
                "response": {"answer": "Answer", "sources": []},
            },
        )

        calls = self.database.connection_instance.calls
        self.assertEqual(user_message["role"], "user")
        self.assertEqual(assistant_message["response"]["answer"], "Answer")
        self.assertEqual(calls[0][1], ("firebase-owner-a", CONVERSATION_ID))
        self.assertEqual(calls[2][1][:4], (
            "firebase-owner-a",
            CONVERSATION_ID,
            0,
            "user",
        ))
        self.assertEqual(calls[6][1][:4], (
            "firebase-owner-a",
            CONVERSATION_ID,
            1,
            "assistant",
        ))
        self.assertEqual(self.database.commits, 2)

    def test_lists_only_conversations_for_owned_document(self):
        result = self.storage.list_for_document("guide.pdf")

        self.assertEqual(
            result,
            [
                {
                    "conversation_id": CONVERSATION_ID,
                    "document_id": DOCUMENT_ID,
                    "filename": "guide.pdf",
                }
            ],
        )
        self.assertIn("conversations.owner_uid = %s", self.database.connection_instance.calls[0][0])
        self.assertEqual(
            self.database.connection_instance.calls[0][1],
            ("firebase-owner-a", "guide.pdf"),
        )

    def test_rejects_missing_or_foreign_conversation_and_scopes_delete(self):
        self.database.connection_instance.conversation_exists = False

        with self.assertRaises(ConversationNotFound):
            self.storage.append_message(
                CONVERSATION_ID,
                {"role": "user", "text": "Question"},
            )
        with self.assertRaises(ConversationNotFound):
            self.storage.delete_conversation(CONVERSATION_ID)

        delete_call = self.database.connection_instance.calls[-1]
        self.assertIn("owner_uid = %s", delete_call[0])
        self.assertEqual(delete_call[1], ("firebase-owner-a", CONVERSATION_ID))

    def test_translates_database_failures_without_leaking_details(self):
        self.database.connection_instance.fail_on = "INSERT INTO public.messages"

        with self.assertRaises(ConversationStorageError) as error:
            self.storage.append_message(
                CONVERSATION_ID,
                {"role": "user", "text": "Question"},
            )

        self.assertNotIn("database secret", str(error.exception))

    def test_local_and_postgres_storage_selection(self):
        local_storage = object()
        with patch.object(
            main_module,
            "get_local_conversation_storage",
            return_value=local_storage,
        ):
            local = get_conversation_storage(LOCAL_OWNER_UID, None)
        postgres = get_conversation_storage("firebase-owner-a", self.database)

        self.assertIs(local, local_storage)
        self.assertIsInstance(postgres, PostgresConversationStorage)
        self.assertEqual(postgres.owner_uid, "firebase-owner-a")

    def test_schema_cascades_document_and_conversation_deletion(self):
        schema_path = Path(__file__).parents[1] / "migrations" / "001_initial_schema.sql"
        schema = schema_path.read_text(encoding="utf-8")

        self.assertIn("REFERENCES documents(owner_uid, id) ON DELETE CASCADE", schema)
        self.assertIn("REFERENCES conversations(owner_uid, id) ON DELETE CASCADE", schema)

    def test_rejects_invalid_owner_uid(self):
        with self.assertRaises(ValueError):
            PostgresConversationStorage(self.database, " owner-with-space ")


if __name__ == "__main__":
    unittest.main()
