import tempfile
import unittest
from pathlib import Path

from app.conversation_storage import (
    ConversationNotFound,
    ConversationStorage,
)


class ConversationStorageTests(unittest.TestCase):
    def test_histories_are_isolated_and_survive_storage_recreation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat.sqlite3"
            first_store = ConversationStorage(path)
            first = first_store.get_or_create("first.pdf")
            second = first_store.get_or_create("second.pdf")

            first_store.append_message(
                first["conversation_id"],
                {"role": "user", "text": "Question for first"},
            )
            first_store.append_message(
                second["conversation_id"],
                {"role": "user", "text": "Question for second"},
            )

            restarted_store = ConversationStorage(path)
            restored_first = restarted_store.get_or_create("first.pdf")
            restored_second = restarted_store.get_or_create("second.pdf")

            self.assertEqual(restored_first["document_id"], first["document_id"])
            self.assertEqual(
                restored_first["conversation_id"],
                first["conversation_id"],
            )
            self.assertEqual(
                [message["text"] for message in restored_first["messages"]],
                ["Question for first"],
            )
            self.assertEqual(
                [message["text"] for message in restored_second["messages"]],
                ["Question for second"],
            )

    def test_deleting_document_removes_history_and_reupload_gets_new_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ConversationStorage(Path(directory) / "chat.sqlite3")
            conversation = store.get_or_create("same.pdf")
            store.append_message(
                conversation["conversation_id"],
                {"role": "user", "text": "Private question"},
            )

            store.delete_document("same.pdf")
            new_conversation = store.get_or_create("same.pdf")

            self.assertNotEqual(
                new_conversation["document_id"],
                conversation["document_id"],
            )
            self.assertEqual(new_conversation["messages"], [])
            with self.assertRaises(ConversationNotFound):
                store.append_message(
                    conversation["conversation_id"],
                    {"role": "user", "text": "No longer available"},
                )


if __name__ == "__main__":
    unittest.main()
