import unittest
from contextlib import contextmanager

from app.postgres_document_store import (
    DuplicateDocumentError,
    PostgresDocumentStore,
)


DOCUMENT_ID = "f9378c67-9624-4888-8a5a-d7a10257080e"


class Result:
    def __init__(self, row=None):
        self.row = row

    def fetchone(self):
        return self.row


class Connection:
    def __init__(self, duplicate=False):
        self.calls = []
        self.duplicate = duplicate

    def execute(self, query, parameters=()):
        normalized = " ".join(query.split())
        self.calls.append((normalized, parameters))
        if normalized.startswith("SELECT 1 FROM public.documents"):
            return Result((1,) if self.duplicate else None)
        if normalized.startswith("INSERT INTO public.documents"):
            return Result((DOCUMENT_ID,))
        return Result()


class Database:
    def __init__(self, duplicate=False):
        self.connection_instance = Connection(duplicate)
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


class PostgresDocumentStoreTests(unittest.TestCase):
    def test_create_scopes_document_to_owner_and_creates_profile(self):
        database = Database()
        store = PostgresDocumentStore(database, "verified-firebase-user")

        record = store.create(
            DOCUMENT_ID,
            "notes.pdf",
            f"verified-firebase-user/{DOCUMENT_ID}/notes.pdf",
            "pdf",
            1024,
        )

        self.assertEqual(record.id, DOCUMENT_ID)
        self.assertEqual(record.filename, "notes.pdf")
        statements = database.connection_instance.calls
        self.assertIn("pg_advisory_xact_lock", statements[0][0])
        self.assertIn("lower(original_filename) = lower(%s)", statements[1][0])
        self.assertEqual(statements[1][1], ("verified-firebase-user", "notes.pdf"))
        self.assertIn("INSERT INTO public.profiles", statements[2][0])
        self.assertEqual(statements[2][1], ("verified-firebase-user",))
        self.assertEqual(statements[3][1][1], "verified-firebase-user")
        self.assertEqual(database.commits, 1)

    def test_duplicate_filename_is_rejected_under_transaction_lock(self):
        database = Database(duplicate=True)
        store = PostgresDocumentStore(database, "verified-firebase-user")

        with self.assertRaises(DuplicateDocumentError):
            store.create(
                DOCUMENT_ID,
                "Notes.pdf",
                f"verified-firebase-user/{DOCUMENT_ID}/Notes.pdf",
                "pdf",
                1024,
            )

        self.assertEqual(len(database.connection_instance.calls), 2)
        self.assertEqual(database.commits, 0)
        self.assertEqual(database.rollbacks, 1)


if __name__ == "__main__":
    unittest.main()
