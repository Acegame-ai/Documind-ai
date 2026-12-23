import unittest
from contextlib import contextmanager
from uuid import uuid4

from app.chunking import TextChunk
from app.database import DatabaseOperationError
from app.postgres_vector_store import (
    EMBEDDING_DIMENSION,
    PostgresVectorStore,
)
from app.vector_store import RetrievedChunk, StoredDocument, VectorStoreError


DOCUMENT_ID = "f9378c67-9624-4888-8a5a-d7a10257080e"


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
        self.insert_count = 0

    def execute(self, query, params=()):
        normalized_query = " ".join(query.split())
        self.calls.append((normalized_query, params))
        if self.fail_on and self.fail_on in normalized_query:
            raise DatabaseOperationError("database credentials must not escape")
        if normalized_query.startswith("SELECT id FROM public.documents"):
            return FakeResult([(DOCUMENT_ID,)])
        if normalized_query.startswith("INSERT INTO public.document_chunks"):
            self.insert_count += 1
            return FakeResult([(str(uuid4()),)])
        if normalized_query.startswith("SELECT count(*)"):
            return FakeResult([(3,)])
        if "chunks.embedding OPERATOR(extensions.<=>)" in normalized_query:
            return FakeResult(
                [
                    (
                        "chunk-1",
                        "Relevant content",
                        2,
                        4,
                        {"filename": "stale.pdf", "page_number": 99},
                        0.125,
                        "report.pdf",
                    )
                ]
            )
        if normalized_query.startswith("SELECT chunks.id::text, chunks.content"):
            return FakeResult(
                [
                    ("chunk-0", "First", 1, 0),
                    ("chunk-1", "Second", None, 1),
                ]
            )
        if normalized_query.startswith("SELECT documents.original_filename"):
            return FakeResult([("report.pdf", 2, [1])])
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


def make_vector(value=0.25):
    return [value] * EMBEDDING_DIMENSION


def make_chunks():
    return [
        TextChunk("First page", "report.pdf", 1, 0),
        TextChunk("Second page", "report.pdf", 2, 1),
    ]


class PostgresVectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.database = FakeDatabase()
        self.store = PostgresVectorStore(self.database, "firebase-user-a")

    def test_atomically_replaces_chunks_with_metadata_and_owner_scope(self):
        ids = self.store.add_chunks(make_chunks(), [make_vector(), make_vector(0.5)])

        calls = self.database.connection_instance.calls
        self.assertEqual(len(ids), 2)
        self.assertTrue(calls[0][0].endswith("FOR UPDATE"))
        self.assertEqual(calls[0][1], ("firebase-user-a", "report.pdf"))
        self.assertIn("DELETE FROM public.document_chunks", calls[1][0])
        self.assertEqual(calls[1][1], ("firebase-user-a", DOCUMENT_ID))
        self.assertIn("extensions.vector", calls[2][0])
        self.assertEqual(calls[2][1][:5], ("firebase-user-a", DOCUMENT_ID,
                                           "First page", 1, 0))
        self.assertEqual(calls[2][1][5], "[" + ",".join(["0.25"] * 384) + "]")
        self.assertEqual(calls[2][1][6].obj["filename"], "report.pdf")
        self.assertEqual(self.database.commits, 1)
        self.assertEqual(self.database.rollbacks, 0)

    def test_repeated_indexing_replaces_rather_than_accumulates_chunks(self):
        self.store.add_chunks(make_chunks(), [make_vector(), make_vector()])
        self.store.add_chunks(make_chunks(), [make_vector(), make_vector()])

        delete_calls = [
            call for call in self.database.connection_instance.calls
            if call[0].startswith("DELETE FROM public.document_chunks")
        ]
        self.assertEqual(len(delete_calls), 2)
        self.assertEqual(self.database.commits, 2)

    def test_failed_chunk_insert_rolls_back_delete_and_partial_inserts(self):
        self.database.connection_instance.fail_on = (
            "INSERT INTO public.document_chunks"
        )

        with self.assertRaises(VectorStoreError):
            self.store.add_chunks(make_chunks(), [make_vector(), make_vector()])

        self.assertEqual(self.database.commits, 0)
        self.assertEqual(self.database.rollbacks, 1)
        self.assertEqual(self.database.connection_instance.insert_count, 0)

    def test_search_uses_owner_and_selected_document_and_preserves_citations(self):
        results = self.store.search(
            make_vector(),
            n_results=3,
            filename_filter="report.pdf",
        )

        query, parameters = self.database.connection_instance.calls[0]
        self.assertIn(
            "chunks.embedding OPERATOR(extensions.<=>) %s::extensions.vector",
            query,
        )
        self.assertIn("chunks.owner_uid = %s", query)
        self.assertIn("documents.owner_uid = %s", query)
        self.assertIn("documents.original_filename = %s", query)
        self.assertEqual(parameters[1:4], (
            "firebase-user-a",
            "firebase-user-a",
            "report.pdf",
        ))
        self.assertEqual(parameters[-1], 3)
        self.assertEqual(
            results,
            [
                RetrievedChunk(
                    id="chunk-1",
                    text="Relevant content",
                    metadata={
                        "filename": "report.pdf",
                        "page_number": 2,
                        "chunk_index": 4,
                    },
                    distance=0.125,
                )
            ],
        )

    def test_each_store_instance_isolated_by_its_bound_owner(self):
        other_store = PostgresVectorStore(self.database, "firebase-user-b")

        self.store.search(make_vector(), filename_filter="report.pdf")
        other_store.search(make_vector(), filename_filter="report.pdf")

        first_parameters = self.database.connection_instance.calls[0][1]
        second_parameters = self.database.connection_instance.calls[1][1]
        self.assertEqual(first_parameters[1:3], ("firebase-user-a", "firebase-user-a"))
        self.assertEqual(second_parameters[1:3], ("firebase-user-b", "firebase-user-b"))

    def test_rejects_invalid_embeddings_before_database_access(self):
        with self.assertRaises(ValueError):
            self.store.add_chunks(make_chunks(), [[0.1] * 383, make_vector()])
        with self.assertRaises(ValueError):
            self.store.search([float("nan")] * EMBEDDING_DIMENSION,
                              filename_filter="report.pdf")
        with self.assertRaises(ValueError):
            self.store.search(make_vector(), filename_filter=None)

        self.assertEqual(self.database.connection_instance.calls, [])

    def test_rejects_mixed_documents_and_duplicate_chunk_indexes(self):
        with self.assertRaises(ValueError):
            self.store.add_chunks(
                [
                    TextChunk("First", "report.pdf", 1, 0),
                    TextChunk("Other", "other.pdf", 1, 1),
                ],
                [make_vector(), make_vector()],
            )
        with self.assertRaises(ValueError):
            self.store.add_chunks(
                [
                    TextChunk("First", "report.pdf", 1, 0),
                    TextChunk("Duplicate index", "report.pdf", 2, 0),
                ],
                [make_vector(), make_vector()],
            )

        self.assertEqual(self.database.connection_instance.calls, [])

    def test_retrieves_document_chunks_and_owner_scoped_document_list(self):
        chunks = self.store.get_document_chunks("report.pdf")
        documents = self.store.list_documents()

        self.assertEqual([chunk.chunk_index for chunk in chunks], [0, 1])
        self.assertEqual([chunk.page_number for chunk in chunks], [1, None])
        self.assertEqual(documents, [StoredDocument("report.pdf", 2, (1,))])
        self.assertTrue(
            all(
                "owner_uid = %s" in query
                and "firebase-user-a" in parameters
                for query, parameters in self.database.connection_instance.calls
            )
        )

    def test_count_and_delete_are_limited_to_bound_owner_and_filename(self):
        self.assertEqual(self.store.count_chunks(), 3)
        self.store.delete_document("report.pdf")

        count_query, count_parameters = self.database.connection_instance.calls[0]
        delete_query, delete_parameters = self.database.connection_instance.calls[1]
        self.assertIn("WHERE owner_uid = %s", count_query)
        self.assertEqual(count_parameters, ("firebase-user-a",))
        self.assertIn("chunks.owner_uid = %s", delete_query)
        self.assertIn("documents.original_filename = %s", delete_query)
        self.assertEqual(
            delete_parameters,
            ("firebase-user-a", "firebase-user-a", "report.pdf"),
        )

    def test_wraps_database_failures_without_exposing_connection_details(self):
        self.database.connection_instance.fail_on = "SELECT count(*)"

        with self.assertRaises(VectorStoreError) as raised:
            self.store.count_chunks()

        self.assertNotIn("credentials", str(raised.exception))

    def test_rejects_invalid_owner_uids(self):
        with self.assertRaises(ValueError):
            PostgresVectorStore(self.database, " ")
        with self.assertRaises(ValueError):
            PostgresVectorStore(self.database, "x" * 129)


if __name__ == "__main__":
    unittest.main()
