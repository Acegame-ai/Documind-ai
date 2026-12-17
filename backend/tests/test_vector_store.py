import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chromadb

from app.chunking import TextChunk
from app.vector_store import (
    COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    PERSIST_DIRECTORY_ENV,
    RetrievedChunk,
    StoredDocument,
    VectorStore,
    VectorStoreError,
)


class VectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = Mock()
        self.collection = Mock()
        self.client.get_or_create_collection.return_value = self.collection
        self.store = VectorStore("test-chroma", client=self.client)

    def test_creates_or_reuses_the_documind_collection(self) -> None:
        self.client.get_or_create_collection.assert_called_once_with(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def test_uses_configurable_persistence_directory(self) -> None:
        path = Path("custom-chroma").resolve()
        with patch("app.vector_store.chromadb.PersistentClient") as client_factory:
            VectorStore(path)

        client_factory.assert_called_once_with(path=str(path))

    def test_reads_default_persistence_directory_from_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {PERSIST_DIRECTORY_ENV: directory}):
                store = VectorStore(client=self.client)

        self.assertEqual(store.persist_directory, Path(directory).resolve())
        self.assertNotEqual(store.persist_directory, DEFAULT_PERSIST_DIRECTORY)

    def test_adds_chunks_with_embeddings_and_metadata(self) -> None:
        chunks = [
            TextChunk(
                text="PDF page content",
                filename="report.pdf",
                page_number=2,
                chunk_index=0,
            ),
            TextChunk(
                text="DOCX content",
                filename="notes.docx",
                page_number=None,
                chunk_index=1,
            ),
        ]

        ids = self.store.add_chunks(chunks, [[0.1, 0.2], [0.3, 0.4]])

        self.assertEqual(len(ids), 2)
        self.assertNotEqual(ids[0], ids[1])
        self.collection.upsert.assert_called_once_with(
            ids=ids,
            documents=["PDF page content", "DOCX content"],
            metadatas=[
                {"filename": "report.pdf", "page_number": 2, "chunk_index": 0},
                {"filename": "notes.docx", "chunk_index": 1},
            ],
            embeddings=[[0.1, 0.2], [0.3, 0.4]],
        )

    def test_ids_are_stable_and_duplicate_ids_are_upserted_once(self) -> None:
        chunk = TextChunk(
            text="Same chunk",
            filename="report.pdf",
            page_number=1,
            chunk_index=0,
        )

        first_ids = self.store.add_chunks([chunk], [[0.1, 0.2]])
        second_ids = self.store.add_chunks([chunk, chunk], [[0.1, 0.2], [0.1, 0.2]])

        self.assertEqual(first_ids, second_ids)
        self.assertEqual(len(second_ids), 1)
        second_upsert = self.collection.upsert.call_args_list[1].kwargs
        self.assertEqual(second_upsert["ids"], second_ids)
        self.assertEqual(len(second_upsert["documents"]), 1)

    def test_empty_add_is_a_no_op(self) -> None:
        self.assertEqual(self.store.add_chunks([], []), [])

        self.collection.upsert.assert_not_called()

    def test_rejects_mismatched_or_invalid_chunks_and_embeddings(self) -> None:
        valid_chunk = TextChunk("text", "report.pdf", 1, 0)
        with self.assertRaises(ValueError):
            self.store.add_chunks([valid_chunk], [])
        with self.assertRaises(ValueError):
            self.store.add_chunks(
                [TextChunk(" ", "report.pdf", 1, 0)], [[0.1, 0.2]]
            )
        with self.assertRaises(ValueError):
            self.store.add_chunks([TextChunk("text", " ", 1, 0)], [[0.1, 0.2]])
        with self.assertRaises(ValueError):
            self.store.add_chunks([valid_chunk], [[float("inf")]])
        with self.assertRaises(ValueError):
            self.store.add_chunks([valid_chunk], [[0.1], [0.2]])

        self.collection.upsert.assert_not_called()

    def test_search_returns_text_metadata_and_distance(self) -> None:
        self.collection.query.return_value = {
            "ids": [["chunk-a", "chunk-b"]],
            "documents": [["Relevant text", "Other text"]],
            "metadatas": [[{"filename": "report.pdf"}, {"filename": "notes.docx"}]],
            "distances": [[0.1, 0.4]],
        }

        results = self.store.search([0.25, 0.75], n_results=2)

        self.collection.query.assert_called_once_with(
            query_embeddings=[[0.25, 0.75]],
            n_results=2,
            include=["documents", "metadatas", "distances"],
        )
        self.assertEqual(
            results,
            [
                RetrievedChunk(
                    id="chunk-a",
                    text="Relevant text",
                    metadata={"filename": "report.pdf"},
                    distance=0.1,
                ),
                RetrievedChunk(
                    id="chunk-b",
                    text="Other text",
                    metadata={"filename": "notes.docx"},
                    distance=0.4,
                ),
            ],
        )

    def test_search_handles_missing_metadata_and_no_matches(self) -> None:
        self.collection.query.return_value = {
            "ids": [["chunk-a"]],
            "documents": [["Text"]],
            "metadatas": [[None]],
            "distances": [[0.1]],
        }

        results = self.store.search([0.25])

        self.assertEqual(results[0].metadata, {})

        self.collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        self.assertEqual(self.store.search([0.25]), [])

    def test_search_validates_query_and_result_count(self) -> None:
        with self.assertRaises(ValueError):
            self.store.search([0.1], n_results=0)
        with self.assertRaises(ValueError):
            self.store.search([float("nan")])
        with self.assertRaises(ValueError):
            self.store.search([0.1], filename_filter=" ")
        self.collection.query.assert_not_called()

    def test_search_can_filter_by_source_filename(self) -> None:
        self.collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

        self.store.search([0.1], filename_filter="report.pdf")

        self.assertEqual(
            self.collection.query.call_args.kwargs["where"],
            {"filename": "report.pdf"},
        )

    def test_deletes_chunks_by_source_filename(self) -> None:
        self.store.delete_document("report.pdf")

        self.collection.delete.assert_called_once_with(
            where={"filename": "report.pdf"}
        )

    def test_get_document_chunks_returns_all_chunks_in_chunk_index_order(self) -> None:
        self.collection.get.return_value = {
            "ids": ["c-2", "c-0", "c-1"],
            "documents": [
                "Third chunk.",
                "First chunk.",
                "Second chunk.",
            ],
            "metadatas": [
                {"filename": "report.pdf", "chunk_index": 2, "page_number": 2},
                {"filename": "report.pdf", "chunk_index": 0, "page_number": 1},
                {"filename": "report.pdf", "chunk_index": 1, "page_number": 1},
            ],
        }

        chunks = self.store.get_document_chunks("report.pdf")

        self.collection.get.assert_called_once_with(
            where={"filename": "report.pdf"},
            include=["documents", "metadatas"],
        )
        self.assertEqual([chunk.chunk_index for chunk in chunks], [0, 1, 2])
        self.assertEqual(
            [chunk.text for chunk in chunks],
            ["First chunk.", "Second chunk.", "Third chunk."],
        )
        self.assertEqual(
            [chunk.page_number for chunk in chunks],
            [1, 1, 2],
        )

    def test_counts_stored_chunks(self) -> None:
        self.collection.count.return_value = 7

        self.assertEqual(self.store.count_chunks(), 7)

        self.collection.count.assert_called_once_with()

    def test_lists_documents_and_ignores_missing_source_metadata(self) -> None:
        self.collection.get.return_value = {
            "ids": ["one", "two", "three", "orphan"],
            "metadatas": [
                {"filename": "report.pdf", "page_number": 2},
                {"filename": "report.pdf", "page_number": 1},
                {"filename": "notes.docx", "chunk_index": 0},
                None,
            ],
        }

        documents = self.store.list_documents()

        self.collection.get.assert_called_once_with(include=["metadatas"])
        self.assertEqual(
            documents,
            [
                StoredDocument("notes.docx", 1, ()),
                StoredDocument("report.pdf", 2, (1, 2)),
            ],
        )

    def test_wraps_chromadb_errors(self) -> None:
        self.collection.upsert.side_effect = chromadb.errors.ChromaError(
            "database unavailable"
        )
        chunk = TextChunk("text", "report.pdf", 1, 0)

        with self.assertRaises(VectorStoreError):
            self.store.add_chunks([chunk], [[0.1]])

    def test_wraps_collection_creation_errors(self) -> None:
        self.client.get_or_create_collection.side_effect = chromadb.errors.ChromaError(
            "database unavailable"
        )

        with self.assertRaises(VectorStoreError):
            VectorStore("test-chroma", client=self.client)


class ChromaPersistenceIntegrationTests(unittest.TestCase):
    def test_persists_searchable_chunks_and_deletes_by_filename(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            client = chromadb.PersistentClient(path=directory)
            reopened_client = None
            chunk = TextChunk(
                text="A searchable example",
                filename="example.pdf",
                page_number=1,
                chunk_index=0,
            )

            try:
                store = VectorStore(directory, client=client)
                store.add_chunks([chunk], [[1.0, 0.0, 0.0]])
                client.close()

                reopened_client = chromadb.PersistentClient(path=directory)
                reopened_store = VectorStore(directory, client=reopened_client)
                results = reopened_store.search([1.0, 0.0, 0.0])

                self.assertEqual(len(results), 1)
                self.assertEqual(results[0].text, "A searchable example")
                self.assertEqual(results[0].metadata["filename"], "example.pdf")
                self.assertEqual(
                    reopened_store.list_documents(),
                    [StoredDocument("example.pdf", 1, (1,))],
                )

                reopened_store.delete_document("example.pdf")

                self.assertEqual(reopened_store.search([1.0, 0.0, 0.0]), [])
            finally:
                client.close()
                if reopened_client is not None:
                    reopened_client.close()


if __name__ == "__main__":
    unittest.main()
