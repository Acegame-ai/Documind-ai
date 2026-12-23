import os
import unittest
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from docx import Document
from fastapi.testclient import TestClient
import pymupdf

from app.document_storage import DocumentStorage, DocumentStorageError
from app.conversation_storage import ConversationStorage
from app.auth import LOCAL_OWNER_UID, get_current_owner_uid
from app.database import DATABASE_URL_ENV, PostgresDatabase
from app.postgres_document_store import DocumentRecord
from app.gemini_service import API_KEY_ENV
from app.main import (
    app,
    _delete_postgres_document,
    get_render_port,
    get_document_storage,
    get_document_store,
    get_conversation_storage,
    get_rag_pipeline,
    get_vector_store,
)
from app.embeddings import EmbeddingGenerationError
from app.rag import (
    RAGPipeline,
    RAGPipelineError,
    RAGResponse,
    RAGSource,
    RetrievedPassage,
)
from app.vector_store import (
    DocumentChunk,
    RetrievedChunk,
    StoredDocument,
    VectorStoreError,
)
from app.supabase_storage import (
    SupabaseDocumentStorage,
    SupabaseStorageSettings,
)


class FastAPITests(unittest.TestCase):
    def setUp(self) -> None:
        self.vector_store = Mock()
        self.vector_store.add_chunks.return_value = ["chunk-1"]
        self.vector_store.list_documents.return_value = []
        self.pipeline = Mock()
        self.document_storage = Mock()
        self.temp_directory = TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)
        self.conversation_storage = ConversationStorage(
            os.path.join(self.temp_directory.name, "conversations.sqlite3")
        )
        app.dependency_overrides[get_vector_store] = lambda: self.vector_store
        app.dependency_overrides[get_current_owner_uid] = (
            lambda: LOCAL_OWNER_UID
        )
        app.dependency_overrides[get_rag_pipeline] = lambda: self.pipeline
        app.dependency_overrides[get_document_storage] = (
            lambda: self.document_storage
        )
        app.dependency_overrides[get_conversation_storage] = (
            lambda: self.conversation_storage
        )
        self.addCleanup(app.dependency_overrides.clear)
        self.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_ready_endpoint_is_light_in_local_mode(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            response = self.client.get("/health/ready")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ready")
        self.assertEqual(response.json()["database"], "local")

    def test_ready_endpoint_fails_closed_in_production_until_auth_is_added(self) -> None:
        fake_database = Mock()
        fake_database.connection.return_value = Mock()
        with patch.dict(
            os.environ,
            {
                DATABASE_URL_ENV:
                    "postgresql://db.example/postgres?sslmode=require",
                "SUPABASE_URL": "https://project.example.supabase.co",
                "SUPABASE_SERVICE_ROLE_KEY": "test-service-role-key",
                "SUPABASE_STORAGE_BUCKET": "private-documents",
                "GEMINI_API_KEY": "test-gemini-key",
            },
            clear=True,
        ), patch("app.main.get_database", return_value=fake_database), patch(
            "app.main._verify_database_connection"
        ), patch(
            "app.main.verify_firebase_admin_configuration",
            side_effect=RuntimeError("Firebase Admin is not configured."),
        ):
            response = self.client.get("/health/ready")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Production readiness checks did not pass.")

    def test_ready_endpoint_reports_ready_when_production_dependencies_are_ready(self) -> None:
        fake_database = Mock()
        with patch.dict(
            os.environ,
            {
                DATABASE_URL_ENV:
                    "postgresql://db.example/postgres?sslmode=require",
                "SUPABASE_URL": "https://project.example.supabase.co",
                "SUPABASE_SERVICE_ROLE_KEY": "test-service-role-key",
                "SUPABASE_STORAGE_BUCKET": "private-documents",
                "GEMINI_API_KEY": "test-gemini-key",
            },
            clear=True,
        ), patch("app.main.get_database", return_value=fake_database), patch(
            "app.main._verify_database_connection"
        ), patch(
            "app.main.verify_firebase_admin_configuration"
        ):
            response = self.client.get("/health/ready")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ready")
        self.assertEqual(response.json()["authentication"], "ready")

    def test_render_port_validation(self) -> None:
        with patch.dict(os.environ, {"PORT": "4321"}, clear=True):
            self.assertEqual(get_render_port(), 4321)
        with patch.dict(os.environ, {"PORT": "invalid"}, clear=True):
            with self.assertRaises(RuntimeError):
                get_render_port()

    def test_database_backed_data_routes_fail_closed_until_firebase_auth(self) -> None:
        app.dependency_overrides.pop(get_current_owner_uid)
        with patch.object(
            self.conversation_storage,
            "append_message",
        ) as append_message:
            with patch.dict(
                os.environ,
                {
                    DATABASE_URL_ENV:
                        "postgresql://db.example/postgres?sslmode=require"
                },
            ):
                documents = self.client.get("/documents")
                conversation = self.client.post(
                    "/conversations/guessed-id/messages",
                    json={"role": "user", "text": "Question"},
                )

        self.assertEqual(documents.status_code, 401)
        self.assertEqual(conversation.status_code, 401)
        self.assertEqual(
            documents.json(),
            {"detail": "Authentication required."},
        )
        self.vector_store.list_documents.assert_not_called()
        append_message.assert_not_called()

    def test_vector_store_factory_selects_owner_bound_postgres(self) -> None:
        database = Mock(spec=PostgresDatabase)

        store = get_vector_store(
            owner_uid="verified-firebase-uid",
            database=database,
        )

        self.assertEqual(store.owner_uid, "verified-firebase-uid")

    def test_production_upload_stores_private_object_metadata_then_chunks(self) -> None:
        storage_client = Mock()
        bucket_response = Mock()
        bucket_response.json.return_value = {"public": False}
        bucket_response.raise_for_status.return_value = None
        upload_response = Mock()
        upload_response.raise_for_status.return_value = None
        storage_client.get.return_value = bucket_response
        storage_client.post.return_value = upload_response
        storage = SupabaseDocumentStorage(
            SupabaseStorageSettings(
                project_url="https://project.example.supabase.co",
                service_role_key="test-key",
            ),
            storage_client,
        )
        document_store = Mock()
        document_store.get_by_filename.return_value = None
        document_store.create.side_effect = lambda document_id, filename, path, file_type, size: DocumentRecord(
            document_id, filename, path, file_type, size
        )
        app.dependency_overrides[get_document_storage] = lambda: storage
        app.dependency_overrides[get_document_store] = lambda: document_store
        app.dependency_overrides[get_current_owner_uid] = lambda: "verified-user"

        with patch(
            "app.main.generate_embeddings",
            return_value=[[0.1] * 384],
        ):
            response = self.client.post(
                "/documents/upload",
                files={"file": ("notes.txt", b"Original text", "text/plain")},
            )

        self.assertEqual(response.status_code, 201)
        document_store.create.assert_called_once()
        self.vector_store.add_chunks.assert_called_once()
        self.assertEqual(
            document_store.create.call_args.args[2].split("/")[0],
            "verified-user",
        )
        self.assertEqual(document_store.create.call_args.args[3], "txt")
        self.assertEqual(document_store.create.call_args.args[4], len(b"Original text"))
        self.assertEqual(storage_client.post.call_args.kwargs["content"], b"Original text")

    def test_production_preview_is_owner_scoped_and_backend_mediated(self) -> None:
        document_id = "f9378c67-9624-4888-8a5a-d7a10257080e"
        document_store = Mock()
        document_store.get_by_filename.return_value = DocumentRecord(
            document_id,
            "manual.pdf",
            f"verified-user/{document_id}/manual.pdf",
            "pdf",
            12,
        )
        storage_client = Mock()
        private_bucket = Mock()
        private_bucket.json.return_value = {"public": False}
        private_bucket.raise_for_status.return_value = None
        original = Mock()
        original.content = b"%PDF-1.4 original"
        original.status_code = 200
        original.raise_for_status.return_value = None
        storage_client.get.side_effect = [private_bucket, original]
        storage = SupabaseDocumentStorage(
            SupabaseStorageSettings(
                project_url="https://project.example.supabase.co",
                service_role_key="test-key",
            ),
            storage_client,
        )
        app.dependency_overrides[get_document_storage] = lambda: storage
        app.dependency_overrides[get_document_store] = lambda: document_store
        app.dependency_overrides[get_current_owner_uid] = lambda: "verified-user"

        response = self.client.get("/documents/manual.pdf/preview")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"%PDF-1.4 original")
        self.assertTrue(response.headers["content-disposition"].startswith("inline;"))
        self.assertIn(
            "verified-user",
            storage_client.get.call_args_list[1].args[0],
        )

    def test_production_preview_rejects_other_users_document_before_storage(self) -> None:
        document_store = Mock()
        document_store.get_by_filename.return_value = None
        storage_client = Mock()
        storage = SupabaseDocumentStorage(
            SupabaseStorageSettings(
                project_url="https://project.example.supabase.co",
                service_role_key="test-key",
            ),
            storage_client,
        )
        app.dependency_overrides[get_document_storage] = lambda: storage
        app.dependency_overrides[get_document_store] = lambda: document_store
        app.dependency_overrides[get_current_owner_uid] = lambda: "user-b"

        response = self.client.get("/documents/guessed.pdf/download")

        self.assertEqual(response.status_code, 404)
        storage_client.get.assert_not_called()
        document_store.get_by_filename.assert_called_once_with("guessed.pdf")

    def test_production_delete_cascades_metadata_and_removes_private_original(self) -> None:
        document_id = "f9378c67-9624-4888-8a5a-d7a10257080e"
        record = DocumentRecord(
            document_id,
            "manual.pdf",
            f"verified-user/{document_id}/manual.pdf",
            "pdf",
            12,
        )
        document_store = Mock()
        document_store.get_by_filename.return_value = record
        storage_client = Mock()
        private_bucket = Mock()
        private_bucket.json.return_value = {"public": False}
        private_bucket.raise_for_status.return_value = None
        original = Mock()
        original.content = b"original pdf"
        original.status_code = 200
        original.raise_for_status.return_value = None
        storage_client.get.side_effect = [
            private_bucket,
            original,
            private_bucket,
        ]
        deleted = Mock()
        deleted.raise_for_status.return_value = None
        storage_client.delete.return_value = deleted
        storage = SupabaseDocumentStorage(
            SupabaseStorageSettings(
                project_url="https://project.example.supabase.co",
                service_role_key="test-key",
            ),
            storage_client,
        )
        app.dependency_overrides[get_document_storage] = lambda: storage
        app.dependency_overrides[get_document_store] = lambda: document_store
        app.dependency_overrides[get_current_owner_uid] = lambda: "verified-user"

        with patch.object(
            self.conversation_storage,
            "delete_document",
        ) as delete_conversation:
            response = self.client.delete("/documents/manual.pdf")

        self.assertEqual(response.status_code, 200)
        document_store.delete.assert_called_once_with(document_id)
        self.vector_store.delete_document.assert_not_called()
        delete_conversation.assert_not_called()
        storage_client.delete.assert_called_once()

    def test_failed_database_delete_restores_original_object(self) -> None:
        document_id = "f9378c67-9624-4888-8a5a-d7a10257080e"
        record = DocumentRecord(
            document_id,
            "manual.pdf",
            f"verified-user/{document_id}/manual.pdf",
            "pdf",
            12,
        )
        storage_client = Mock()
        private_bucket = Mock()
        private_bucket.json.return_value = {"public": False}
        private_bucket.raise_for_status.return_value = None
        original = Mock()
        original.content = b"original pdf"
        original.status_code = 200
        original.raise_for_status.return_value = None
        storage_client.get.side_effect = [
            private_bucket,
            original,
            private_bucket,
            private_bucket,
        ]
        deleted = Mock()
        deleted.raise_for_status.return_value = None
        storage_client.delete.return_value = deleted
        restored = Mock()
        restored.raise_for_status.return_value = None
        storage_client.post.return_value = restored
        storage = SupabaseDocumentStorage(
            SupabaseStorageSettings(
                project_url="https://project.example.supabase.co",
                service_role_key="test-key",
            ),
            storage_client,
        )
        document_store = Mock()
        document_store.delete.side_effect = VectorStoreError(
            "metadata database unavailable"
        )

        with self.assertRaises(VectorStoreError):
            _delete_postgres_document(
                record,
                "verified-user",
                storage,
                document_store,
            )

        self.assertEqual(storage_client.post.call_args.kwargs["content"], b"original pdf")
        self.assertEqual(storage_client.post.call_args.kwargs["headers"]["x-upsert"], "true")

    def test_local_document_storage_factory_remains_available(self) -> None:
        get_document_storage.cache_clear()
        with patch("app.main.get_configured_database", return_value=None):
            storage = get_document_storage()

        self.assertIsInstance(storage, DocumentStorage)
        get_document_storage.cache_clear()

    def test_uploads_txt_extracts_chunks_and_stores_embeddings(self) -> None:
        content = b"DocuMind indexes a plain text document."
        self.vector_store.add_chunks.return_value = ["chunk-1"]

        with patch(
            "app.main.generate_embeddings",
            return_value=[[0.1, 0.2, 0.3]],
        ) as embed:
            response = self.client.post(
                "/documents/upload",
                files={"file": ("notes.txt", content, "text/plain")},
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.json(),
            {
                "status": "uploaded",
                "filename": "notes.txt",
                "page_count": None,
                "characters_extracted": len(content.decode("utf-8")),
                "chunks_created": 1,
            },
        )
        embed.assert_called_once_with(["DocuMind indexes a plain text document."])
        self.document_storage.save.assert_called_once_with("notes.txt", content)
        stored_chunks = self.vector_store.add_chunks.call_args.args[0]
        self.assertEqual(stored_chunks[0].filename, "notes.txt")
        self.assertIsNone(stored_chunks[0].page_number)

    def test_rejects_case_insensitive_filename_collisions(self) -> None:
        self.vector_store.list_documents.return_value = [
            StoredDocument("Report.PDF", 1, (1,))
        ]

        response = self.client.post(
            "/documents/upload",
            files={"file": ("report.pdf", b"valid text", "text/plain")},
        )

        self.assertEqual(response.status_code, 409)
        self.vector_store.add_chunks.assert_not_called()
        self.document_storage.save.assert_not_called()

    def test_uploads_pdf_and_docx_files(self) -> None:
        pdf_document = pymupdf.open()
        pdf_page = pdf_document.new_page()
        pdf_page.insert_text((72, 72), "A PDF document.")
        pdf_bytes = pdf_document.tobytes()
        pdf_document.close()

        docx_document = Document()
        docx_document.add_paragraph("A DOCX document.")
        docx_data = BytesIO()
        docx_document.save(docx_data)

        with patch(
            "app.main.generate_embeddings",
            return_value=[[0.1, 0.2]],
        ):
            pdf_response = self.client.post(
                "/documents/upload",
                files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            )
            docx_response = self.client.post(
                "/documents/upload",
                files={
                    "file": (
                        "notes.docx",
                        docx_data.getvalue(),
                        "application/vnd.openxmlformats-officedocument."
                        "wordprocessingml.document",
                    )
                },
            )

        self.assertEqual(pdf_response.status_code, 201)
        self.assertEqual(pdf_response.json()["page_count"], 1)
        self.assertEqual(docx_response.status_code, 201)
        self.assertIsNone(docx_response.json()["page_count"])

    def test_rejects_unsupported_and_oversized_uploads(self) -> None:
        unsupported = self.client.post(
            "/documents/upload",
            files={"file": ("notes.csv", b"a,b", "text/csv")},
        )
        self.assertEqual(unsupported.status_code, 415)

        with patch("app.main.MAX_UPLOAD_SIZE_BYTES", 4):
            oversized = self.client.post(
                "/documents/upload",
                files={"file": ("large.txt", b"12345", "text/plain")},
            )
        self.assertEqual(oversized.status_code, 413)
        self.vector_store.add_chunks.assert_not_called()

    def test_rejects_invalid_or_empty_documents(self) -> None:
        invalid_pdf = self.client.post(
            "/documents/upload",
            files={"file": ("broken.pdf", b"not a pdf", "application/pdf")},
        )
        empty_text = self.client.post(
            "/documents/upload",
            files={"file": ("empty.txt", b"  \r\n", "text/plain")},
        )

        self.assertEqual(invalid_pdf.status_code, 422)
        self.assertEqual(empty_text.status_code, 422)
        self.vector_store.add_chunks.assert_not_called()

    def test_returns_service_unavailable_when_embedding_fails(self) -> None:
        with patch(
            "app.main.generate_embeddings",
            side_effect=EmbeddingGenerationError("model unavailable"),
        ):
            response = self.client.post(
                "/documents/upload",
                files={"file": ("notes.txt", b"valid text", "text/plain")},
            )

        self.assertEqual(response.status_code, 503)

    def test_ask_returns_answer_sources_and_passages(self) -> None:
        self.pipeline.answer_question.return_value = RAGResponse(
            answer="Thirty days. [Source: policy.pdf, page 2]",
            sources=(RAGSource("policy.pdf", (2,)),),
            passages=(
                RetrievedPassage(
                    chunk_id="chunk-1",
                    text="The return period is thirty days.",
                    filename="policy.pdf",
                    page_number=2,
                    distance=0.1,
                ),
            ),
        )

        response = self.client.post(
            "/ask",
            json={
                "question": "What is the return period?",
                "filename_filter": "policy.pdf",
                "n_results": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "answer": "Thirty days. [Source: policy.pdf, page 2]",
                "sources": [{"filename": "policy.pdf", "page_numbers": [2]}],
                "passages": [
                    {
                        "chunk_id": "chunk-1",
                        "text": "The return period is thirty days.",
                        "filename": "policy.pdf",
                        "page_number": 2,
                        "distance": 0.1,
                    }
                ],
            },
        )
        self.pipeline.answer_question.assert_called_once_with(
            "What is the return period?",
            "policy.pdf",
            3,
        )

    @patch("app.main.summarize_document")
    def test_summarise_returns_complete_document_summary(
        self,
        summarize_document_mock,
    ) -> None:
        self.vector_store.list_documents.return_value = [
            StoredDocument("policy.pdf", 3, (1, 2))
        ]
        self.vector_store.get_document_chunks.return_value = [
            DocumentChunk("c-0", "Policy starts in 2026.", "policy.pdf", 1, 0),
            DocumentChunk("c-1", "Returns end after 30 days.", "policy.pdf", 2, 1),
        ]
        summarize_document_mock.return_value = type(
            "Summary",
            (),
            {
                "filename": "policy.pdf",
                "summary": "**Overview:** The policy starts in 2026.",
                "chunk_count": 2,
                "page_numbers": (1, 2),
            },
        )()

        response = self.client.post("/documents/policy.pdf/summarize")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["summary"],
            "**Overview:** The policy starts in 2026.",
        )
        self.vector_store.get_document_chunks.assert_called_once_with("policy.pdf")

    def test_summarise_returns_404_for_missing_document(self) -> None:
        self.vector_store.list_documents.return_value = []

        response = self.client.post("/documents/missing.pdf/summarize")

        self.assertEqual(response.status_code, 404)
        self.vector_store.get_document_chunks.assert_not_called()

    def test_ask_validates_question_and_retrieval_options(self) -> None:
        empty_question = self.client.post("/ask", json={"question": "  "})
        invalid_count = self.client.post(
            "/ask",
            json={"question": "Question?", "n_results": 0},
        )

        self.assertEqual(empty_question.status_code, 422)
        self.assertEqual(invalid_count.status_code, 422)
        self.pipeline.answer_question.assert_not_called()

    def test_ask_translates_pipeline_and_storage_errors(self) -> None:
        self.pipeline.answer_question.side_effect = RAGPipelineError(
            "Gemini failed"
        )
        generation_error = self.client.post("/ask", json={"question": "Question?"})
        self.pipeline.answer_question.side_effect = VectorStoreError(
            "database unavailable"
        )
        retrieval_error = self.client.post("/ask", json={"question": "Question?"})

        self.assertEqual(generation_error.status_code, 502)
        self.assertEqual(retrieval_error.status_code, 503)
        self.assertNotIn("api_key", generation_error.text.lower())

    def test_missing_gemini_key_is_logged_and_returns_generic_502(self) -> None:
        self.vector_store.search.return_value = [
            RetrievedChunk(
                id="chunk-1",
                text="The return period is thirty days.",
                metadata={"filename": "policy.pdf", "page_number": 2},
                distance=0.1,
            )
        ]
        pipeline = RAGPipeline(
            vector_store=self.vector_store,
            embedding_function=lambda _texts: [[0.1, 0.2]],
        )
        app.dependency_overrides[get_rag_pipeline] = lambda: pipeline

        with patch.dict(os.environ, {API_KEY_ENV: ""}):
            with self.assertLogs("app", level="ERROR") as captured:
                response = self.client.post(
                    "/ask",
                    json={"question": "What is the return period?"},
                )

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json(),
            {
                "detail": (
                    "The question-answering service could not complete the request."
                )
            },
        )
        log_output = "\n".join(captured.output)
        self.assertIn("GeminiConfigurationError", log_output)
        self.assertIn(API_KEY_ENV, log_output)
        self.assertNotIn("api_key=", log_output.lower())

    def test_document_conversation_is_persistent_and_scoped_to_indexed_file(self) -> None:
        self.vector_store.list_documents.return_value = [
            StoredDocument("policy.pdf", 2, (1, 2)),
            StoredDocument("other.pdf", 1, (1,)),
        ]
        first = self.client.get("/documents/policy.pdf/conversation")
        conversation_id = first.json()["conversation_id"]
        saved = self.client.post(
            f"/conversations/{conversation_id}/messages",
            json={"role": "user", "text": "Question about this policy"},
        )
        restored = self.client.get("/documents/policy.pdf/conversation")
        missing = self.client.get("/documents/missing.pdf/conversation")

        self.assertEqual(first.status_code, 200)
        self.assertEqual(saved.status_code, 201)
        self.assertEqual(restored.json()["conversation_id"], conversation_id)
        self.assertEqual(
            [message["text"] for message in restored.json()["messages"]],
            ["Question about this policy"],
        )
        self.assertNotEqual(
            self.client.get("/documents/other.pdf/conversation")
            .json()["conversation_id"],
            conversation_id,
        )
        self.assertEqual(missing.status_code, 404)

    def test_lists_indexed_documents(self) -> None:
        self.vector_store.list_documents.return_value = [
            StoredDocument("policy.pdf", 4, (1, 2))
        ]

        response = self.client.get("/documents")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "documents": [
                    {
                        "filename": "policy.pdf",
                        "chunk_count": 4,
                        "page_numbers": [1, 2],
                    }
                ]
            },
        )

    def test_returns_service_unavailable_when_listing_fails(self) -> None:
        self.vector_store.list_documents.side_effect = VectorStoreError(
            "database unavailable"
        )

        response = self.client.get("/documents")

        self.assertEqual(response.status_code, 503)

    def test_handles_failures_while_resolving_service_dependencies(self) -> None:
        def unavailable_store():
            raise VectorStoreError("database unavailable")

        app.dependency_overrides[get_vector_store] = unavailable_store
        store_response = self.client.get("/documents")

        def unavailable_pipeline():
            raise RAGPipelineError("generation unavailable")

        app.dependency_overrides[get_rag_pipeline] = unavailable_pipeline
        pipeline_response = self.client.post(
            "/ask",
            json={"question": "Question?"},
        )

        self.assertEqual(store_response.status_code, 503)
        self.assertEqual(pipeline_response.status_code, 502)

    def test_deletes_existing_document_and_returns_not_found_otherwise(self) -> None:
        self.vector_store.list_documents.return_value = [
            StoredDocument("policy.pdf", 2, (1,))
        ]
        conversation = self.conversation_storage.get_or_create("policy.pdf")
        self.conversation_storage.append_message(
            conversation["conversation_id"],
            {"role": "user", "text": "Question"},
        )

        deleted = self.client.delete("/documents/policy.pdf")
        missing = self.client.delete("/documents/unknown.pdf")
        orphaned_message = self.client.post(
            f"/conversations/{conversation['conversation_id']}/messages",
            json={"role": "user", "text": "Question"},
        )

        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(
            deleted.json(),
            {"status": "deleted", "filename": "policy.pdf"},
        )
        self.assertEqual(missing.status_code, 404)
        self.vector_store.delete_document.assert_called_once_with("policy.pdf")
        self.document_storage.delete.assert_called_once_with("policy.pdf")
        self.assertEqual(orphaned_message.status_code, 404)

    def test_pdf_preview_and_download_serve_the_original(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        document_storage = DocumentStorage(temporary_directory.name)
        app.dependency_overrides[get_document_storage] = lambda: document_storage
        pdf_document = pymupdf.open()
        pdf_document.new_page().insert_text((72, 72), "PDF preview content")
        original = pdf_document.tobytes()
        pdf_document.close()
        document_storage.save("manual.pdf", original)
        self.vector_store.list_documents.return_value = [
            StoredDocument("manual.pdf", 1, (1,))
        ]

        preview = self.client.get("/documents/manual.pdf/preview")
        download = self.client.get("/documents/manual.pdf/download")

        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.headers["content-type"], "application/pdf")
        self.assertTrue(
            preview.headers["content-disposition"].startswith("inline;")
        )
        self.assertEqual(preview.content, original)
        self.assertEqual(download.status_code, 200)
        self.assertTrue(
            download.headers["content-disposition"].startswith("attachment;")
        )
        self.assertEqual(download.content, original)

    def test_docx_and_txt_previews_return_extracted_plain_text(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        document_storage = DocumentStorage(temporary_directory.name)
        app.dependency_overrides[get_document_storage] = lambda: document_storage

        docx_document = Document()
        docx_document.add_paragraph("DOCX preview text")
        docx_data = BytesIO()
        docx_document.save(docx_data)
        original_docx = docx_data.getvalue()
        document_storage.save("notes.docx", original_docx)
        document_storage.save("readme.txt", b"TXT preview text")
        self.vector_store.list_documents.return_value = [
            StoredDocument("notes.docx", 1, ()),
            StoredDocument("readme.txt", 1, ()),
        ]

        docx_preview = self.client.get("/documents/notes.docx/preview")
        txt_preview = self.client.get("/documents/readme.txt/preview")
        docx_download = self.client.get("/documents/notes.docx/download")

        self.assertEqual(docx_preview.status_code, 200)
        self.assertEqual(docx_preview.text, "DOCX preview text")
        self.assertTrue(
            docx_preview.headers["content-type"].startswith("text/plain")
        )
        self.assertTrue(
            docx_preview.headers["content-disposition"].startswith("inline;")
        )
        self.assertEqual(txt_preview.status_code, 200)
        self.assertEqual(txt_preview.text, "TXT preview text")
        self.assertEqual(docx_download.content, original_docx)
        self.assertEqual(
            docx_download.headers["content-type"],
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        self.assertTrue(
            docx_download.headers["content-disposition"].startswith(
                "attachment;"
            )
        )

    def test_preview_requires_an_indexed_document_and_stored_original(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        document_storage = DocumentStorage(temporary_directory.name)
        app.dependency_overrides[get_document_storage] = lambda: document_storage
        document_storage.save("unindexed.txt", b"Private file")
        self.vector_store.list_documents.return_value = []

        unindexed = self.client.get("/documents/unindexed.txt/preview")
        self.vector_store.list_documents.return_value = [
            StoredDocument("missing.txt", 1, ())
        ]
        missing_original = self.client.get("/documents/missing.txt/download")

        self.assertEqual(unindexed.status_code, 404)
        self.assertEqual(missing_original.status_code, 404)
        self.assertNotIn(temporary_directory.name, unindexed.text)
        self.assertNotIn(temporary_directory.name, missing_original.text)

    def test_rejects_path_traversal_in_preview_filename(self) -> None:
        response = self.client.get(
            "/documents/%2E%2E%2Foutside.txt/preview"
        )

        self.assertIn(response.status_code, {400, 404})
        self.assertNotIn("outside", response.text)

    def test_delete_removes_original_file(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        document_storage = DocumentStorage(temporary_directory.name)
        app.dependency_overrides[get_document_storage] = lambda: document_storage
        document_path = document_storage.save("manual.pdf", b"PDF bytes")
        self.vector_store.list_documents.return_value = [
            StoredDocument("manual.pdf", 1, (1,))
        ]

        response = self.client.delete("/documents/manual.pdf")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(document_path.exists())

    def test_returns_service_unavailable_when_original_storage_fails(self) -> None:
        self.document_storage.save.side_effect = DocumentStorageError(
            "storage unavailable"
        )
        with patch(
            "app.main.generate_embeddings",
            return_value=[[0.1, 0.2]],
        ):
            response = self.client.post(
                "/documents/upload",
                files={"file": ("notes.txt", b"Valid source text", "text/plain")},
            )

        self.assertEqual(response.status_code, 503)

    def test_cors_allows_configured_frontend_origin_only(self) -> None:
        allowed = self.client.options(
            "/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        denied = self.client.options(
            "/health",
            headers={
                "Origin": "https://unconfigured.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        firebase = self.client.options(
            "/health",
            headers={
                "Origin": "https://documinda1.web.app",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )

        self.assertEqual(
            allowed.headers.get("access-control-allow-origin"),
            "http://localhost:5173",
        )
        self.assertNotIn("access-control-allow-origin", denied.headers)
        self.assertEqual(
            firebase.headers.get("access-control-allow-origin"),
            "https://documinda1.web.app",
        )


if __name__ == "__main__":
    unittest.main()
