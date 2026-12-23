"""FastAPI endpoints for document indexing and question answering."""

import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
)
from app.auth import (
    DATABASE_URL_ENV,
    get_current_owner_uid,
    verify_firebase_admin_configuration,
)
from app.conversation_storage import (
    ConversationNotFound,
    ConversationStorage,
    ConversationStorageError,
)
from app.database import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseOperationError,
    PostgresDatabase,
    get_database,
)
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool
import uvicorn

load_dotenv()

from app.chunking import TextChunk, chunk_document
from app.document_processor import (
    DocumentProcessingError,
    EmptyDocumentError,
    ExtractedPage,
    UnsupportedDocumentTypeError,
    extract_document,
)


from app.document_storage import (
    DocumentStorage,
    DocumentStorageError,
    InvalidDocumentFilename,
    StoredDocumentNotFound,
)
from app.postgres_document_store import (
    DocumentRecord,
    DuplicateDocumentError,
    PostgresDocumentStore,
)
from app.postgres_conversation_storage import PostgresConversationStorage
from app.embeddings import EmbeddingGenerationError, generate_embeddings
from app.rag import RAGPipeline, RAGPipelineError
from app.postgres_vector_store import PostgresVectorStore
from app.summarization import (
    DocumentSummarizationError,
    summarize_document,
)
from app.gemini_service import API_KEY_ENV, generate_document_summary
from app.vector_store import (
    StoredDocument,
    VectorStore,
    VectorStoreBackend,
    VectorStoreError,
)
from app.supabase_storage import (
    SupabaseDocumentStorage,
    SupabaseStorageConfigurationError,
    SupabaseStorageSettings,
)


DEFAULT_MAX_UPLOAD_SIZE_MB = 10
DEFAULT_PORT = 8000
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://documinda1.web.app",
    "https://documinda1.firebaseapp.com",
]
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
DOCUMENT_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    ),
    ".txt": "text/plain",
}


def _read_max_upload_size() -> int:
    value = os.environ.get(
        "MAX_UPLOAD_SIZE_MB",
        str(DEFAULT_MAX_UPLOAD_SIZE_MB),
    )
    try:
        size_mb = int(value)
    except ValueError as error:
        raise RuntimeError("MAX_UPLOAD_SIZE_MB must be a positive integer.") from error
    if size_mb <= 0:
        raise RuntimeError("MAX_UPLOAD_SIZE_MB must be a positive integer.")
    return size_mb * 1024 * 1024


def _read_allowed_origins() -> list[str]:
    value = os.environ.get("CORS_ORIGINS")
    if value is None:
        value = os.environ.get("CORS_ALLOWED_ORIGINS")
    if value is None:
        return DEFAULT_CORS_ORIGINS.copy()
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    if "*" in origins:
        raise RuntimeError(
            "CORS_ORIGINS must contain explicit origins, not '*'."
        )
    if "CORS_ORIGINS" not in os.environ:
        origins.extend(DEFAULT_CORS_ORIGINS)
    return list(dict.fromkeys(origins))


def get_render_port() -> int:
    """Return a validated Render PORT, or the local development default."""
    value = os.environ.get("PORT", str(DEFAULT_PORT)).strip()
    try:
        port = int(value)
    except ValueError as error:
        raise RuntimeError("PORT must be an integer from 1 to 65535.") from error
    if port < 1 or port > 65535:
        raise RuntimeError("PORT must be an integer from 1 to 65535.")
    return port


MAX_UPLOAD_SIZE_BYTES = _read_max_upload_size()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize production resources and close the database pool on shutdown."""
    try:
        yield
    finally:
        try:
            database = get_database()
        except (
            DatabaseConfigurationError,
            DatabaseConnectionError,
            DatabaseOperationError,
        ):
            database = None
        if database is not None:
            database.close()


app = FastAPI(
    title="DocuMind AI API",
    description="Document upload and grounded question answering.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_read_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(RAGPipelineError)
async def handle_rag_pipeline_error(
    _request: Request,
    _error: RAGPipelineError,
) -> JSONResponse:
    cause = _error.__cause__
    logger.error(
        "Question-answering request failed; exception_type=%s cause_type=%s",
        type(_error).__name__,
        type(cause).__name__ if cause is not None else "none",
    )
    return JSONResponse(
        status_code=502,
        content={
            "detail": "The question-answering service could not complete the request."
        },
    )


@app.exception_handler(EmbeddingGenerationError)
async def handle_embedding_error(
    _request: Request,
    _error: EmbeddingGenerationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "Document processing is temporarily unavailable."},
    )


@app.exception_handler(VectorStoreError)
async def handle_vector_store_error(
    _request: Request,
    _error: VectorStoreError,
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "The document store is temporarily unavailable."},
    )


@app.exception_handler(DocumentStorageError)
async def handle_document_storage_error(
    _request: Request,
    _error: DocumentStorageError,
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": "Original document storage is temporarily unavailable."
        },
    )


@app.exception_handler(ConversationStorageError)
async def handle_conversation_storage_error(
    _request: Request,
    _error: ConversationStorageError,
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "Conversation history is temporarily unavailable."},
    )


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    database: Literal["local", "ready", "not_ready"]
    storage: Literal["local", "ready", "not_ready"]
    generation: Literal["ready", "not_ready"]
    authentication: Literal["local", "not_configured", "ready"]


class UploadResponse(BaseModel):
    status: Literal["uploaded"]
    filename: str
    page_count: int | None
    characters_extracted: int
    chunks_created: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    filename_filter: str | None = None
    n_results: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty.")
        return value.strip()

    @field_validator("filename_filter")
    @classmethod
    def filename_filter_must_not_be_blank(
        cls,
        value: str | None,
    ) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("filename_filter must not be empty.")
        return value


class SourceResponse(BaseModel):
    filename: str
    page_numbers: list[int]


class PassageResponse(BaseModel):
    chunk_id: str
    text: str
    filename: str
    page_number: int | None
    distance: float | None


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    passages: list[PassageResponse]


class SummaryResponse(BaseModel):
    filename: str
    summary: str
    chunk_count: int
    page_numbers: list[int]


class DocumentInfo(BaseModel):
    filename: str
    chunk_count: int
    page_numbers: list[int]


class DocumentsResponse(BaseModel):
    documents: list[DocumentInfo]


class ConversationAnswer(BaseModel):
    answer: str
    sources: list[SourceResponse]


class ConversationMessageRequest(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=50_000)
    response: ConversationAnswer | None = None
    error: str | None = Field(default=None, max_length=2_000)


class ConversationResponse(BaseModel):
    document_id: str
    conversation_id: str
    filename: str
    messages: list[dict[str, object]]


class DeleteResponse(BaseModel):
    status: Literal["deleted"]
    filename: str


@dataclass(frozen=True)
class _IndexedDocument:
    page_count: int | None
    characters_extracted: int
    chunks_created: int


@lru_cache(maxsize=1)
def get_local_vector_store() -> VectorStore:
    """Return the process-wide local ChromaDB vector store."""
    return VectorStore()


def get_configured_database() -> PostgresDatabase | None:
    """Resolve the optional production database without accepting request data."""
    try:
        return get_database()
    except DatabaseConfigurationError as error:
        raise HTTPException(
            status_code=503,
            detail="The document database configuration is invalid.",
        ) from error
    except DatabaseConnectionError as error:
        raise HTTPException(
            status_code=503,
            detail="The document database is unavailable.",
        ) from error


def get_vector_store(
    owner_uid: str = Depends(get_current_owner_uid),
    database=Depends(get_configured_database),
) -> VectorStoreBackend:
    """Select the configured backend and bind PostgreSQL to a trusted owner."""
    if database is None:
        return get_local_vector_store()
    return PostgresVectorStore(database, owner_uid)


def get_document_store(
    owner_uid: str = Depends(get_current_owner_uid),
    database=Depends(get_configured_database),
) -> PostgresDocumentStore | None:
    if database is None:
        return None
    return PostgresDocumentStore(database, owner_uid)


def get_rag_pipeline(
    vector_store: VectorStoreBackend = Depends(get_vector_store),
) -> RAGPipeline:
    """Create a request-scoped pipeline using the request's vector-store owner."""
    return RAGPipeline(vector_store=vector_store)


@lru_cache(maxsize=1)
def get_document_storage() -> DocumentStorage | SupabaseDocumentStorage:
    """Choose local filesystem or private Supabase Storage by environment."""
    database = get_configured_database()
    if database is None:
        return DocumentStorage()
    try:
        return SupabaseDocumentStorage(
            SupabaseStorageSettings.from_environment()
        )
    except SupabaseStorageConfigurationError as error:
        raise HTTPException(
            status_code=503,
            detail="Private document storage is not configured.",
        ) from error


@lru_cache(maxsize=1)
def get_local_conversation_storage() -> ConversationStorage:
    return ConversationStorage()


def get_conversation_storage(
    owner_uid: str = Depends(get_current_owner_uid),
    database: PostgresDatabase | None = Depends(get_configured_database),
) -> ConversationStorage | PostgresConversationStorage:
    """Choose local SQLite or owner-bound PostgreSQL conversation persistence."""
    if database is None:
        return get_local_conversation_storage()
    return PostgresConversationStorage(database, owner_uid)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Report lightweight liveness without checking external dependencies."""
    return HealthResponse(status="ok")


@app.get("/health/ready", response_model=ReadinessResponse)
async def readiness_check() -> ReadinessResponse:
    """Report whether configured production dependencies are usable."""
    if DATABASE_URL_ENV not in os.environ:
        result = ReadinessResponse(
            status="ready",
            database="local",
            storage="local",
            generation="ready",
            authentication="local",
        )
        return result

    database_status: Literal["ready", "not_ready"] = "not_ready"
    try:
        database = get_database()
        if database is not None:
            await run_in_threadpool(
                _verify_database_connection,
                database,
            )
            database_status = "ready"
    except (
        DatabaseConfigurationError,
        DatabaseConnectionError,
        DatabaseOperationError,
    ):
        database_status = "not_ready"

    storage_status: Literal["ready", "not_ready"] = "not_ready"
    try:
        SupabaseStorageSettings.from_environment()
        storage_status = "ready"
    except SupabaseStorageConfigurationError:
        storage_status = "not_ready"

    generation_status: Literal["ready", "not_ready"] = (
        "ready"
        if os.environ.get(API_KEY_ENV, "").strip()
        else "not_ready"
    )
    authentication_status: Literal["ready", "not_configured"] = "not_configured"
    try:
        verify_firebase_admin_configuration()
        authentication_status = "ready"
    except RuntimeError:
        authentication_status = "not_configured"
    status: Literal["ready", "not_ready"] = (
        "ready"
        if (
            database_status == "ready"
            and storage_status == "ready"
            and generation_status == "ready"
            and authentication_status == "ready"
        )
        else "not_ready"
    )
    result = ReadinessResponse(
        status=status,
        database=database_status,
        storage=storage_status,
        generation=generation_status,
        authentication=authentication_status,
    )
    if status == "not_ready":
        raise HTTPException(
            status_code=503,
            detail="Production readiness checks did not pass.",
        )
    return result


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=201,
)
async def upload_document(
    file: UploadFile = File(...),
    owner_uid: str = Depends(get_current_owner_uid),
    vector_store: VectorStoreBackend = Depends(get_vector_store),
    document_storage: DocumentStorage | SupabaseDocumentStorage = Depends(
        get_document_storage
    ),
    document_store: PostgresDocumentStore | None = Depends(get_document_store),
) -> UploadResponse:
    """Extract, chunk, embed, and store an uploaded document."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required.")

    filename = Path(file.filename).name
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a PDF, DOCX, or TXT file.",
        )
    try:
        document_storage.validate_filename(filename)
    except InvalidDocumentFilename as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid document filename.",
        ) from error
    existing_documents = await run_in_threadpool(vector_store.list_documents)
    if any(
        document.filename.casefold() == filename.casefold()
        for document in existing_documents
    ):
        raise HTTPException(
            status_code=409,
            detail=(
                "A document with this filename already exists. Delete it before "
                "uploading another file with the same name."
            ),
        )
    if file.size is not None and file.size > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="The uploaded file exceeds the maximum allowed size.",
        )

    try:
        file_bytes = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    finally:
        await file.close()
    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="The uploaded file exceeds the maximum allowed size.",
        )

    try:
        if isinstance(document_storage, SupabaseDocumentStorage):
            if document_store is None:
                raise HTTPException(
                    status_code=503,
                    detail="Production document metadata is unavailable.",
                )
            result = await run_in_threadpool(
                _upload_postgres_document,
                file_bytes,
                filename,
                owner_uid,
                vector_store,
                document_storage,
                document_store,
            )
        else:
            result = await run_in_threadpool(
                _index_document,
                file_bytes,
                filename,
                vector_store,
            )
            try:
                await run_in_threadpool(
                    document_storage.save,
                    filename,
                    file_bytes,
                )
            except Exception:
                await run_in_threadpool(vector_store.delete_document, filename)
                raise
    except DuplicateDocumentError as error:
        raise HTTPException(
            status_code=409,
            detail=(
                "A document with this filename already exists. Delete it before "
                "uploading another file with the same name."
            ),
        ) from error
    except UnsupportedDocumentTypeError as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    except EmptyDocumentError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except DocumentProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return UploadResponse(
        status="uploaded",
        filename=filename,
        page_count=result.page_count,
        characters_extracted=result.characters_extracted,
        chunks_created=result.chunks_created,
    )


@app.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    _owner_uid: str = Depends(get_current_owner_uid),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> AskResponse:
    """Return a grounded answer and its retrieved source passages."""
    result = await run_in_threadpool(
        pipeline.answer_question,
        request.question,
        request.filename_filter,
        request.n_results,
    )

    return AskResponse(
        answer=result.answer,
        sources=[
            SourceResponse(
                filename=source.filename,
                page_numbers=list(source.page_numbers),
            )
            for source in result.sources
        ],
        passages=[
            PassageResponse(
                chunk_id=passage.chunk_id,
                text=passage.text,
                filename=passage.filename,
                page_number=passage.page_number,
                distance=passage.distance,
            )
            for passage in result.passages
        ],
    )


@app.post(
    "/documents/{filename}/summarize",
    response_model=SummaryResponse,
)
async def summarize_uploaded_document(
    filename: str,
    _owner_uid: str = Depends(get_current_owner_uid),
    vector_store: VectorStoreBackend = Depends(get_vector_store),
    document_storage: DocumentStorage = Depends(get_document_storage),
) -> SummaryResponse:
    """Summarise every indexed chunk for one document in document order."""
    try:
        document_storage.validate_filename(filename)
    except InvalidDocumentFilename as error:
        raise HTTPException(status_code=400, detail="Invalid document filename.") from error

    documents = await run_in_threadpool(vector_store.list_documents)
    if not any(document.filename == filename for document in documents):
        raise HTTPException(
            status_code=404,
            detail=f"Document '{filename}' was not found.",
        )

    chunks = await run_in_threadpool(
        vector_store.get_document_chunks,
        filename,
    )
    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="The document has no searchable text to summarise.",
        )

    try:
        result = await run_in_threadpool(
            summarize_document,
            chunks,
            generate_document_summary,
        )
    except DocumentSummarizationError as error:
        raise RAGPipelineError(
            "The document summarisation service could not complete the request."
        ) from error

    return SummaryResponse(
        filename=result.filename,
        summary=result.summary,
        chunk_count=result.chunk_count,
        page_numbers=list(result.page_numbers),
    )


@app.get(
    "/documents/{filename}/conversation",
    response_model=ConversationResponse,
)
async def get_document_conversation(
    filename: str,
    _owner_uid: str = Depends(get_current_owner_uid),
    vector_store: VectorStoreBackend = Depends(get_vector_store),
    conversation_storage: ConversationStorage | PostgresConversationStorage = Depends(
        get_conversation_storage
    ),
) -> ConversationResponse:
    """Get or create the stable conversation associated with an indexed file."""
    try:
        DocumentStorage.validate_filename(filename)
    except InvalidDocumentFilename as error:
        raise HTTPException(status_code=400, detail="Invalid document filename.") from error

    documents = await run_in_threadpool(vector_store.list_documents)
    if not any(document.filename == filename for document in documents):
        raise HTTPException(status_code=404, detail="Document was not found.")
    conversation = await run_in_threadpool(
        conversation_storage.get_or_create,
        filename,
    )
    return ConversationResponse(**conversation)


@app.post(
    "/conversations/{conversation_id}/messages",
    response_model=dict[str, object],
    status_code=201,
)
async def append_conversation_message(
    conversation_id: str,
    message: ConversationMessageRequest,
    _owner_uid: str = Depends(get_current_owner_uid),
    conversation_storage: ConversationStorage | PostgresConversationStorage = Depends(
        get_conversation_storage
    ),
) -> dict[str, object]:
    """Persist one message without storing retrieved document passages."""
    payload: dict[str, object] = {
        "role": message.role,
        "text": message.text,
    }
    if message.response is not None:
        payload["response"] = message.response.model_dump()
    if message.error is not None:
        payload["error"] = message.error
    try:
        return await run_in_threadpool(
            conversation_storage.append_message,
            conversation_id,
            payload,
        )
    except ConversationNotFound as error:
        raise HTTPException(
            status_code=404,
            detail="Conversation was not found.",
        ) from error


@app.get("/documents", response_model=DocumentsResponse)
async def list_documents(
    _owner_uid: str = Depends(get_current_owner_uid),
    vector_store: VectorStoreBackend = Depends(get_vector_store),
) -> DocumentsResponse:
    """List indexed documents, summarized from stored chunk metadata."""
    documents = await run_in_threadpool(vector_store.list_documents)

    return DocumentsResponse(
        documents=[_document_info(document) for document in documents]
    )


@app.delete(
    "/documents/{filename}",
    response_model=DeleteResponse,
)
async def delete_document(
    filename: str,
    owner_uid: str = Depends(get_current_owner_uid),
    vector_store: VectorStoreBackend = Depends(get_vector_store),
    document_storage: DocumentStorage | SupabaseDocumentStorage = Depends(
        get_document_storage
    ),
    conversation_storage: ConversationStorage | PostgresConversationStorage = Depends(
        get_conversation_storage
    ),
    document_store: PostgresDocumentStore | None = Depends(get_document_store),
) -> DeleteResponse:
    """Delete an indexed document by its uploaded filename."""
    if not filename.strip():
        raise HTTPException(status_code=400, detail="A filename is required.")

    if isinstance(document_storage, SupabaseDocumentStorage):
        if document_store is None:
            raise HTTPException(
                status_code=503,
                detail="Production document metadata is unavailable.",
            )
        record = await run_in_threadpool(
            document_store.get_by_filename,
            filename,
        )
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{filename}' was not found.",
            )
        await run_in_threadpool(
            _delete_postgres_document,
            record,
            owner_uid,
            document_storage,
            document_store,
        )
        return DeleteResponse(status="deleted", filename=filename)

    documents = await run_in_threadpool(vector_store.list_documents)
    if not any(document.filename == filename for document in documents):
        raise HTTPException(
            status_code=404,
            detail=f"Document '{filename}' was not found.",
        )
    await run_in_threadpool(vector_store.delete_document, filename)
    await run_in_threadpool(document_storage.delete, filename)
    await run_in_threadpool(conversation_storage.delete_document, filename)

    return DeleteResponse(status="deleted", filename=filename)


@app.get("/documents/{filename}/preview")
async def preview_document(
    filename: str,
    owner_uid: str = Depends(get_current_owner_uid),
    vector_store: VectorStoreBackend = Depends(get_vector_store),
    document_storage: DocumentStorage | SupabaseDocumentStorage = Depends(
        get_document_storage
    ),
    document_store: PostgresDocumentStore | None = Depends(get_document_store),
) -> Response:
    """Preview a PDF inline or return extracted text for DOCX and TXT."""
    if isinstance(document_storage, SupabaseDocumentStorage):
        record, original = await run_in_threadpool(
            _read_postgres_original,
            filename,
            owner_uid,
            document_storage,
            document_store,
        )
        extension = Path(record.filename).suffix.lower()
        headers = {"X-Content-Type-Options": "nosniff"}
        if extension == ".pdf":
            headers["Content-Disposition"] = (
                f"inline; filename*=UTF-8''{quote(record.filename, safe='')}"
            )
            return Response(
                content=original,
                media_type=DOCUMENT_MEDIA_TYPES[extension],
                headers=headers,
            )
        try:
            text = _extract_preview_text_from_bytes(original, record.filename)
        except DocumentProcessingError as error:
            raise HTTPException(
                status_code=500,
                detail="The stored document could not be previewed.",
            ) from error
        headers["Content-Disposition"] = (
            f"inline; filename*=UTF-8''{quote(record.filename, safe='')}"
        )
        return PlainTextResponse(
            text,
            media_type="text/plain; charset=utf-8",
            headers=headers,
        )

    path = await run_in_threadpool(
        _get_indexed_original_path,
        filename,
        vector_store,
        document_storage,
    )
    extension = Path(filename).suffix.lower()
    headers = {"X-Content-Type-Options": "nosniff"}
    if extension == ".pdf":
        return FileResponse(
            path,
            media_type=DOCUMENT_MEDIA_TYPES[extension],
            filename=filename,
            content_disposition_type="inline",
            headers=headers,
        )

    try:
        text = await run_in_threadpool(
            _extract_preview_text,
            document_storage,
            filename,
        )
    except DocumentProcessingError as error:
        raise HTTPException(
            status_code=500,
            detail="The stored document could not be previewed.",
        ) from error

    headers["Content-Disposition"] = (
        f"inline; filename*=UTF-8''{quote(filename, safe='')}"
    )
    return PlainTextResponse(
        text,
        media_type="text/plain; charset=utf-8",
        headers=headers,
    )


@app.get("/documents/{filename}/download")
async def download_document(
    filename: str,
    owner_uid: str = Depends(get_current_owner_uid),
    vector_store: VectorStoreBackend = Depends(get_vector_store),
    document_storage: DocumentStorage | SupabaseDocumentStorage = Depends(
        get_document_storage
    ),
    document_store: PostgresDocumentStore | None = Depends(get_document_store),
) -> Response:
    """Download an original only when it is indexed and stored."""
    if isinstance(document_storage, SupabaseDocumentStorage):
        record, original = await run_in_threadpool(
            _read_postgres_original,
            filename,
            owner_uid,
            document_storage,
            document_store,
        )
        extension = Path(record.filename).suffix.lower()
        return Response(
            content=original,
            media_type=DOCUMENT_MEDIA_TYPES[extension],
            headers={
                "Content-Disposition":
                    f"attachment; filename*=UTF-8''{quote(record.filename, safe='')}",
                "X-Content-Type-Options": "nosniff",
            },
        )

    path = await run_in_threadpool(
        _get_indexed_original_path,
        filename,
        vector_store,
        document_storage,
    )
    extension = Path(filename).suffix.lower()
    return FileResponse(
        path,
        media_type=DOCUMENT_MEDIA_TYPES[extension],
        filename=filename,
        content_disposition_type="attachment",
        headers={"X-Content-Type-Options": "nosniff"},
    )


def _verify_database_connection(database: PostgresDatabase) -> None:
    with database.connection() as connection:
        connection.execute("SELECT 1").fetchone()


def _get_indexed_original_path(
    filename: str,
    vector_store: VectorStoreBackend,
    document_storage: DocumentStorage,
) -> Path:
    try:
        document_storage.validate_filename(filename)
    except InvalidDocumentFilename as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid document filename.",
        ) from error

    documents = vector_store.list_documents()
    if not any(document.filename == filename for document in documents):
        raise HTTPException(status_code=404, detail="Document was not found.")

    try:
        return document_storage.get_path(filename)
    except StoredDocumentNotFound as error:
        raise HTTPException(
            status_code=404,
            detail=(
                "The original file is unavailable. Upload the document again "
                "to enable preview and download."
            ),
        ) from error
    except InvalidDocumentFilename as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid document filename.",
        ) from error


def _extract_preview_text(
    document_storage: DocumentStorage,
    filename: str,
) -> str:
    pages = extract_document(document_storage.read_bytes(filename), filename)
    return "\n\n".join(page.text for page in pages if page.text.strip())


def _extract_preview_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    pages = extract_document(file_bytes, filename)
    return "\n\n".join(page.text for page in pages if page.text.strip())


def _index_document(
    file_bytes: bytes,
    filename: str,
    vector_store: VectorStoreBackend,
) -> _IndexedDocument:
    pages: list[ExtractedPage] = extract_document(file_bytes, filename)
    chunks: list[TextChunk] = chunk_document(pages, filename)
    if not chunks:
        raise EmptyDocumentError("No searchable text was found in the document.")

    embeddings = generate_embeddings([chunk.text for chunk in chunks])
    ids = vector_store.add_chunks(chunks, embeddings)
    page_numbers = [
        page.page_number for page in pages if page.page_number is not None
    ]
    return _IndexedDocument(
        page_count=max(page_numbers) if page_numbers else None,
        characters_extracted=sum(len(page.text) for page in pages),
        chunks_created=len(ids),
    )


def _upload_postgres_document(
    file_bytes: bytes,
    filename: str,
    owner_uid: str,
    vector_store: VectorStoreBackend,
    document_storage: SupabaseDocumentStorage,
    document_store: PostgresDocumentStore,
) -> _IndexedDocument:
    pages = extract_document(file_bytes, filename)
    chunks = chunk_document(pages, filename)
    if not chunks:
        raise EmptyDocumentError("No searchable text was found in the document.")
    embeddings = generate_embeddings([chunk.text for chunk in chunks])
    document_id = str(uuid.uuid4())
    storage_path = document_storage.object_path(
        owner_uid,
        document_id,
        filename,
    )
    document_storage.save(
        filename,
        file_bytes,
        owner_uid=owner_uid,
        storage_path=storage_path,
    )
    metadata_created = False
    try:
        document_store.create(
            document_id,
            filename,
            storage_path,
            Path(filename).suffix.lower().lstrip("."),
            len(file_bytes),
        )
        metadata_created = True
        ids = vector_store.add_chunks(chunks, embeddings)
    except Exception as error:
        if metadata_created:
            try:
                document_store.delete(document_id)
            except Exception:
                logger.exception(
                    "Could not roll back production document metadata after "
                    "upload failure."
                )
                raise VectorStoreError(
                    "Document indexing failed and its metadata could not be "
                    "rolled back. The original was retained for recovery."
                ) from error
        try:
            document_storage.delete(storage_path, owner_uid=owner_uid)
        except Exception as cleanup_error:
            logger.exception(
                "Could not remove production document object after upload failure."
            )
            raise DocumentStorageError(
                "Document indexing failed and its uploaded file could not be "
                "cleaned up. Contact support before retrying."
            ) from cleanup_error
        raise

    page_numbers = [
        page.page_number for page in pages if page.page_number is not None
    ]
    return _IndexedDocument(
        page_count=max(page_numbers) if page_numbers else None,
        characters_extracted=sum(len(page.text) for page in pages),
        chunks_created=len(ids),
    )


def _read_postgres_original(
    filename: str,
    owner_uid: str,
    document_storage: SupabaseDocumentStorage,
    document_store: PostgresDocumentStore | None,
) -> tuple[DocumentRecord, bytes]:
    try:
        document_storage.validate_filename(filename)
    except InvalidDocumentFilename as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid document filename.",
        ) from error
    if document_store is None:
        raise HTTPException(
            status_code=503,
            detail="Production document metadata is unavailable.",
        )
    record = document_store.get_by_filename(filename)
    if record is None:
        raise HTTPException(status_code=404, detail="Document was not found.")
    try:
        content = document_storage.read_bytes(
            record.storage_path,
            owner_uid=owner_uid,
        )
    except StoredDocumentNotFound as error:
        raise HTTPException(
            status_code=404,
            detail="The original file is unavailable.",
        ) from error
    return record, content


def _delete_postgres_document(
    record: DocumentRecord,
    owner_uid: str,
    document_storage: SupabaseDocumentStorage,
    document_store: PostgresDocumentStore,
) -> None:
    original = document_storage.read_bytes(
        record.storage_path,
        owner_uid=owner_uid,
    )
    document_storage.delete(record.storage_path, owner_uid=owner_uid)
    try:
        document_store.delete(record.id)
    except Exception as error:
        try:
            document_storage.save(
                record.filename,
                original,
                owner_uid=owner_uid,
                storage_path=record.storage_path,
                replace=True,
            )
        except Exception as cleanup_error:
            logger.exception(
                "Could not restore a production document object after metadata "
                "deletion failed."
            )
            raise DocumentStorageError(
                "Document deletion failed and the original could not be "
                "restored. Contact support before retrying."
            ) from cleanup_error
        raise error


def _document_info(document: StoredDocument) -> DocumentInfo:
    return DocumentInfo(
        filename=document.filename,
        chunk_count=document.chunk_count,
        page_numbers=list(document.page_numbers),
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=get_render_port(),
        reload=False,
    )
