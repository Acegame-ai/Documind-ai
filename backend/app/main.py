"""FastAPI endpoints for document indexing and question answering."""

import logging
import os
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
from app.conversation_storage import (
    ConversationNotFound,
    ConversationStorage,
    ConversationStorageError,
)
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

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
from app.embeddings import EmbeddingGenerationError, generate_embeddings
from app.rag import RAGPipeline, RAGPipelineError
from app.summarization import (
    DocumentSummarizationError,
    summarize_document,
)
from app.gemini_service import generate_document_summary
from app.vector_store import (
    StoredDocument,
    VectorStore,
    VectorStoreError,
)


DEFAULT_MAX_UPLOAD_SIZE_MB = 10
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
    value = os.environ.get(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    if "*" in origins:
        raise RuntimeError(
            "CORS_ALLOWED_ORIGINS must contain explicit origins, not '*'."
        )
    return origins


MAX_UPLOAD_SIZE_BYTES = _read_max_upload_size()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="DocuMind AI API",
    description="Document upload and grounded question answering.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_read_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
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
def get_vector_store() -> VectorStore:
    """Return the process-wide persistent vector store."""
    return VectorStore()


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """Return a RAG pipeline sharing the application's vector store."""
    return RAGPipeline(vector_store=get_vector_store())


@lru_cache(maxsize=1)
def get_document_storage() -> DocumentStorage:
    """Return the process-wide original document storage."""
    return DocumentStorage()


@lru_cache(maxsize=1)
def get_conversation_storage() -> ConversationStorage:
    """Return the process-wide persistent conversation store."""
    return ConversationStorage()


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Report that the API process is responsive."""
    return HealthResponse(status="ok")


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=201,
)
async def upload_document(
    file: UploadFile = File(...),
    vector_store: VectorStore = Depends(get_vector_store),
    document_storage: DocumentStorage = Depends(get_document_storage),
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
        result = await run_in_threadpool(
            _index_document,
            file_bytes,
            filename,
            vector_store,
        )
    except UnsupportedDocumentTypeError as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    except EmptyDocumentError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except DocumentProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    await run_in_threadpool(document_storage.save, filename, file_bytes)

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
    vector_store: VectorStore = Depends(get_vector_store),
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
    vector_store: VectorStore = Depends(get_vector_store),
    conversation_storage: ConversationStorage = Depends(get_conversation_storage),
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
    conversation_storage: ConversationStorage = Depends(get_conversation_storage),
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
    vector_store: VectorStore = Depends(get_vector_store),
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
    vector_store: VectorStore = Depends(get_vector_store),
    document_storage: DocumentStorage = Depends(get_document_storage),
    conversation_storage: ConversationStorage = Depends(get_conversation_storage),
) -> DeleteResponse:
    """Delete an indexed document by its uploaded filename."""
    if not filename.strip():
        raise HTTPException(status_code=400, detail="A filename is required.")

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
    vector_store: VectorStore = Depends(get_vector_store),
    document_storage: DocumentStorage = Depends(get_document_storage),
) -> Response:
    """Preview a PDF inline or return extracted text for DOCX and TXT."""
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
    vector_store: VectorStore = Depends(get_vector_store),
    document_storage: DocumentStorage = Depends(get_document_storage),
) -> Response:
    """Download an original only when it is indexed and stored."""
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


def _get_indexed_original_path(
    filename: str,
    vector_store: VectorStore,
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


def _index_document(
    file_bytes: bytes,
    filename: str,
    vector_store: VectorStore,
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


def _document_info(document: StoredDocument) -> DocumentInfo:
    return DocumentInfo(
        filename=document.filename,
        chunk_count=document.chunk_count,
        page_numbers=list(document.page_numbers),
    )
