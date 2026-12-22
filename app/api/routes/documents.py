"""Document ingestion endpoints."""

from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile, status

from app.api.deps import DocumentServiceDep
from app.core.config import get_settings
from app.core.exceptions import FileTooLargeError
from app.schemas.document import ChunkingStrategy, DocumentRead

router = APIRouter(prefix="/documents", tags=["Document Ingestion"])

_settings = get_settings()


@router.post("/upload", response_model=DocumentRead, status_code=status.HTTP_201_CREATED)
def upload_document(
    service: DocumentServiceDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    chunking_strategy: Annotated[
        ChunkingStrategy,
        Form(description="fixed = character windows, sentence = sentence-aware chunks"),
    ] = ChunkingStrategy.FIXED,
    chunk_size: Annotated[
        int, Form(gt=0, le=8000, description="Max characters per chunk")
    ] = _settings.default_chunk_size,
    chunk_overlap: Annotated[
        int, Form(ge=0, description="Overlap characters between consecutive chunks")
    ] = _settings.default_chunk_overlap,
) -> DocumentRead:
    # Cap the read at limit + 1 bytes to avoid loading oversized uploads into memory.
    limit = _settings.max_upload_size_bytes
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise FileTooLargeError(f"File is larger than the {_settings.max_upload_size_mb} MB limit.")

    document = service.ingest(
        filename=file.filename or "upload",
        data=data,
        strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return DocumentRead.model_validate(document)


@router.get("", response_model=list[DocumentRead])
def list_documents(service: DocumentServiceDep) -> list[DocumentRead]:
    return [DocumentRead.model_validate(doc) for doc in service.list_documents()]


@router.get("/{document_id}", response_model=DocumentRead)
def get_document(document_id: str, service: DocumentServiceDep) -> DocumentRead:
    return DocumentRead.model_validate(service.get_document(document_id))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, service: DocumentServiceDep) -> None:
    service.delete_document(document_id)
