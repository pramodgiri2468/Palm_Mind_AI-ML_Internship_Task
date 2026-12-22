"""Document ingestion pipeline: extract -> chunk -> embed -> store in Qdrant + SQL."""

import logging
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import EmptyDocumentError, FileTooLargeError, NotFoundError
from app.db.models import Document
from app.schemas.document import ChunkingStrategy
from app.services.chunking import get_chunker
from app.services.embeddings import Embedder
from app.services.text_extraction import extract_text, validate_extension
from app.services.vector_store import ChunkRecord, QdrantVectorStore

logger = logging.getLogger(__name__)

_CONTENT_TYPES: dict[str, str] = {".pdf": "application/pdf", ".txt": "text/plain"}


class DocumentService:
    def __init__(
        self,
        db: Session,
        embedder: Embedder,
        vector_store: QdrantVectorStore,
        max_upload_size_bytes: int,
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._vector_store = vector_store
        self._max_upload_size_bytes = max_upload_size_bytes

    def ingest(
        self,
        filename: str,
        data: bytes,
        strategy: ChunkingStrategy,
        chunk_size: int,
        chunk_overlap: int,
    ) -> Document:
        extension = validate_extension(filename)
        if len(data) > self._max_upload_size_bytes:
            raise FileTooLargeError(
                f"File is too large ({len(data)} bytes). Limit is {self._max_upload_size_bytes} bytes."
            )

        text = extract_text(filename, data)
        chunker = get_chunker(strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = chunker.chunk(text)
        if not chunks:
            raise EmptyDocumentError("The document did not produce any chunks.")
        logger.info("'%s' -> %d chunks (%s)", filename, len(chunks), strategy.value)

        vectors = self._embedder.embed_documents(chunks)
        document_id = str(uuid.uuid4())
        records = [
            ChunkRecord(document_id=document_id, filename=filename, chunk_index=i, text=chunk, vector=vector)
            for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        self._vector_store.upsert_chunks(records)

        document = Document(
            id=document_id,
            filename=filename,
            content_type=_CONTENT_TYPES[extension],
            file_size_bytes=len(data),
            num_characters=len(text),
            chunking_strategy=strategy.value,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            num_chunks=len(chunks),
        )
        try:
            self._db.add(document)
            self._db.commit()
        except Exception:
            # Roll back Qdrant vectors too if the SQL insert fails.
            self._db.rollback()
            self._vector_store.delete_document(document_id)
            raise
        self._db.refresh(document)
        return document

    def list_documents(self) -> list[Document]:
        return list(self._db.scalars(select(Document).order_by(Document.created_at.desc())))

    def get_document(self, document_id: str) -> Document:
        document = self._db.get(Document, document_id)
        if document is None:
            raise NotFoundError(f"Document '{document_id}' not found.")
        return document

    def delete_document(self, document_id: str) -> None:
        document = self.get_document(document_id)
        self._vector_store.delete_document(document_id)
        self._db.delete(document)
        self._db.commit()
