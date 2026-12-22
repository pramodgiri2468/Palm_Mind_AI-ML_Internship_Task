"""FastAPI dependency providers."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.database import get_db
from app.services.booking_service import BookingService
from app.services.chat_memory import RedisChatMemory
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.embeddings import Embedder, FastEmbedEmbedder
from app.services.llm import LLMClient, OpenAICompatibleLLM
from app.services.vector_store import QdrantVectorStore


@lru_cache
def get_embedder() -> Embedder:
    return FastEmbedEmbedder(get_settings().embedding_model)


@lru_cache
def get_vector_store() -> QdrantVectorStore:
    settings = get_settings()
    if settings.qdrant_url:
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    else:
        client = QdrantClient(path=settings.qdrant_path)
    return QdrantVectorStore(client, settings.qdrant_collection, vector_size=get_embedder().dimension)


@lru_cache
def get_redis() -> Redis:
    return Redis.from_url(get_settings().redis_url, decode_responses=True)


@lru_cache
def get_llm() -> LLMClient:
    settings = get_settings()
    return OpenAICompatibleLLM(
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
    )


DbSession = Annotated[Session, Depends(get_db)]


def get_document_service(
    db: DbSession,
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[QdrantVectorStore, Depends(get_vector_store)],
) -> DocumentService:
    return DocumentService(db, embedder, vector_store, get_settings().max_upload_size_bytes)


def get_chat_memory(redis: Annotated[Redis, Depends(get_redis)]) -> RedisChatMemory:
    settings = get_settings()
    return RedisChatMemory(
        redis,
        max_messages=settings.chat_history_max_messages,
        ttl_seconds=settings.chat_history_ttl_seconds,
    )


def get_booking_service(db: DbSession) -> BookingService:
    return BookingService(db)


def get_chat_service(
    llm: Annotated[LLMClient, Depends(get_llm)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[QdrantVectorStore, Depends(get_vector_store)],
    memory: Annotated[RedisChatMemory, Depends(get_chat_memory)],
    booking_service: Annotated[BookingService, Depends(get_booking_service)],
) -> ChatService:
    return ChatService(
        llm=llm,
        embedder=embedder,
        vector_store=vector_store,
        memory=memory,
        booking_service=booking_service,
        top_k=get_settings().retrieval_top_k,
    )


DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
ChatMemoryDep = Annotated[RedisChatMemory, Depends(get_chat_memory)]
BookingServiceDep = Annotated[BookingService, Depends(get_booking_service)]
