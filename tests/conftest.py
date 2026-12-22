"""Test fixtures using in-memory Qdrant, fakeredis, SQLite, and fake embedder/LLM."""

import hashlib
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session, sessionmaker

from app.api import deps
from app.db.database import Base, build_engine, get_db
from app.main import app
from app.services.llm import LLMMessage
from app.services.vector_store import QdrantVectorStore


class FakeEmbedder:
    """Hashes words into a fixed-size vector: similar words -> similar vectors."""

    dimension = 64

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    """Returns queued responses and records every prompt it receives."""

    def __init__(self) -> None:
        self.json_responses: list[dict[str, Any] | Exception] = []
        self.text_responses: list[str] = []
        self.calls: list[list[LLMMessage]] = []

    def complete(self, messages: list[LLMMessage]) -> str:
        self.calls.append(messages)
        return self.text_responses.pop(0) if self.text_responses else "fake answer"

    def complete_json(self, messages: list[LLMMessage]) -> dict[str, Any]:
        self.calls.append(messages)
        response = self.json_responses.pop(0) if self.json_responses else {"intent": "question"}
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def vector_store(embedder: FakeEmbedder) -> QdrantVectorStore:
    return QdrantVectorStore(QdrantClient(":memory:"), "test_docs", vector_size=embedder.dimension)


@pytest.fixture
def redis_client() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def session_factory(tmp_path: Path) -> sessionmaker[Session]:
    engine = build_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@pytest.fixture
def client(
    fake_llm: FakeLLM,
    embedder: FakeEmbedder,
    vector_store: QdrantVectorStore,
    redis_client: fakeredis.FakeRedis,
    session_factory: sessionmaker[Session],
) -> Iterator[TestClient]:
    def _get_db() -> Iterator[Session]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _get_db
    app.dependency_overrides[deps.get_llm] = lambda: fake_llm
    app.dependency_overrides[deps.get_embedder] = lambda: embedder
    app.dependency_overrides[deps.get_vector_store] = lambda: vector_store
    app.dependency_overrides[deps.get_redis] = lambda: redis_client
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
