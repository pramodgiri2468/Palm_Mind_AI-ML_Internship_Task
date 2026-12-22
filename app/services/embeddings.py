"""Local text embeddings via FastEmbed."""

import logging
from typing import Protocol

from fastembed import TextEmbedding

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    @property
    def dimension(self) -> int:
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str) -> None:
        logger.info("Loading embedding model '%s'...", model_name)
        self._model = TextEmbedding(model_name=model_name)
        self._dimension = len(next(iter(self._model.embed(["dimension probe"]))))
        logger.info("Embedding model ready (dim=%d)", self._dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()
