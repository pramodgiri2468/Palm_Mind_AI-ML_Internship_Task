"""Text chunking strategies (fixed-size window and sentence-based)."""

import re
from abc import ABC, abstractmethod

from app.core.exceptions import InvalidChunkingConfigError
from app.schemas.document import ChunkingStrategy

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


class BaseChunker(ABC):
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        if chunk_size <= 0:
            raise InvalidChunkingConfigError("chunk_size must be greater than 0.")
        if chunk_overlap < 0:
            raise InvalidChunkingConfigError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise InvalidChunkingConfigError("chunk_overlap must be smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, text: str) -> list[str]:
        ...


class FixedSizeChunker(BaseChunker):
    """Splits text into character windows with overlap, breaking on spaces when possible."""

    def chunk(self, text: str) -> list[str]:
        text = normalize_whitespace(text)
        chunks: list[str] = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            if end < len(text):
                last_space = text.rfind(" ", start + self.chunk_size // 2, end)
                if last_space != -1:
                    end = last_space

            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= len(text):
                break
            start = max(end - self.chunk_overlap, start + 1)

        return chunks


class SentenceChunker(BaseChunker):
    """Packs whole sentences up to chunk_size, repeating trailing sentences for overlap."""

    def _split_sentences(self, text: str) -> list[str]:
        sentences: list[str] = []
        for sentence in _SENTENCE_BOUNDARY.split(normalize_whitespace(text)):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) > self.chunk_size:
                # Fall back to fixed splitting if a single sentence/table exceeds chunk_size.
                fallback = FixedSizeChunker(self.chunk_size, self.chunk_overlap)
                sentences.extend(fallback.chunk(sentence))
            else:
                sentences.append(sentence)
        return sentences

    def _overlap_tail(self, sentences: list[str]) -> list[str]:
        tail: list[str] = []
        length = 0
        for sentence in reversed(sentences):
            if length + len(sentence) + 1 > self.chunk_overlap:
                break
            tail.insert(0, sentence)
            length += len(sentence) + 1
        return tail

    def chunk(self, text: str) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_length = 0

        for sentence in self._split_sentences(text):
            extra = len(sentence) + (1 if current else 0)
            if current and current_length + extra > self.chunk_size:
                chunks.append(" ".join(current))
                current = self._overlap_tail(current)
                current_length = len(" ".join(current))
                if current and current_length + len(sentence) + 1 > self.chunk_size:
                    current, current_length = [], 0
                extra = len(sentence) + (1 if current else 0)
            current.append(sentence)
            current_length += extra

        if current:
            chunks.append(" ".join(current))
        return chunks


def get_chunker(strategy: ChunkingStrategy, chunk_size: int, chunk_overlap: int) -> BaseChunker:
    chunkers: dict[ChunkingStrategy, type[BaseChunker]] = {
        ChunkingStrategy.FIXED: FixedSizeChunker,
        ChunkingStrategy.SENTENCE: SentenceChunker,
    }
    return chunkers[strategy](chunk_size=chunk_size, chunk_overlap=chunk_overlap)
