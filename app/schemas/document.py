from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    SENTENCE = "sentence"


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str
    file_size_bytes: int
    num_characters: int
    chunking_strategy: ChunkingStrategy
    chunk_size: int
    chunk_overlap: int
    num_chunks: int
    created_at: datetime
