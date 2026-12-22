import datetime as dt
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class Intent(StrEnum):
    QUESTION = "question"
    BOOKING = "booking"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=4000, examples=["What is this document about?"])
    session_id: str | None = Field(
        default=None,
        max_length=64,
        description="Reuse the same session_id across turns to keep conversation history.",
    )


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class BookingRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    name: str
    email: EmailStr
    interview_date: dt.date
    interview_time: dt.time
    status: str
    created_at: dt.datetime


class ChatResponse(BaseModel):
    session_id: str
    intent: Intent
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)
    booking: BookingRead | None = None


class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: list[ChatMessage]
