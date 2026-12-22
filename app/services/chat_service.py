"""Custom conversational RAG pipeline with intent routing and interview booking."""

import json
import logging
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError, field_validator

from app.core.exceptions import LLMError
from app.db.models import Booking
from app.schemas.chat import BookingRead, ChatMessage, ChatResponse, Intent, SourceChunk
from app.services.booking_service import BOOKING_FIELDS, FIELD_LABELS, BookingService
from app.services.chat_memory import RedisChatMemory
from app.services.embeddings import Embedder
from app.services.llm import LLMClient, LLMMessage
from app.services.prompts import ANALYZE_PROMPT, NO_CONTEXT, RAG_SYSTEM_PROMPT
from app.services.vector_store import QdrantVectorStore, RetrievedChunk

logger = logging.getLogger(__name__)

_ANALYZER_HISTORY_MESSAGES = 6


class QueryAnalysis(BaseModel):
    intent: Intent = Intent.QUESTION
    cancel_booking: bool = False
    standalone_question: str = ""
    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None

    @field_validator("intent", mode="before")
    @classmethod
    def _normalize_intent(cls, value: Any) -> Any:
        return Intent.BOOKING if str(value).strip().lower() == "booking" else Intent.QUESTION

    @field_validator("standalone_question", mode="before")
    @classmethod
    def _none_to_empty(cls, value: Any) -> Any:
        return value or ""

    @field_validator("name", "email", "date", "time", mode="before")
    @classmethod
    def _clean_optional(cls, value: Any) -> Any:
        if value is None:
            return None
        text = str(value).strip()
        return text if text and text.lower() not in {"null", "none", "n/a"} else None

    def extracted_fields(self) -> dict[str, str]:
        values = {"name": self.name, "email": self.email, "date": self.date, "time": self.time}
        return {key: value for key, value in values.items() if value}


class ChatService:
    def __init__(
        self,
        llm: LLMClient,
        embedder: Embedder,
        vector_store: QdrantVectorStore,
        memory: RedisChatMemory,
        booking_service: BookingService,
        top_k: int,
    ) -> None:
        self._llm = llm
        self._embedder = embedder
        self._vector_store = vector_store
        self._memory = memory
        self._bookings = booking_service
        self._top_k = top_k

    def chat(self, session_id: str, message: str) -> ChatResponse:
        history = self._memory.get_history(session_id)
        draft = self._memory.get_booking_draft(session_id)

        analysis = self._analyze(message, history, draft)
        logger.info("session=%s intent=%s", session_id, analysis.intent.value)

        if analysis.intent is Intent.BOOKING:
            answer, booking = self._handle_booking(session_id, draft, analysis)
            response = ChatResponse(
                session_id=session_id,
                intent=Intent.BOOKING,
                answer=answer,
                booking=BookingRead.model_validate(booking) if booking else None,
            )
        else:
            answer, chunks = self._answer_question(message, analysis.standalone_question, history)
            if draft:
                missing = self._bookings.validate_draft(draft).missing
                if missing:
                    answer += f"\n\n(By the way, to finish your interview booking I still need {_join(missing)}.)"
            response = ChatResponse(
                session_id=session_id,
                intent=Intent.QUESTION,
                answer=answer,
                sources=[_to_source(chunk) for chunk in chunks],
            )

        self._memory.add_message(session_id, ChatMessage(role="user", content=message))
        self._memory.add_message(session_id, ChatMessage(role="assistant", content=response.answer))
        return response

    def _analyze(self, message: str, history: list[ChatMessage], draft: dict[str, str]) -> QueryAnalysis:
        today = date.today()
        recent = history[-_ANALYZER_HISTORY_MESSAGES:]
        prompt = ANALYZE_PROMPT.format(
            today=today.isoformat(),
            weekday=today.strftime("%A"),
            draft=json.dumps(draft) if draft else "none",
            history="\n".join(f"{m.role}: {m.content}" for m in recent) or "(no previous messages)",
            message=message,
        )
        try:
            raw = self._llm.complete_json([{"role": "user", "content": prompt}])
            return QueryAnalysis.model_validate(raw)
        except (LLMError, ValidationError) as exc:
            logger.warning("Query analysis failed, falling back to plain question: %s", exc)
            return QueryAnalysis(intent=Intent.QUESTION, standalone_question=message)

    def _answer_question(
        self, message: str, standalone_question: str, history: list[ChatMessage]
    ) -> tuple[str, list[RetrievedChunk]]:
        search_query = standalone_question.strip() or message
        query_vector = self._embedder.embed_query(search_query)
        chunks = self._vector_store.search(query_vector, top_k=self._top_k)

        context = "\n\n".join(
            f"[{i}] (file: {chunk.filename}, chunk {chunk.chunk_index})\n{chunk.text}"
            for i, chunk in enumerate(chunks, start=1)
        )
        messages: list[LLMMessage] = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT.format(context=context or NO_CONTEXT)}
        ]
        messages.extend({"role": m.role, "content": m.content} for m in history)
        messages.append({"role": "user", "content": message})

        return self._llm.complete(messages), chunks

    def _handle_booking(
        self, session_id: str, draft: dict[str, str], analysis: QueryAnalysis
    ) -> tuple[str, Booking | None]:
        if analysis.cancel_booking:
            self._memory.clear_booking_draft(session_id)
            return "No problem - I've cancelled that booking request. Let me know if you need anything else!", None

        merged = {**draft, **analysis.extracted_fields()}
        validation = self._bookings.validate_draft(merged)

        if validation.is_complete:
            booking = self._bookings.create_booking(session_id, validation.valid)
            self._memory.clear_booking_draft(session_id)
            answer = (
                f"You're all set, {booking.name}! Your interview is booked for "
                f"{booking.interview_date:%A, %B %d, %Y} at {booking.interview_time:%H:%M}. "
                f"A confirmation will go to {booking.email}. (Booking ID: {booking.id})"
            )
            return answer, booking

        self._memory.save_booking_draft(session_id, validation.valid)
        parts: list[str] = []
        if not draft and not validation.valid and not validation.errors:
            parts.append("I'd be happy to book an interview for you!")
        elif validation.valid:
            parts.append("Thanks, got it.")
        parts.extend(validation.errors)
        if validation.missing:
            parts.append(f"Could you please share {_join(validation.missing)}?")
        return " ".join(parts), None


def _join(field_names: list[str]) -> str:
    labels = [FIELD_LABELS[name] for name in BOOKING_FIELDS if name in field_names]
    if len(labels) <= 1:
        return "".join(labels)
    return ", ".join(labels[:-1]) + " and " + labels[-1]


def _to_source(chunk: RetrievedChunk) -> SourceChunk:
    return SourceChunk(
        document_id=chunk.document_id,
        filename=chunk.filename,
        chunk_index=chunk.chunk_index,
        score=round(chunk.score, 4),
        text=chunk.text,
    )
