"""Conversational RAG and interview booking endpoints."""

import uuid

from fastapi import APIRouter, status

from app.api.deps import BookingServiceDep, ChatMemoryDep, ChatServiceDep
from app.schemas.chat import BookingRead, ChatHistoryResponse, ChatRequest, ChatResponse

router = APIRouter(tags=["Conversational RAG"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    session_id = request.session_id or uuid.uuid4().hex
    return service.chat(session_id=session_id, message=request.message.strip())


@router.get("/chat/{session_id}/history", response_model=ChatHistoryResponse)
def get_history(session_id: str, memory: ChatMemoryDep) -> ChatHistoryResponse:
    return ChatHistoryResponse(session_id=session_id, messages=memory.get_history(session_id))


@router.delete("/chat/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def clear_history(session_id: str, memory: ChatMemoryDep) -> None:
    memory.clear_session(session_id)


@router.get("/bookings", response_model=list[BookingRead])
def list_bookings(service: BookingServiceDep) -> list[BookingRead]:
    return [BookingRead.model_validate(b) for b in service.list_bookings()]
