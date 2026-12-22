"""Redis-backed conversation history and in-progress booking state."""

import json
from typing import Any

from redis import Redis

from app.schemas.chat import ChatMessage


class RedisChatMemory:
    def __init__(self, client: Redis, max_messages: int, ttl_seconds: int) -> None:
        self._redis = client
        self._max_messages = max_messages
        self._ttl = ttl_seconds

    @staticmethod
    def _messages_key(session_id: str) -> str:
        return f"chat:{session_id}:messages"

    @staticmethod
    def _booking_key(session_id: str) -> str:
        return f"chat:{session_id}:booking"

    def get_history(self, session_id: str) -> list[ChatMessage]:
        raw_messages: list[Any] = self._redis.lrange(self._messages_key(session_id), 0, -1)  # type: ignore[assignment]
        return [ChatMessage.model_validate_json(raw) for raw in raw_messages]

    def add_message(self, session_id: str, message: ChatMessage) -> None:
        key = self._messages_key(session_id)
        pipe = self._redis.pipeline()
        pipe.rpush(key, message.model_dump_json())
        pipe.ltrim(key, -self._max_messages, -1)
        pipe.expire(key, self._ttl)
        pipe.execute()

    def get_booking_draft(self, session_id: str) -> dict[str, str]:
        raw: Any = self._redis.get(self._booking_key(session_id))
        if not raw:
            return {}
        data = json.loads(raw)
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}

    def save_booking_draft(self, session_id: str, draft: dict[str, str]) -> None:
        self._redis.set(self._booking_key(session_id), json.dumps(draft), ex=self._ttl)

    def clear_booking_draft(self, session_id: str) -> None:
        self._redis.delete(self._booking_key(session_id))

    def clear_session(self, session_id: str) -> None:
        self._redis.delete(self._messages_key(session_id), self._booking_key(session_id))
