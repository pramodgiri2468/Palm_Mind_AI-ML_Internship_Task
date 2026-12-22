"""OpenAI-compatible LLM client wrapper (works with Groq, OpenAI, Ollama, etc.)."""

import json
import logging
from typing import Any, Protocol

from openai import OpenAI, OpenAIError

from app.core.exceptions import LLMError

logger = logging.getLogger(__name__)

LLMMessage = dict[str, str]


class LLMClient(Protocol):
    def complete(self, messages: list[LLMMessage]) -> str:
        ...

    def complete_json(self, messages: list[LLMMessage]) -> dict[str, Any]:
        ...


class OpenAICompatibleLLM:
    def __init__(self, api_key: str, model: str, base_url: str | None = None, temperature: float = 0.2) -> None:
        self._client = OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        self._model = model
        self._temperature = temperature

    def _create(self, messages: list[LLMMessage], json_mode: bool) -> str:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(**kwargs)
        except OpenAIError as exc:
            logger.exception("LLM request failed")
            raise LLMError(f"The language model request failed: {exc}") from exc
        return (response.choices[0].message.content or "").strip()

    def complete(self, messages: list[LLMMessage]) -> str:
        return self._create(messages, json_mode=False)

    def complete_json(self, messages: list[LLMMessage]) -> dict[str, Any]:
        content = self._create(messages, json_mode=True)
        return parse_json_object(content)


def parse_json_object(content: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM reply, stripping markdown fences if present."""
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise LLMError("The language model did not return valid JSON.")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError("The language model did not return valid JSON.") from exc
    if not isinstance(data, dict):
        raise LLMError("The language model did not return a JSON object.")
    return data
