from types import SimpleNamespace
from typing import Any

import pytest

from app.core.exceptions import LLMError
from app.services.llm import OpenAICompatibleLLM, parse_json_object


def test_parse_plain_json() -> None:
    assert parse_json_object('{"intent": "booking"}') == {"intent": "booking"}


def test_parse_fenced_json_with_extra_text() -> None:
    assert parse_json_object('```json\n{"intent": "question"}\n```') == {"intent": "question"}
    assert parse_json_object('Sure! {"a": 1} hope that helps') == {"a": 1}


@pytest.mark.parametrize("bad", ["no json here", "[1, 2]", "{broken"])
def test_parse_invalid_json_raises(bad: str) -> None:
    with pytest.raises(LLMError):
        parse_json_object(bad)


def test_openai_wrapper_sends_json_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        message = SimpleNamespace(content='{"intent": "question"}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    llm = OpenAICompatibleLLM(api_key="test", model="test-model")
    monkeypatch.setattr(llm._client.chat.completions, "create", fake_create)

    assert llm.complete_json([{"role": "user", "content": "hi"}]) == {"intent": "question"}
    assert captured["model"] == "test-model"
    assert captured["response_format"] == {"type": "json_object"}
