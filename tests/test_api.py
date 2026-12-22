from datetime import date, timedelta

from fastapi.testclient import TestClient

from tests.conftest import FakeLLM

API = "/api/v1"

HANDBOOK = (
    "Acme Corp Employee Handbook. Employees get 25 days of paid vacation per year. "
    "The office opens at 9 AM and closes at 6 PM. "
    "Remote work is allowed two days per week with manager approval. "
    "The company was founded in 2010 by Jane Smith in Kathmandu."
)


def upload(client: TestClient, text: str = HANDBOOK, strategy: str = "sentence", name: str = "handbook.txt"):
    return client.post(
        f"{API}/documents/upload",
        files={"file": (name, text.encode(), "text/plain")},
        data={"chunking_strategy": strategy, "chunk_size": "120", "chunk_overlap": "20"},
    )


# Ingestion endpoints
def test_upload_with_both_strategies(client: TestClient) -> None:
    for strategy in ("fixed", "sentence"):
        response = upload(client, strategy=strategy)
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["chunking_strategy"] == strategy
        assert body["num_chunks"] > 1
        assert body["content_type"] == "text/plain"


def test_list_get_delete_document(client: TestClient) -> None:
    doc_id = upload(client).json()["id"]
    assert [d["id"] for d in client.get(f"{API}/documents").json()] == [doc_id]
    assert client.get(f"{API}/documents/{doc_id}").json()["filename"] == "handbook.txt"
    assert client.delete(f"{API}/documents/{doc_id}").status_code == 204
    assert client.get(f"{API}/documents/{doc_id}").status_code == 404


def test_upload_rejects_bad_files(client: TestClient) -> None:
    assert upload(client, name="photo.png").status_code == 415
    assert upload(client, text="   ").status_code == 422
    assert upload(client, strategy="magic").status_code == 422


def test_upload_rejects_overlap_bigger_than_size(client: TestClient) -> None:
    response = client.post(
        f"{API}/documents/upload",
        files={"file": ("a.txt", HANDBOOK.encode(), "text/plain")},
        data={"chunk_size": "50", "chunk_overlap": "60"},
    )
    assert response.status_code == 422


# RAG chat endpoints
def test_question_uses_retrieved_chunks(client: TestClient, fake_llm: FakeLLM) -> None:
    upload(client)
    fake_llm.json_responses = [{"intent": "question", "standalone_question": "How many vacation days?"}]
    fake_llm.text_responses = ["Employees get 25 days of paid vacation."]

    response = client.post(f"{API}/chat", json={"message": "How many vacation days do I get?"})
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "question"
    assert body["answer"] == "Employees get 25 days of paid vacation."
    assert body["session_id"]
    assert any("vacation" in s["text"] for s in body["sources"])

    # The retrieved context was passed to the LLM in the system prompt.
    system_prompt = fake_llm.calls[-1][0]["content"]
    assert "25 days of paid vacation" in system_prompt


def test_multi_turn_history_is_kept_in_redis(client: TestClient, fake_llm: FakeLLM) -> None:
    upload(client)
    fake_llm.json_responses = [
        {"intent": "question", "standalone_question": "Who founded Acme Corp?"},
        {"intent": "question", "standalone_question": "When was Acme Corp founded by Jane Smith?"},
    ]
    fake_llm.text_responses = ["Jane Smith founded it.", "In 2010."]

    first = client.post(f"{API}/chat", json={"message": "Who founded Acme?"}).json()
    session_id = first["session_id"]
    client.post(f"{API}/chat", json={"message": "When did she do it?", "session_id": session_id})

    # The second answer call must include the first turn as history.
    second_answer_messages = fake_llm.calls[-1]
    contents = [m["content"] for m in second_answer_messages]
    assert "Who founded Acme?" in contents and "Jane Smith founded it." in contents
    # The analyzer (query rewriting) also saw the previous turn.
    assert "Who founded Acme?" in fake_llm.calls[-2][0]["content"]

    history = client.get(f"{API}/chat/{session_id}/history").json()["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]

    assert client.delete(f"{API}/chat/{session_id}").status_code == 204
    assert client.get(f"{API}/chat/{session_id}/history").json()["messages"] == []


def test_analyzer_failure_falls_back_to_question(client: TestClient, fake_llm: FakeLLM) -> None:
    from app.core.exceptions import LLMError

    fake_llm.json_responses = [LLMError("bad json")]
    response = client.post(f"{API}/chat", json={"message": "hello?"})
    assert response.status_code == 200
    assert response.json()["intent"] == "question"


# Interview booking flow
def test_booking_is_collected_over_multiple_turns(client: TestClient, fake_llm: FakeLLM) -> None:
    future = (date.today() + timedelta(days=3)).isoformat()
    fake_llm.json_responses = [
        {"intent": "booking", "name": None, "email": None, "date": None, "time": None},
        {"intent": "booking", "name": "Asha Rai", "email": "asha@example.com"},
        {"intent": "question", "standalone_question": "What time does the office open?"},
        {"intent": "booking", "date": future, "time": "15:00"},
    ]
    fake_llm.text_responses = ["The office opens at 9 AM."]

    r1 = client.post(f"{API}/chat", json={"message": "I want to book an interview"}).json()
    session_id = r1["session_id"]
    assert r1["intent"] == "booking" and r1["booking"] is None
    assert "full name" in r1["answer"]

    r2 = client.post(f"{API}/chat", json={"message": "Asha Rai, asha@example.com", "session_id": session_id}).json()
    assert r2["booking"] is None
    assert "interview date" in r2["answer"] and "full name" not in r2["answer"]

    # A question in the middle of a booking is answered, with a reminder.
    r3 = client.post(f"{API}/chat", json={"message": "When does the office open?", "session_id": session_id}).json()
    assert r3["intent"] == "question"
    assert "still need" in r3["answer"]

    r4 = client.post(f"{API}/chat", json={"message": f"{future} at 3pm", "session_id": session_id}).json()
    assert r4["booking"] is not None
    assert r4["booking"]["email"] == "asha@example.com"
    assert r4["booking"]["interview_time"] == "15:00:00"

    bookings = client.get(f"{API}/bookings").json()
    assert len(bookings) == 1 and bookings[0]["name"] == "Asha Rai"


def test_booking_rejects_invalid_values(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.json_responses = [{"intent": "booking", "name": "Bob Lee", "email": "bob-at-mail", "date": "2000-01-01"}]
    body = client.post(f"{API}/chat", json={"message": "Book me: Bob Lee, bob-at-mail, Jan 1 2000"}).json()
    assert body["booking"] is None
    assert "valid email" in body["answer"]
    assert "in the past" in body["answer"]
    assert client.get(f"{API}/bookings").json() == []


def test_booking_can_be_cancelled(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.json_responses = [
        {"intent": "booking", "name": "Bob Lee"},
        {"intent": "booking", "cancel_booking": True},
    ]
    session_id = client.post(f"{API}/chat", json={"message": "Book an interview for Bob Lee"}).json()["session_id"]
    body = client.post(f"{API}/chat", json={"message": "Actually, cancel that", "session_id": session_id}).json()
    assert "cancelled" in body["answer"]
    assert client.get(f"{API}/bookings").json() == []
