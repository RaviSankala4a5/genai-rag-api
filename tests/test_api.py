from fastapi.testclient import TestClient

from app.main import app
from app.services import llm_service

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "GenAI RAG API is running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_chat_endpoint(monkeypatch):
    def mock_generate_answer(question: str) -> str:
        return "RAG retrieves relevant context before generating an answer."

    monkeypatch.setattr(
    "app.main.generate_answer",
    mock_generate_answer,
)

    response = client.post(
        "/api/v1/chat",
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 200
    assert response.json()["question"] == "What is RAG?"
    assert (
        response.json()["answer"]== "RAG retrieves relevant context before generating an answer."
    )


def test_chat_rejects_empty_question():
    response = client.post(
        "/api/v1/chat",
        json={"question": ""},
    )

    assert response.status_code == 422
