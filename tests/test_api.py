import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def client(monkeypatch):
    """The real API and router, with fake search and model."""
    monkeypatch.setattr(api, "is_small_talk", lambda text: text == "hi")
    monkeypatch.setattr(api, "ask_llm", lambda prompt: "fake answer")
    api._recent.clear()
    return TestClient(api.app)


def fake_search(monkeypatch, score):
    df = pd.DataFrame([{"title": "CSS Selectors", "number": "17", "start": 0.0, "end": 9.0,
                        "text": "selectors", "rerank_score": score}])
    monkeypatch.setattr(api, "retrieve", lambda question, top_k: df)


def test_course_question_returns_answer_and_source(client, monkeypatch):
    fake_search(monkeypatch, 5.0)
    body = client.post("/ask", json={"question": "What is a selector?"}).json()
    assert body["route"] == "answer"
    assert 'Watch: video 17, "CSS Selectors", at 0:00.' in body["answer"]
    assert len(body["sources"]) == 1


def test_out_of_course_question_is_refused(client, monkeypatch):
    fake_search(monkeypatch, -11.0)
    body = client.post("/ask", json={"question": "Who won the match?"}).json()
    assert body["route"] == "refuse"
    assert body["sources"] == []


def test_greeting_skips_search(client):
    body = client.post("/ask", json={"question": "hi"}).json()
    assert body["route"] == "small_talk"


def test_search_failure_returns_503(client, monkeypatch):
    def broken(question, top_k):
        raise RuntimeError("down")

    monkeypatch.setattr(api, "retrieve", broken)
    assert client.post("/ask", json={"question": "What is a selector?"}).status_code == 503


def test_too_many_questions_get_429(client, monkeypatch):
    fake_search(monkeypatch, 5.0)
    monkeypatch.setattr(api, "RATE_LIMIT", 2)
    codes = [client.post("/ask", json={"question": "What is a selector?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_blank_question_is_rejected(client):
    assert client.post("/ask", json={"question": "     "}).status_code == 422


def test_every_response_has_a_request_id(client):
    assert client.get("/health").headers["X-Request-ID"]


class FakeTags:
    def __init__(self, names):
        self.names = names

    def raise_for_status(self):
        pass

    def json(self):
        return {"models": [{"name": n} for n in self.names]}


def test_ready_when_models_are_pulled(client, monkeypatch):
    monkeypatch.setattr(api.os.path, "exists", lambda path: True)
    monkeypatch.setattr(api.requests, "get",
                        lambda *a, **k: FakeTags(["llama3.2:latest", "bge-m3:latest"]))
    assert client.get("/ready").status_code == 200


def test_not_ready_when_a_model_is_missing(client, monkeypatch):
    monkeypatch.setattr(api.os.path, "exists", lambda path: True)
    monkeypatch.setattr(api.requests, "get", lambda *a, **k: FakeTags(["llama3.2:latest"]))
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["detail"] == ["model not pulled: bge-m3"]


def test_not_ready_when_ollama_is_down(client, monkeypatch):
    def down(*args, **kwargs):
        raise api.requests.ConnectionError()

    monkeypatch.setattr(api.requests, "get", down)
    assert client.get("/ready").status_code == 503
