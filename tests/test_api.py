import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def client(monkeypatch):
    """The real API and router, with fake search and model."""
    monkeypatch.setattr(api, "is_small_talk", lambda text: text == "hi")
    monkeypatch.setattr(api, "ask_llm", lambda prompt: "fake answer")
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
