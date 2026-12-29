import pytest
from fastapi.testclient import TestClient

from agent.app import TOPIC_MAX_LENGTH, app
from agent.bulletin_agent import (
    _fallback_bulletin,
    generate_bulletin,
    generate_bulletin_live,
)
from rag.retriever import NewsRetriever

client = TestClient(app)


def test_generate_bulletin_fallback_path_no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = generate_bulletin("LangGraph durable agent state")
    assert result["source"] == "fallback_retrieval"
    assert result["topic"] == "LangGraph durable agent state"
    assert len(result["items"]) > 0


def test_fallback_bulletin_response_shape():
    result = _fallback_bulletin("MCP adoption")
    assert set(result) == {"topic", "source", "headline", "items"}
    assert result["headline"] == "AI & Agentic AI Developer Bulletin: MCP adoption"


@pytest.mark.parametrize(
    ("env_value", "expected_model"),
    [
        pytest.param(None, "claude-sonnet-5", id="unset-uses-default"),
        pytest.param("", "claude-sonnet-5", id="empty-uses-default"),
        pytest.param("my-custom-model", "my-custom-model", id="env-override"),
    ],
)
def test_live_agent_model_from_env(monkeypatch, env_value, expected_model):
    class StopAfterConstruction(Exception):
        pass

    captured = {}

    def fake_chat_anthropic(**kwargs):
        captured.update(kwargs)
        # Stop here: the rest of the live path would need a real model.
        raise StopAfterConstruction

    monkeypatch.setattr("langchain_anthropic.ChatAnthropic", fake_chat_anthropic)
    if env_value is None:
        monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_MODEL", env_value)

    with pytest.raises(StopAfterConstruction):
        generate_bulletin_live("MCP adoption")
    assert captured["model"] == expected_model


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}


def test_articles_endpoint_lists_corpus_ids_and_titles():
    resp = client.get("/articles")
    assert resp.status_code == 200
    articles = resp.json()["articles"]
    expected = [
        {"id": doc["id"], "title": doc["title"]} for doc in NewsRetriever().documents
    ]
    assert articles == expected
    assert len(articles) > 0
    # Only id and title are exposed, not the full article text.
    assert all(set(a) == {"id", "title"} for a in articles)


def test_article_endpoint_returns_known_article():
    resp = client.get("/articles/n1")
    assert resp.status_code == 200
    expected = next(doc for doc in NewsRetriever().documents if doc["id"] == "n1")
    assert resp.json() == {
        "id": "n1",
        "title": expected["title"],
        "text": expected["text"],
    }


def test_article_endpoint_unknown_id_returns_404():
    resp = client.get("/articles/does-not-exist")
    assert resp.status_code == 404
    assert resp.json() == {"detail": "Article 'does-not-exist' not found"}


def test_bulletin_endpoint_fallback_path(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    resp = client.post("/bulletin", json={"topic": "MCP adoption"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "fallback_retrieval"
    assert "items" in body


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"topic": ""}, id="empty-string"),
        pytest.param({"topic": "   \t\n "}, id="whitespace-only"),
        pytest.param({}, id="missing-field"),
        pytest.param({"topic": "x" * (TOPIC_MAX_LENGTH + 1)}, id="too-long"),
    ],
)
def test_bulletin_rejects_invalid_topic(payload):
    resp = client.post("/bulletin", json=payload)
    assert resp.status_code == 422
    errors = resp.json()["detail"]
    assert any(err["loc"][-1] == "topic" for err in errors)


def test_bulletin_accepts_topic_at_max_length(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    resp = client.post("/bulletin", json={"topic": "x" * TOPIC_MAX_LENGTH})
    assert resp.status_code == 200


def test_bulletin_strips_padded_topic(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    resp = client.post("/bulletin", json={"topic": "  MCP  "})
    assert resp.status_code == 200
    assert resp.json()["topic"] == "MCP"
