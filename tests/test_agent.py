import pytest
from fastapi.testclient import TestClient

from agent.app import TOPIC_MAX_LENGTH, app
from agent.bulletin_agent import _fallback_bulletin, generate_bulletin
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
