import pytest

from rag.retriever import NewsRetriever


def test_retrieve_returns_relevant_doc_for_matching_query():
    retriever = NewsRetriever()
    results = retriever.retrieve("Model Context Protocol MCP tools", k=1)
    assert len(results) == 1
    assert "MCP" in results[0]["title"] or "Model Context Protocol" in results[0]["title"]


def test_retrieve_respects_k():
    retriever = NewsRetriever()
    results = retriever.retrieve("agent", k=2)
    assert len(results) <= 2


def test_retrieve_returns_empty_for_unrelated_query():
    retriever = NewsRetriever()
    results = retriever.retrieve("zzz_no_such_topic_qqq", k=3)
    assert results == []


@pytest.mark.parametrize("bad_k", [0, -1])
def test_retrieve_rejects_k_below_one(bad_k):
    retriever = NewsRetriever()
    with pytest.raises(ValueError, match="k must be at least 1"):
        retriever.retrieve("agent", k=bad_k)


@pytest.mark.parametrize("bad_min_score", [-0.1, float("nan")])
def test_retrieve_rejects_invalid_min_score(bad_min_score):
    retriever = NewsRetriever()
    with pytest.raises(ValueError, match="min_score"):
        retriever.retrieve("agent", min_score=bad_min_score)


def test_retrieve_default_min_score_keeps_existing_behaviour():
    retriever = NewsRetriever()
    query = "autonomous coding agents"
    assert retriever.retrieve(query, k=5) == retriever.retrieve(
        query, k=5, min_score=0.0
    )


def test_retrieve_min_score_drops_weaker_matches():
    # Thresholds come from the retriever's own scores rather than hard-coded
    # numbers, so this test keeps working if the sample corpus changes.
    retriever = NewsRetriever()
    query = "autonomous coding agents"
    baseline = retriever.retrieve(query, k=5)
    assert len(baseline) >= 2
    scores = [r["score"] for r in baseline]
    assert scores[0] > scores[-1], "need distinct scores to test a threshold"

    threshold = scores[0]  # keep only results tied with the top hit
    filtered = retriever.retrieve(query, k=5, min_score=threshold)
    assert filtered == [r for r in baseline if r["score"] >= threshold]
    assert 1 <= len(filtered) < len(baseline)


def test_retrieve_min_score_above_every_score_returns_empty():
    retriever = NewsRetriever()
    query = "Model Context Protocol MCP tools"
    top = retriever.retrieve(query, k=1)
    assert top != []
    assert retriever.retrieve(query, k=1, min_score=top[0]["score"] + 1e-6) == []
