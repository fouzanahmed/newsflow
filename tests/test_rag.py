import json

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


# --- Isolated tests against a small custom corpus (independent of sample_news.json) ---

CUSTOM_DOCS = [
    {
        "id": "c1",
        "title": "Gardening tips for spring",
        "text": "Plant tomatoes and basil once the frost has passed.",
    },
    {
        "id": "c2",
        "title": "Quantum computing milestone",
        "text": "Researchers report a quantum processor with improved qubit coherence.",
    },
    {
        "id": "c3",
        "title": "Chip industry roundup",
        "text": "Semiconductor makers mention quantum research alongside new GPUs and memory.",
    },
    {
        "id": "c4",
        "title": "Quantum qubit error correction",
        "text": "Quantum error correction keeps qubit states stable in quantum hardware.",
    },
]


@pytest.fixture
def custom_retriever(tmp_path):
    data_file = tmp_path / "custom_news.json"
    data_file.write_text(json.dumps(CUSTOM_DOCS), encoding="utf-8")
    return NewsRetriever(data_path=data_file)


def test_custom_corpus_is_loaded_instead_of_sample(custom_retriever):
    assert custom_retriever.documents == CUSTOM_DOCS


def test_custom_corpus_results_sorted_by_descending_score(custom_retriever):
    results = custom_retriever.retrieve("quantum qubit", k=len(CUSTOM_DOCS))
    # Three docs mention quantum/qubit; the gardening doc must be filtered out.
    assert {r["id"] for r in results} == {"c2", "c3", "c4"}
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    # The doc that repeats both query terms ranks first; the passing mention ranks last.
    assert results[0]["id"] == "c4"
    assert results[-1]["id"] == "c3"


def test_custom_corpus_scores_are_floats_in_unit_interval(custom_retriever):
    results = custom_retriever.retrieve("quantum qubit", k=len(CUSTOM_DOCS))
    assert results
    for r in results:
        assert type(r["score"]) is float
        assert 0.0 < r["score"] <= 1.0


def test_custom_corpus_results_keep_original_fields(custom_retriever):
    results = custom_retriever.retrieve("quantum qubit", k=len(CUSTOM_DOCS))
    originals = {d["id"]: d for d in CUSTOM_DOCS}
    assert results
    for r in results:
        assert set(r) == {"id", "title", "text", "score"}
        original = originals[r["id"]]
        assert r["title"] == original["title"]
        assert r["text"] == original["text"]
    # retrieve() must not mutate the stored documents by adding a score.
    assert all("score" not in d for d in custom_retriever.documents)
