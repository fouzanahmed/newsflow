"""Tests for the search tool the live agent calls.

These call search_recent_news directly (not get_langchain_tool), so they
need neither langchain nor an API key.
"""
from agent.tools import search_recent_news

NO_RESULTS_MESSAGE = "No relevant articles found in the local sample corpus."


def test_search_recent_news_formats_matching_results_as_title_text_lines():
    output = search_recent_news("Model Context Protocol MCP tools")

    assert output != NO_RESULTS_MESSAGE
    entries = output.split("\n\n")
    assert 1 <= len(entries) <= 3
    for entry in entries:
        assert entry.startswith("- ")
        assert ": " in entry
    # The best match is the MCP article, rendered as "- title: text".
    assert entries[0].startswith(
        "- Model Context Protocol (MCP) adoption grows among IDE vendors: "
    )


def test_search_recent_news_returns_fallback_message_for_unrelated_query():
    assert search_recent_news("zzz_no_such_topic_qqq") == NO_RESULTS_MESSAGE
