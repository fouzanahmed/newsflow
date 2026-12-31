"""Exercises the real LangChain wrapper; needs no LLM or API key.

langchain is imported unconditionally (no importorskip) on purpose: it is in
requirements.txt, and generate_bulletin() silently falls back if the wrapper
breaks, so an incompatible langchain must fail here.
"""
import pytest

from agent.tools import get_langchain_tool, search_recent_news


@pytest.fixture
def tool():
    return get_langchain_tool()


def test_tool_name_matches_system_prompt(tool):
    # generate_bulletin_live's system prompt refers to the tool by this name.
    assert tool.name == "search_recent_news"


def test_tool_has_description(tool):
    assert tool.description.strip()


def test_tool_invoke_matches_direct_call(tool):
    expected = search_recent_news("LangGraph")
    # Guard against comparing two "no results" messages.
    assert expected.startswith("- ")
    assert tool.invoke("LangGraph") == expected
