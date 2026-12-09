import pytest


@pytest.fixture(autouse=True)
def _no_anthropic_api_key(monkeypatch):
    """Keep every test on the deterministic fallback path.

    A developer with a real ANTHROPIC_API_KEY exported would otherwise send
    the bulletin tests down the live LangChain/Claude path.
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
