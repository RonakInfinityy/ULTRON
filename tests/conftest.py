import pytest


@pytest.fixture(autouse=True)
def _keyword_search_only_by_default(monkeypatch):
    """Tests never download the embedding model; semantic tests pass a fake embedder."""
    monkeypatch.setenv("ULTRON_SEMANTIC", "off")
