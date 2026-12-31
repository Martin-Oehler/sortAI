import pytest


@pytest.fixture(autouse=True)
def owner_shell(monkeypatch):
    """Tests act as the owner of the documents, also when Claude runs them."""
    monkeypatch.delenv("CLAUDECODE", raising=False)
