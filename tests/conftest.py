from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from finsight.config import load_settings, load_watchlist
from finsight.embeddings import HashEmbedder
from finsight.store import SqliteStore
from finsight.tools.filings import ingest_folder
from finsight.tools.prices import PriceBook


@pytest.fixture
def settings(tmp_path: Path):
    return load_settings().with_overrides(
        openrouter_api_key="", database_url="", embedder="hash", offline=True,
        sqlite_path=tmp_path / "t.db", checkpoint_path=tmp_path / "t-ckpt.db",
    )


@pytest.fixture
def store(settings):
    return SqliteStore(settings.sqlite_path)


@pytest.fixture(scope="session")
def embedder():
    return HashEmbedder()


@pytest.fixture(scope="session")
def corpus_store(tmp_path_factory, embedder):
    """The real committed corpus, indexed once per test session with the hash embedder."""
    s = SqliteStore(tmp_path_factory.mktemp("corpus") / "corpus.db")
    ingest_folder(s, embedder)
    return s


@pytest.fixture(scope="session")
def watchlist():
    return load_watchlist()


@pytest.fixture(scope="session")
def book():
    return PriceBook(live=False)


def tool_response(args: dict | str, *, cost: float = 0.0):
    """Shape of an OpenAI chat completion whose first choice is a tool call."""
    raw = args if isinstance(args, str) else json.dumps(args)
    call = SimpleNamespace(function=SimpleNamespace(arguments=raw))
    msg = SimpleNamespace(tool_calls=[call], content=None)
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, model_extra={"cost": cost})
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class FakeOpenAI:
    """Scripted stand-in for openai.OpenAI: each create() pops the next item (response or exception)."""

    def __init__(self, script: list):
        self.script = list(script)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
