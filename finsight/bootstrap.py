"""First-run setup so a fresh deployment (or a laptop clone) works with zero manual steps."""

from __future__ import annotations

from .embeddings import Embedder
from .store import Store
from .tools.filings import ingest_folder


def ensure_corpus(store: Store, embedder: Embedder) -> int:
    """Index the committed filings if the database has none. Returns the number of chunks indexed now."""
    if store.count_chunks() > 0:
        return 0
    return sum(ingest_folder(store, embedder).values())
