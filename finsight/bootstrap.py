"""First-run setup so a fresh deployment (or a laptop clone) works with zero manual steps."""

from __future__ import annotations

import json
from pathlib import Path

from .config import REPLAY_DIR
from .embeddings import Embedder
from .store import Store
from .tools.filings import ingest_folder


def ensure_corpus(store: Store, embedder: Embedder) -> int:
    """Index the committed filings if the database has none. Returns the number of chunks indexed now."""
    if store.count_chunks() > 0:
        return 0
    return sum(ingest_folder(store, embedder).values())


def ensure_replays(store: Store, path: Path = REPLAY_DIR / "runs.jsonl") -> int:
    """Load saved historical runs so visitors can browse briefs without a key or live data."""
    if not path.exists() or store.list_runs(status="replay", limit=1):
        return 0
    n = 0
    for line in path.read_text().splitlines():
        if line.strip():
            run = json.loads(line)
            if store.get_run(run["run_id"]) is None:
                store.upsert_run({**run, "status": "replay"})
                n += 1
    return n
