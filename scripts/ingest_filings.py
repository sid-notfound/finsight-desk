"""Chunk, embed (locally) and index the filings in data/filings/ into the configured database.

Run this from your laptop against Neon (DATABASE_URL set) so the app's disk never holds data.

    python scripts/ingest_filings.py                 # ingest everything in the manifest
    python scripts/ingest_filings.py --reset         # drop indexed chunks first
    python scripts/ingest_filings.py --search INFY.NS "FY24 revenue growth guidance" --as-of 2023-04-17
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsight.config import get_settings  # noqa: E402
from finsight.embeddings import get_embedder  # noqa: E402
from finsight.store import open_store  # noqa: E402
from finsight.tools.filings import ingest_folder, search  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete documents, chunks and the embedder marker first")
    ap.add_argument("--search", nargs=2, metavar=("TICKER", "QUERY"))
    ap.add_argument("--as-of", default=None)
    args = ap.parse_args()

    settings = get_settings()
    store = open_store(settings)
    embedder = get_embedder(settings.embedder)
    print(f"store={store.dialect} embedder={embedder.name}")

    if args.search:
        ticker, query = args.search
        as_of = date.fromisoformat(args.as_of) if args.as_of else None
        for ev in search(store, embedder, ticker, query, as_of, k=4):
            print(f"\n[{ev.score:.3f}] {ev.source_id}  ({ev.title})\n  {ev.text[:300]}")
        return

    if args.reset:
        store._execute("DELETE FROM chunks")
        store._execute("DELETE FROM documents")
        store._execute("DELETE FROM meta WHERE key = 'embedder'")
    t0 = time.time()
    counts = ingest_folder(store, embedder)
    for doc_id, n in counts.items():
        print(f"  {doc_id:32s} {n:4d} chunks")
    print(f"indexed {sum(counts.values())} chunks from {len(counts)} documents in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
