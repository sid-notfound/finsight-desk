"""Scan the watchlist for material events and investigate the new ones.

Scheduled by .github/workflows/detect.yml after the NSE close. Locally:

    python scripts/detect_events.py --start 2024-04-22 --end 2024-04-26        # historical window, snapshot prices
    python scripts/detect_events.py --live                                     # last 5 days, fresh yfinance data
    python scripts/detect_events.py --live --no-run                            # store events only
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsight.bootstrap import ensure_corpus  # noqa: E402
from finsight.checkpoint import open_checkpointer  # noqa: E402
from finsight.config import get_settings  # noqa: E402
from finsight.deps import build_deps  # noqa: E402
from finsight.detector import detect  # noqa: E402
from finsight.graph import build_graph  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat)
    ap.add_argument("--end", type=date.fromisoformat)
    ap.add_argument("--live", action="store_true", help="refresh prices from yfinance")
    ap.add_argument("--no-run", action="store_true", help="store events without investigating them")
    ap.add_argument("--max-runs", type=int, default=8, help="investigations per invocation (6 model calls each)")
    ap.add_argument("--require-db", action="store_true", help="fail unless DATABASE_URL points at Postgres")
    args = ap.parse_args()

    settings = get_settings()
    if args.require_db and not settings.use_postgres:
        print("DATABASE_URL is not set: results would be lost with this runner. Add it as a repository secret.")
        return 1
    end = args.end or date.today()
    start = args.start or end - timedelta(days=5)
    deps = build_deps(settings, live_prices=args.live)
    ensure_corpus(deps.store, deps.embedder)
    graph = None if args.no_run else build_graph(deps, open_checkpointer(settings))
    print(f"scan {start}..{end} store={deps.store.dialect} model={deps.llm.name} live_prices={args.live}")

    res = detect(deps, start, end, investigate=not args.no_run, max_runs=args.max_runs, graph=graph)
    print(f"found {len(res.found)} events, {len(res.new)} new")
    for e in res.found:
        print(f"  {'NEW ' if e in res.new else '    '}{e.event_id:40s} {e.note}")
    for r in res.runs:
        print(f"  investigated {r['event_id']} -> {r['run_id']} ({r['status']})")
    if res.skipped:
        print(f"  {len(res.skipped)} event(s) left for the next run (budget of {args.max_runs} runs reached)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
