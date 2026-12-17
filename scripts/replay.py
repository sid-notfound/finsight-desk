"""Rerun saved historical events and export them as demo replays.

    python scripts/replay.py                       # all events in data/replay/events.yaml, export runs.jsonl
    python scripts/replay.py --ticker KOTAKBANK.NS # only one company, no export
    OPENROUTER_API_KEY=... FINSIGHT_MODELS=z-ai/glm-5.3:free python scripts/replay.py   # with a pinned free model

Replays use a scratch database by default so exporting never touches real runs.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsight.bootstrap import ensure_corpus  # noqa: E402
from finsight.config import get_settings  # noqa: E402
from finsight.deps import build_deps  # noqa: E402
from finsight.graph import build_graph  # noqa: E402
from finsight.replay import REPLAY_RUNS, export_runs, load_replay_events, replay_events  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker")
    ap.add_argument("--use-configured-db", action="store_true", help="write into DATABASE_URL / the local DB")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()

    settings = get_settings()
    if not args.use_configured_db:
        scratch = Path(tempfile.mkdtemp(prefix="finsight-replay-")) / "replay.db"
        settings = settings.with_overrides(database_url="", sqlite_path=scratch,
                                           checkpoint_path=scratch.with_name("replay-checkpoints.db"))
    deps = build_deps(settings)
    ensure_corpus(deps.store, deps.embedder)
    events = [e for e in load_replay_events() if not args.ticker or e.ticker == args.ticker]
    print(f"replaying {len(events)} events with model={deps.llm.name} store={deps.store.dialect}")
    run_ids = replay_events(deps, events, graph=build_graph(deps))
    for rid in run_ids:
        r = deps.store.get_run(rid)
        head = ((r.get("brief") or {}).get("brief") or {}).get("headline", "")
        print(f"  {rid:40s} {r['status']:16s} urgent={bool(r['urgent'])} calls={r['model_calls']}  {head[:80]}")
    if not args.no_export and not args.ticker:
        n = export_runs(deps.store, run_ids)
        print(f"exported {n} runs to {REPLAY_RUNS.relative_to(REPLAY_RUNS.parents[2])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
