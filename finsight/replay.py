"""Replay mode: rerun saved historical events so the demo works without live data or a key.

`scripts/replay.py` reruns the events in `data/replay/events.yaml` through the
multi-agent graph and exports the finished runs to `data/replay/runs.jsonl`.
The app loads that file on first start (`bootstrap.ensure_replays`), and any
replay can be rerun from the app with the visitor's own key or offline.
"""

from __future__ import annotations

import json
import uuid
from datetime import date
from pathlib import Path

import yaml

from .config import REPLAY_DIR
from .deps import Deps
from .schemas import Event
from .store import Store

REPLAY_EVENTS = REPLAY_DIR / "events.yaml"
REPLAY_RUNS = REPLAY_DIR / "runs.jsonl"


def load_replay_events(path: Path = REPLAY_EVENTS) -> list[Event]:
    raw = yaml.safe_load(path.read_text())["events"]
    out = []
    for e in raw:
        day = e["date"] if isinstance(e["date"], date) else date.fromisoformat(str(e["date"]))
        out.append(Event(event_id=Event.make_id(e["ticker"], day, "price_move"), ticker=e["ticker"], date=day,
                         kind="price_move", note=e.get("note", "")))
    return sorted(out, key=lambda e: e.date)


def replay_events(deps: Deps, events: list[Event], *, graph=None) -> list[str]:
    """Run each event through the graph (chronologically, so memory builds up). Returns run IDs."""
    from .runner import start_run

    run_ids = []
    for e in sorted(events, key=lambda e: e.date):
        run_id = f"replay-{e.ticker.split('.')[0]}-{e.date.isoformat()}-{uuid.uuid4().hex[:4]}"
        start_run(deps, e, graph=graph, run_id=run_id)
        run_ids.append(run_id)
    return run_ids


def export_runs(store: Store, run_ids: list[str], path: Path = REPLAY_RUNS) -> int:
    rows = [store.get_run(r) for r in run_ids]
    rows = [r for r in rows if r is not None]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, default=str, sort_keys=True) + "\n" for r in rows))
    return len(rows)
