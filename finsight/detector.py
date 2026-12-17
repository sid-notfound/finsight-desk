"""Event detector: scans the watchlist for material price moves and newly published filings.

Run on a schedule by GitHub Actions (`.github/workflows/detect.yml`) through
`scripts/detect_events.py`. New events are stored once (event IDs are
deterministic) and, within a run budget, investigated by the multi-agent graph;
the resulting briefs wait in the review queue.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from .config import Watchlist
from .deps import Deps
from .schemas import Event
from .store import Store
from .tools.prices import PriceBook, daily_return_pct, volume_ratio


def scan_prices(book: PriceBook, watchlist: Watchlist, start: date, end: date,
                move_pct: float, volume_min: float) -> list[Event]:
    """A day is material if |return| >= move_pct, or volume >= volume_min x average with at least half that move."""
    events = []
    for c in watchlist.companies:
        df = book.ensure(c.ticker, end, lookback_days=(end - start).days + 45)
        days = df.index[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        for ts in days:
            d = ts.date()
            try:
                ret = daily_return_pct(df, d)
            except ValueError:
                continue
            vr = volume_ratio(df, d)
            heavy = vr is not None and vr >= volume_min and abs(ret) >= move_pct / 2
            if abs(ret) >= move_pct or heavy:
                vr_text = f" on {vr:.1f}x average volume" if vr is not None else ""
                events.append(Event(event_id=Event.make_id(c.ticker, d, "price_move"), ticker=c.ticker, date=d,
                                    kind="price_move", move_pct=round(ret, 2), volume_ratio=round(vr, 2) if vr else None,
                                    note=f"{ret:+.2f}%{vr_text}"))
    return events


def next_trading_day(book: PriceBook, ticker: str, day: date) -> date | None:
    df = book.ensure(ticker, day + timedelta(days=7))
    later = df.index[df.index >= pd.Timestamp(day)]
    return later[0].date() if len(later) else None


def scan_filings(store: Store, book: PriceBook, watchlist: Watchlist, start: date, end: date) -> list[Event]:
    """Filings published in the window become events on the first trading session on or after publication."""
    events = []
    for c in watchlist.companies:
        for doc in store.list_documents(c.ticker, as_of=end):
            published = date.fromisoformat(str(doc["published"])[:10])
            if published < start:
                continue
            session = next_trading_day(book, c.ticker, published)
            if session is None or session > end + timedelta(days=4):
                continue
            events.append(Event(event_id=Event.make_id(c.ticker, session, "filing"), ticker=c.ticker, date=session,
                                kind="filing", filing_doc_id=doc["doc_id"], note=f"new filing: {doc['title']}"))
    return events


def merge_events(price: list[Event], filing: list[Event]) -> list[Event]:
    """A filing on the same session as a price move is attached to the price event instead of duplicating it."""
    by_key = {(e.ticker, e.date): e for e in price}
    out = list(price)
    for f in filing:
        hit = by_key.get((f.ticker, f.date))
        if hit is None:
            out.append(f)
        elif hit.filing_doc_id is None:
            hit.filing_doc_id = f.filing_doc_id
            hit.note += f"; {f.note}"
    return sorted(out, key=lambda e: (e.date, e.ticker))


@dataclass
class DetectionResult:
    found: list[Event] = field(default_factory=list)
    new: list[Event] = field(default_factory=list)
    runs: list[dict] = field(default_factory=list)
    skipped: list[Event] = field(default_factory=list)


def detect(deps: Deps, start: date, end: date, *, investigate: bool = True, max_runs: int = 8,
           graph=None, origin: str = "detector") -> DetectionResult:
    """Find events in [start, end], store the new ones and investigate up to `max_runs` not yet investigated.

    The default of 8 runs keeps a scheduled job inside the free tier: 8 runs x 6 calls < 50 requests a day.
    """
    from .runner import start_run

    s = deps.settings
    found = merge_events(scan_prices(deps.book, deps.watchlist, start, end, s.detect_move_pct, s.detect_volume_ratio),
                         scan_filings(deps.store, deps.book, deps.watchlist, start, end))
    res = DetectionResult(found=found)
    res.new = [e for e in found if deps.store.upsert_event(e.model_dump(mode="json"), origin=origin)]
    if not investigate:
        return res
    investigated = {r["event_id"] for r in deps.store.list_runs(limit=100_000) if r["mode"] == "multi"}
    queue = sorted((e for e in found if e.event_id not in investigated),
                   key=lambda e: -(abs(e.move_pct) if e.move_pct is not None else 0))
    for e in queue:
        if len(res.runs) >= max_runs:
            res.skipped.append(e)
            continue
        out = start_run(deps, e, graph=graph)
        res.runs.append({"event_id": e.event_id, "run_id": out["run_id"], "status": out.get("status")})
    return res
