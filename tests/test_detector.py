"""Phase 5: event detector and replay mode."""

from __future__ import annotations

from datetime import date

from finsight.bootstrap import ensure_replays
from finsight.deps import build_deps
from finsight.detector import detect, merge_events, scan_filings, scan_prices
from finsight.llm.offline import OfflineLLM
from finsight.replay import REPLAY_RUNS, export_runs, load_replay_events, replay_events
from finsight.schemas import Event
from finsight.store import SqliteStore

from .test_review import fresh_store

WEEK = (date(2024, 4, 18), date(2024, 4, 26))


def test_price_scan_finds_material_moves_only(book, watchlist, settings):
    events = scan_prices(book, watchlist, *WEEK, settings.detect_move_pct, settings.detect_volume_ratio)
    by_id = {e.event_id: e for e in events}
    kotak = by_id["KOTAKBANK.NS:2024-04-25:price_move"]
    assert kotak.move_pct == -10.87 and kotak.volume_ratio > 10
    assert all(abs(e.move_pct) >= settings.detect_move_pct or (e.volume_ratio or 0) >= settings.detect_volume_ratio
               for e in events)
    assert not any(e.ticker == "INFY.NS" for e in events)


def test_filing_scan_maps_weekend_publication_to_next_session(corpus_store, book, watchlist):
    events = {e.event_id: e for e in scan_filings(corpus_store, book, watchlist, *WEEK)}
    hdfc = events["HDFCBANK.NS:2024-04-22:filing"]  # published Saturday 2024-04-20
    assert hdfc.filing_doc_id == "HDFCBANK-Q4FY24-RESULTS"
    assert events["KOTAKBANK.NS:2024-04-24:filing"].filing_doc_id == "RBI-KOTAK-2024-04-24"
    assert all(e.date <= WEEK[1] for e in events.values())


def test_same_day_filing_is_attached_to_price_event():
    d = date(2024, 1, 17)
    price = [Event(event_id=Event.make_id("HDFCBANK.NS", d, "price_move"), ticker="HDFCBANK.NS", date=d,
                   kind="price_move", move_pct=-8.44, note="-8.44%")]
    filing = [Event(event_id=Event.make_id("HDFCBANK.NS", d, "filing"), ticker="HDFCBANK.NS", date=d, kind="filing",
                    filing_doc_id="HDFCBANK-Q3FY24-RESULTS", note="new filing: results"),
              Event(event_id=Event.make_id("INFY.NS", d, "filing"), ticker="INFY.NS", date=d, kind="filing",
                    filing_doc_id="X", note="new filing: x")]
    merged = merge_events(price, filing)
    assert [e.event_id for e in merged] == ["HDFCBANK.NS:2024-01-17:price_move", "INFY.NS:2024-01-17:filing"]
    assert merged[0].filing_doc_id == "HDFCBANK-Q3FY24-RESULTS" and "new filing" in merged[0].note


def test_detect_is_idempotent_and_respects_run_budget(settings, corpus_store):
    store = fresh_store(settings, corpus_store)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    first = detect(deps, *WEEK, max_runs=2)
    assert len(first.new) == len(first.found) >= 4
    assert len(first.runs) == 2 and first.skipped
    biggest = max(first.found, key=lambda e: abs(e.move_pct or 0))
    assert first.runs[0]["event_id"] == biggest.event_id == "KOTAKBANK.NS:2024-04-25:price_move"
    assert all(store.get_run(r["run_id"])["status"] == "awaiting_review" for r in first.runs)

    second = detect(deps, *WEEK, max_runs=50)
    assert second.new == []
    assert {r["event_id"] for r in second.runs} == {e.event_id for e in first.skipped}
    assert detect(deps, *WEEK).runs == []


def test_filing_event_reads_its_trigger_document(settings, corpus_store):
    store = fresh_store(settings, corpus_store)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    detect(deps, date(2024, 4, 20), date(2024, 4, 22), max_runs=5)
    run = next(r for r in store.list_runs() if r["event_id"] == "HDFCBANK.NS:2024-04-22:filing")
    assert "FIL:HDFCBANK-Q4FY24-RESULTS:p1:page" in run["brief"]["evidence"]
    assert any("document_reader" in s["tools"] for s in run["trace"] if s["agent"] == "filings_analyst")


def test_replay_roundtrip(settings, corpus_store, tmp_path):
    events = load_replay_events()
    assert len(events) >= 8 and events == sorted(events, key=lambda e: e.date)
    store = fresh_store(settings, corpus_store)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    ids = replay_events(deps, [e for e in events if e.ticker == "KOTAKBANK.NS"])
    out = tmp_path / "runs.jsonl"
    assert export_runs(store, ids, out) == 1

    viewer = SqliteStore(tmp_path / "viewer.db")
    assert ensure_replays(viewer, out) == 1
    assert ensure_replays(viewer, out) == 0
    run = viewer.list_runs(status="replay")[0]
    assert run["brief"]["brief"]["drivers"] and run["trace"]


def test_committed_replays_load(tmp_path):
    viewer = SqliteStore(tmp_path / "viewer.db")
    n = ensure_replays(viewer, REPLAY_RUNS)
    runs = viewer.list_runs(status="replay")
    assert n == len(runs) == len(load_replay_events())
    for r in runs:
        ev = r["brief"]["evidence"]
        cited = {s for c in r["brief"]["brief"]["what_happened"] for s in c["source_ids"]}
        cited |= {s for d in r["brief"]["brief"]["drivers"] for s in d["claim"]["source_ids"]}
        assert cited <= set(ev), f"{r['run_id']} cites evidence it does not carry"
