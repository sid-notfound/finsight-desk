"""Phase 2: one agent end to end writes a cited brief."""

from __future__ import annotations

from datetime import date

from finsight.agents.baseline import run_baseline
from finsight.deps import build_deps
from finsight.llm.offline import OfflineLLM
from finsight.schemas import Event
from finsight.tools.checkers import check_brief


def ev(ticker: str, day: str) -> Event:
    d = date.fromisoformat(day)
    return Event(event_id=Event.make_id(ticker, d, "price_move"), ticker=ticker, date=d, kind="price_move")


def test_baseline_writes_cited_brief(settings, corpus_store):
    deps = build_deps(settings, store=corpus_store, llm=OfflineLLM())
    res = run_baseline(deps, ev("KOTAKBANK.NS", "2024-04-25"), persist=False)
    brief = res.brief
    assert brief.what_happened[0].source_ids == ["PX:KOTAKBANK.NS:2024-04-25"]
    assert any(s.startswith("FIL:RBI-KOTAK") for d in brief.drivers for s in d.claim.source_ids)
    report = check_brief(brief, res.evidence)
    assert report.number_errors == 0 and report.claims_supported == report.claims_total
    assert res.model_calls == 1
    assert any("threshold" in r for r in res.urgent_reasons)


def test_baseline_market_wide_move_not_urgent(settings, corpus_store):
    deps = build_deps(settings, store=corpus_store, llm=OfflineLLM())
    res = run_baseline(deps, ev("HDFCBANK.NS", "2024-06-04"), persist=False)
    assert res.market.classification == "market-wide"
    assert res.urgent_reasons == []


def test_baseline_persists_run(settings, corpus_store):
    deps = build_deps(settings, store=corpus_store, llm=OfflineLLM())
    res = run_baseline(deps, ev("INFY.NS", "2023-04-17"))
    row = corpus_store.get_run(res.run_id)
    assert row["mode"] == "baseline" and row["brief"]["brief"]["headline"].startswith("Infosys fell 9.42%")
