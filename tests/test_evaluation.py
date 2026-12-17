"""Phase 6: evaluation scoring and the resumable runner."""

from __future__ import annotations

import json

from finsight.deps import build_deps
from finsight.evaluation import (EvalEvent, done_keys, driver_found, load_eval_events, run_eval, score_brief,
                                 summarize)
from finsight.llm.offline import OfflineLLM
from finsight.schemas import Event

from .test_review import fresh_store

EXPECTED = {"what": "RBI action", "sources": ["RBI-KOTAK-2024-04-24"], "any": ["onboarding", "credit card"]}


def brief_with(text: str, ids: list[str]) -> dict:
    return {"event_id": "e", "ticker": "KOTAKBANK.NS", "headline": "h", "what_happened": [],
            "drivers": [{"claim": {"text": text, "source_ids": ids}, "confidence": "high"}],
            "risks": [], "unknowns": [], "contradictions": []}


def test_eval_set_shape():
    events = load_eval_events()
    assert len(events) == 25
    assert len({e.event.event_id for e in events}) == 25
    assert sum(e.expected_urgent for e in events) == 18
    for e in events:
        for d in e.drivers:
            assert d["sources"] and d["any"] and all(p == p.lower() for p in d["any"])


def test_driver_needs_both_source_and_phrase():
    assert driver_found(EXPECTED, brief_with("RBI stopped onboarding of new customers", ["FIL:RBI-KOTAK-2024-04-24:p1:c1"]))
    assert not driver_found(EXPECTED, brief_with("RBI stopped onboarding of new customers", ["FIL:OTHER:p1:c1"]))
    assert not driver_found(EXPECTED, brief_with("The bank reported results", ["FIL:RBI-KOTAK-2024-04-24:p1:c1"]))
    market = {"sources": ["IDX", "SEC"], "any": ["market-wide"]}
    assert driver_found(market, brief_with("The move was market-wide", ["IDX:^NSEI:2024-06-04", "STAT:X:2024-06-04"]))


def test_score_counts_unsupported_numbers():
    ev = {"FIL:D:p1:c1": {"source_id": "FIL:D:p1:c1", "kind": "filing", "title": "t",
                          "text": "RBI stopped onboarding of new customers through online channels."}}
    good = brief_with("RBI stopped onboarding of new customers through online channels.", ["FIL:D:p1:c1"])
    bad = brief_with("RBI stopped onboarding of 45% of new customers through online channels.", ["FIL:D:p1:c1"])
    ee = EvalEvent(Event(event_id="e", ticker="KOTAKBANK.NS", date="2024-04-25", kind="price_move"),
                   [EXPECTED | {"sources": ["D"]}], True, "", "")
    g, b = score_brief(good, ev, ee, urgent=True), score_brief(bad, ev, ee, urgent=False)
    assert (g["claims_supported"], g["number_errors"], g["drivers_found"], g["escalation"]) == (1, 0, 1, "correct")
    assert (b["claims_supported"], b["number_errors"], b["escalation"]) == (0, 1, "missed")


def test_eval_runner_resumes(settings, corpus_store, tmp_path, monkeypatch):
    import finsight.evaluation as evaluation

    few = load_eval_events()[:2]
    monkeypatch.setattr(evaluation, "load_eval_events", lambda: few)
    store = fresh_store(settings, corpus_store)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    out = tmp_path / "r.jsonl"
    assert run_eval(deps, out, limit=3, log=lambda *_: None) == 3
    assert run_eval(deps, out, log=lambda *_: None) == 1
    assert run_eval(deps, out, log=lambda *_: None) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert done_keys(out) == {(e.event.event_id, s) for e in few for s in ("baseline", "multi")}
    multi = [r for r in rows if r["system"] == "multi"]
    assert all(store.get_run(r["run_id"])["status"] == "approved" for r in multi)
    s = summarize(rows)
    assert s["baseline"]["briefs"] == s["multi"]["briefs"] == 2
    assert s["multi"]["model_calls_per_brief"] <= settings.max_model_calls
