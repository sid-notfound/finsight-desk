"""Single-agent baseline: market and filing tools feed one writer call, with no critic.

Kept deliberately simple so the multi-agent system has an honest comparison point.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from ..deps import Deps
from ..llm import Budget, BudgetExceeded, SchemaEscalation
from ..prompts import WRITER_SYSTEM, writer_user
from ..schemas import Brief, BriefDraft, Event, Evidence, MarketReport
from ..tools.filings import search
from ..tools.prices import market_report
from ..trace import StepTimer
from .policy import urgency


@dataclass
class BaselineResult:
    run_id: str
    brief: Brief
    market: MarketReport
    evidence: dict[str, Evidence]
    urgent_reasons: list[str]
    trace: list[dict] = field(default_factory=list)
    model_calls: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    model: str | None = None
    status: str = "awaiting_review"


def company_dict(deps: Deps, ticker: str) -> dict:
    c = deps.watchlist.get(ticker)
    return {"ticker": c.ticker, "name": c.name, "sector": c.sector, "sector_index": c.sector_index,
            "sector_index_name": c.sector_index_name}


def run_baseline(deps: Deps, event: Event, *, k: int = 6, persist: bool = True) -> BaselineResult:
    t_start = time.perf_counter()
    run_id = f"base-{uuid.uuid4().hex[:10]}"
    budget = Budget(deps.settings.max_model_calls)
    company = company_dict(deps, event.ticker)
    trace: list[dict] = []

    st = StepTimer("single_agent", "market data", ["price_fetch", "return_calc", "volatility_calc"])
    market = market_report(deps.watchlist.get(event.ticker), event.date, deps.book, deps.watchlist)
    trace.append(st.done(f"return {market.return_pct:+.2f}%, {market.classification}"))

    st = StepTimer("single_agent", "filing search", ["vector_search"])
    query = f"{company['name']} results guidance regulatory action announcement"
    hits = search(deps.store, deps.embedder, event.ticker, query, event.date, k=k)
    trace.append(st.done(f"{len(hits)} passages for '{query}'"))

    evidence = {e.source_id: e for e in [*market.evidence, *hits]}
    ev_dict, mk_dict = event.model_dump(mode="json"), market.model_dump(mode="json")
    st = StepTimer("single_agent", "write brief", ["brief_schema"])
    escalations: list[str] = []
    try:
        draft, meta = deps.llm.structured(
            task="baseline_write", system=WRITER_SYSTEM,
            user=writer_user(ev_dict, company, mk_dict, list(evidence.values())),
            schema=BriefDraft, budget=budget,
            context={"event": ev_dict, "company": company, "market": mk_dict, "queries": [query],
                     "evidence": [e.model_dump(mode="json") for e in evidence.values()],
                     "index_name": deps.watchlist.index_name},
        )
        st.add_meta(meta)
    except (SchemaEscalation, BudgetExceeded) as err:
        draft = BriefDraft(headline=f"{company['name']} moved {market.return_pct:+.2f}% on {event.date}",
                           unknowns=[f"Writer failed: {err}"])
        escalations.append(f"Escalated: {err}")
    trace.append(st.done(f"{len(draft.all_claims())} claims"))

    brief = Brief(event_id=event.event_id, ticker=event.ticker, **draft.model_dump())
    reasons = urgency(brief, market, deps.settings.urgent_move_pct, escalations=escalations)
    result = BaselineResult(
        run_id=run_id, brief=brief, market=market, evidence=evidence, urgent_reasons=reasons, trace=trace,
        model_calls=sum(s["model_calls"] for s in trace), cost_usd=sum(s["cost_usd"] for s in trace),
        seconds=time.perf_counter() - t_start, model=next((s["model"] for s in trace if s["model"]), None),
    )
    if persist:
        deps.store.upsert_run({
            "run_id": run_id, "event_id": event.event_id, "ticker": event.ticker, "day": event.date, "mode": "baseline",
            "status": result.status, "urgent": bool(reasons), "urgent_reasons": reasons, "model": result.model,
            "model_calls": result.model_calls, "cost_usd": result.cost_usd,
            "brief": {"brief": brief.model_dump(mode="json"), "market": mk_dict,
                      "evidence": {k: v.model_dump(mode="json") for k, v in evidence.items()}},
            "trace": trace,
        })
    return result
