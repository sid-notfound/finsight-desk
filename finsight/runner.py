"""Start multi-agent runs and record their outcome."""

from __future__ import annotations

import uuid

from .agents.common import company_dict
from .agents.finalize import run_row
from .deps import Deps
from .graph import build_graph
from .llm import RateLimitExhausted
from .schemas import Event

RECURSION_LIMIT = 80


def initial_state(deps: Deps, event: Event, run_id: str) -> dict:
    return {
        "run_id": run_id, "mode": "multi", "event": event.model_dump(mode="json"),
        "company": company_dict(deps, event.ticker), "market": None, "plan": None, "queries_done": [],
        "evidence": {}, "draft": None, "draft_version": 0, "critic": None, "critic_version": 0,
        "budget_used": 0, "cache_hits": 0, "escalations": [], "followups": [], "followup_ids": [],
        "trace": [], "status": "running",
    }


def config_for(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}


def start_run(deps: Deps, event: Event, *, graph=None, run_id: str | None = None) -> dict:
    run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    graph = graph or build_graph(deps)
    state = initial_state(deps, event, run_id)
    deps.store.upsert_event(event.model_dump(mode="json"), origin="manual")
    deps.store.upsert_run(run_row(state, "running"))
    try:
        return graph.invoke(state, config_for(run_id))
    except RateLimitExhausted as err:
        deps.store.upsert_run({**run_row(state, "rate_limited"), "error": str(err)})
        return {**state, "status": "rate_limited", "error": str(err)}
