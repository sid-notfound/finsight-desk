"""Start, resume and inspect multi-agent runs.

A run pauses at human review (LangGraph interrupt). The paused state lives in
the checkpointer, keyed by run_id (the LangGraph thread_id), so it can be
resumed from any process after a restart. A run that ran out of model capacity
(every model rate limited) is saved at its last completed step and can be
resumed the same way.
"""

from __future__ import annotations

import uuid

from langgraph.types import Command

from .agents.common import company_dict
from .agents.finalize import run_row
from .deps import Deps
from .graph import build_graph
from .llm import RateLimitExhausted
from .schemas import Event, Review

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


def _invoke(deps: Deps, graph, payload, run_id: str) -> dict:
    try:
        return graph.invoke(payload, config_for(run_id))
    except RateLimitExhausted as err:
        snap = graph.get_state(config_for(run_id))
        state = dict(snap.values) if snap and snap.values else {"run_id": run_id}
        if "event" in state:
            deps.store.upsert_run({**run_row(state, "rate_limited"), "error": str(err)})
        return {**state, "status": "rate_limited", "error": str(err)}


def start_run(deps: Deps, event: Event, *, graph=None, checkpointer=None, run_id: str | None = None) -> dict:
    run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    graph = graph or build_graph(deps, checkpointer)
    state = initial_state(deps, event, run_id)
    deps.store.upsert_event(event.model_dump(mode="json"), origin="manual")
    deps.store.upsert_run(run_row(state, "running"))
    return _invoke(deps, graph, state, run_id)


def resume_run(deps: Deps, run_id: str, review: Review, *, graph=None, checkpointer=None) -> dict:
    """Deliver the analyst's decision to a run paused at human review."""
    graph = graph or build_graph(deps, checkpointer)
    if not is_awaiting_review(graph, run_id):
        raise RuntimeError(f"run {run_id} is not waiting for review")
    return _invoke(deps, graph, Command(resume=review.model_dump(mode="json")), run_id)


def retry_run(deps: Deps, run_id: str, *, graph=None, checkpointer=None) -> dict:
    """Resume a run that stopped on rate limits, from its last completed step."""
    graph = graph or build_graph(deps, checkpointer)
    return _invoke(deps, graph, None, run_id)


def is_awaiting_review(graph, run_id: str) -> bool:
    snap = graph.get_state(config_for(run_id))
    return bool(snap and snap.next and "human_review" in snap.next and snap.interrupts)


def run_state(graph, run_id: str) -> dict:
    snap = graph.get_state(config_for(run_id))
    return dict(snap.values) if snap and snap.values else {}
