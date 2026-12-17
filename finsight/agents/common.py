"""Helpers shared by the graph nodes."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from ..deps import Deps
from ..llm import Budget
from ..schemas import Evidence


def merge_dicts(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class DeskState(TypedDict, total=False):
    run_id: str
    mode: str
    event: dict
    company: dict
    market: dict | None
    plan: dict | None
    queries_done: list[str]
    broadened: bool
    evidence: Annotated[dict[str, dict], merge_dicts]
    memory_done: bool
    memory_ids: list[str]
    corrections: list[str]
    draft: dict | None
    draft_version: int
    critic: dict | None
    critic_version: int
    budget_used: int
    cache_hits: int
    escalations: list[str]
    followups: list[str]
    followup_ids: list[str]
    brief: dict | None
    urgent_reasons: list[str]
    critic_rejected: bool
    halt: bool
    review: dict | None
    status: str
    next: str
    trace: Annotated[list[dict], operator.add]


def budget_from(state: DeskState, deps: Deps) -> Budget:
    return Budget(deps.settings.max_model_calls, used=state.get("budget_used", 0))


def budget_update(state: DeskState, budget: Budget) -> dict[str, Any]:
    return {"budget_used": budget.used, "cache_hits": state.get("cache_hits", 0) + budget.cache_hits}


def evidence_map(state: DeskState) -> dict[str, Evidence]:
    return {k: Evidence.model_validate(v) for k, v in (state.get("evidence") or {}).items()}


def company_dict(deps: Deps, ticker: str) -> dict:
    c = deps.watchlist.get(ticker)
    return {"ticker": c.ticker, "name": c.name, "sector": c.sector, "sector_index": c.sector_index,
            "sector_index_name": c.sector_index_name}
