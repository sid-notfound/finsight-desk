"""Supervisor: plans the investigation, delegates to specialists and decides when evidence is enough.

Routing is deterministic Python so the run budget and revision limit are always
enforced; the model is used once per investigation, to write the plan.
"""

from __future__ import annotations

from datetime import date

from ..deps import Deps
from ..llm import BudgetExceeded, SchemaEscalation
from ..prompts import SUPERVISOR_SYSTEM, event_header, format_evidence
from ..schemas import InvestigationPlan
from ..trace import StepTimer
from .common import DeskState, budget_from, budget_update, evidence_map
from .filings import pending_queries

STRONG_PASSAGE = 0.45


def default_plan(state: DeskState) -> InvestigationPlan:
    name = state["company"]["name"]
    return InvestigationPlan(
        hypotheses=["Company announcement (results, guidance, regulatory action)", "Market or sector move"],
        filing_queries=[f"{name} results guidance outlook", f"{name} regulatory action restrictions allegations"],
        rationale="Default plan (planner unavailable).",
    )


def _plan(state: DeskState, deps: Deps) -> dict:
    st = StepTimer("supervisor", "plan investigation", ["routing", "run_budget"])
    budget = budget_from(state, deps)
    ev, company, market = state["event"], state["company"], state["market"]
    docs = deps.store.list_documents(ev["ticker"], as_of=date.fromisoformat(ev["date"]))
    doc_lines = "\n".join(f"- {d['doc_id']}: {d['title']} (published {d['published']})" for d in docs[-12:]) or "- none"
    data = [e for e in evidence_map(state).values() if e.kind == "data"]
    escalations = list(state.get("escalations") or [])
    try:
        plan, meta = deps.llm.structured(
            task="plan", system=SUPERVISOR_SYSTEM,
            user=(f"{event_header(ev, company, market)}\n\n## Market data (computed in Python)\n{format_evidence(data)}"
                  f"\n\n## Documents available on or before the event date\n{doc_lines}"),
            schema=InvestigationPlan, budget=budget,
            context={"event": ev, "company": company, "market": market, "documents": docs},
        )
        st.add_meta(meta)
    except SchemaEscalation as err:
        plan = default_plan(state)
        escalations.append(f"Planner output invalid twice; used default plan ({err}).")
    except BudgetExceeded as err:
        plan = default_plan(state)
        escalations.append(f"Escalated: {err}")
    planned = st.done(f"{len(plan.filing_queries)} queries; hypotheses: {'; '.join(plan.hypotheses)[:200]}")
    handoff = _route("filings_analyst", f"search filings for: {'; '.join(plan.filing_queries)[:200]}")
    return {"plan": plan.model_dump(mode="json"), "escalations": escalations, "next": "filings_analyst",
            **budget_update(state, budget), "trace": [planned, *handoff["trace"]]}


def _route(agent: str, why: str, extra: dict | None = None) -> dict:
    st = StepTimer("supervisor", f"delegate to {agent}", ["routing"])
    return {"next": agent, **(extra or {}), "trace": [st.done(why)]}


def supervisor(state: DeskState, deps: Deps) -> dict:
    if state.get("market") is None:
        return _route("market_analyst", "need the price move explained against index and sector")
    if state.get("plan") is None:
        return _plan(state, deps)
    if state.get("halt"):
        return _route("finalize", "writer escalated; stopping")
    if pending_queries(state):
        return _route("filings_analyst", f"{len(pending_queries(state))} open filing queries")
    plan = state["plan"]
    if plan.get("use_memory", True) and not state.get("memory_done"):
        return _route("memory_agent", "recall earlier briefs, open questions and analyst corrections")

    evmap = evidence_map(state)
    strong = [e for e in evmap.values() if e.kind == "filing" and (e.score or 0) >= STRONG_PASSAGE]
    if not strong and not state.get("broadened"):
        name = state["company"]["name"]
        q = f"{name} announcement {state['event']['date']} results regulatory order allegation"
        return _route("filings_analyst", "evidence too weak; broadening the filing search",
                      {"plan": {**plan, "filing_queries": [*plan.get("filing_queries", []), q]}, "broadened": True})

    version, checked = state.get("draft_version", 0), state.get("critic_version", 0)
    if version == 0:
        return _route("writer", f"evidence collected: {len(evmap)} items")
    if checked != version:
        return _route("critic", f"check draft v{version}")
    report = state["critic"]
    revisions = version - 1
    if report["verdict"] == "revise":
        if revisions >= deps.settings.max_revisions:
            return _route("finalize", f"critic still rejects after {revisions} revision(s); escalating", {"critic_rejected": True})
        if budget_from(state, deps).remaining < 1:
            return _route("finalize", "no model calls left for a revision; escalating",
                          {"critic_rejected": True,
                           "escalations": [*(state.get("escalations") or []), "Model-call cap reached before revision."]})
        return _route("writer", f"critic found {len(report['issues'])} problem(s); sending draft back")
    return _route("finalize", "critic accepted the draft")
