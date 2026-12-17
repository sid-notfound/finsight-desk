"""Writer: drafts the brief from the collected evidence, or revises it from critic feedback."""

from __future__ import annotations

from ..deps import Deps
from ..llm import BudgetExceeded, SchemaEscalation
from ..prompts import WRITER_SYSTEM, writer_user
from ..schemas import BriefDraft, Claim
from ..trace import StepTimer
from .common import DeskState, budget_from, budget_update, evidence_map

MAX_FILING_PASSAGES = 10


def fallback_draft(state: DeskState, reason: str) -> BriefDraft:
    """Python-only draft used when the writer cannot produce valid output."""
    m, c, ev = state["market"], state["company"], state["event"]
    verb = "fell" if m["return_pct"] < 0 else "rose"
    return BriefDraft(
        headline=f"{c['name']} {verb} {abs(m['return_pct']):.2f}% on {ev['date']} (writer escalated)",
        what_happened=[Claim(text=f"{c['name']} {verb} {abs(m['return_pct']):.2f}% on {ev['date']}.",
                             source_ids=[f"PX:{c['ticker']}:{ev['date']}"])],
        unknowns=[f"The writer could not produce a valid brief: {reason}"],
    )


def select_evidence(state: DeskState) -> tuple[list, list]:
    evmap = evidence_map(state)
    data = [e for e in evmap.values() if e.kind == "data"]
    must = set(state.get("followup_ids") or [])
    filings = sorted((e for e in evmap.values() if e.kind == "filing"), key=lambda e: -(e.score or 0))
    chosen = [e for e in filings if e.source_id in must]
    chosen += [e for e in filings if e.source_id not in must][:max(0, MAX_FILING_PASSAGES - len(chosen))]
    memory = [e for e in evmap.values() if e.kind == "memory"]
    return [*data, *chosen], memory


def writer(state: DeskState, deps: Deps) -> dict:
    version = state.get("draft_version", 0) + 1
    action = "draft brief" if version == 1 else f"revise draft (revision {version - 1})"
    st = StepTimer("writer", action, ["brief_schema"])
    budget = budget_from(state, deps)
    evidence, memory = select_evidence(state)
    revising = version > 1 and state.get("critic")
    issues = state["critic"]["issues"] if revising else []
    previous = state.get("draft") if revising else None
    followup = (state.get("followups") or [None])[-1]
    ev, company, market = state["event"], state["company"], state["market"]
    escalations = list(state.get("escalations") or [])
    halt = False
    try:
        draft, meta = deps.llm.structured(
            task="write", system=WRITER_SYSTEM,
            user=writer_user(ev, company, market, evidence, memory=memory, corrections=state.get("corrections") or [],
                             critic_issues=issues, previous=previous, followup=followup),
            schema=BriefDraft, budget=budget,
            context={"event": ev, "company": company, "market": market,
                     "evidence": [e.model_dump(mode="json") for e in evidence],
                     "memory": [m.model_dump(mode="json") for m in memory],
                     "corrections": state.get("corrections") or [], "critic_issues": issues,
                     "queries": state.get("queries_done") or [], "followup": followup,
                     "followup_evidence": [e.model_dump(mode="json") for e in evidence
                                           if e.source_id in set(state.get("followup_ids") or [])],
                     "index_name": deps.watchlist.index_name},
        )
        st.add_meta(meta)
        detail = f"{len(draft.all_claims())} claims, {len(draft.drivers)} drivers"
    except (SchemaEscalation, BudgetExceeded) as err:
        draft = fallback_draft(state, str(err))
        escalations.append(f"Writer escalated: {err}")
        halt = True
        detail = f"escalated: {err}"
    return {"draft": draft.model_dump(mode="json"), "draft_version": version, "escalations": escalations,
            "halt": halt, **budget_update(state, budget), "trace": [st.done(detail)]}
