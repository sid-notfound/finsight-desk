"""Finalize: apply critic verdicts, decide urgency and save the run for review."""

from __future__ import annotations

from ..deps import Deps
from ..schemas import BriefDraft, CriticReport, MarketReport
from ..tools.checkers import apply_verdicts, check_brief, extract_numbers, number_supported
from ..trace import StepTimer
from .common import DeskState, evidence_map
from .policy import urgency


def run_row(state: DeskState, status: str, extra_trace: list[dict] | None = None) -> dict:
    trace = [*(state.get("trace") or []), *(extra_trace or [])]
    return {
        "run_id": state["run_id"], "event_id": state["event"]["event_id"], "ticker": state["event"]["ticker"],
        "day": state["event"]["date"], "mode": state.get("mode", "multi"), "status": status,
        "urgent": bool(state.get("urgent_reasons")), "urgent_reasons": state.get("urgent_reasons") or [],
        "model": next((s["model"] for s in trace if s.get("model")), None),
        "model_calls": sum(s.get("model_calls", 0) for s in trace),
        "cost_usd": round(sum(s.get("cost_usd", 0.0) for s in trace), 6),
        "brief": {"brief": state.get("brief"), "market": state.get("market"), "evidence": state.get("evidence"),
                  "plan": state.get("plan"), "draft_version": state.get("draft_version", 0),
                  "review": state.get("review")},
        "critic": state.get("critic"), "trace": trace,
    }


def finalize(state: DeskState, deps: Deps) -> dict:
    st = StepTimer("supervisor", "finalize brief and decide urgency", ["urgency_rules"])
    evmap = evidence_map(state)
    draft = BriefDraft.model_validate(state["draft"])
    report = CriticReport.model_validate(state["critic"]) if state.get("critic") else check_brief(draft, evmap)
    ev, market = state["event"], MarketReport.model_validate(state["market"])
    brief = apply_verdicts(draft, report, event_id=ev["event_id"], ticker=ev["ticker"])

    all_nums = extract_numbers("\n".join(e.text for e in evmap.values()))
    if any(not number_supported(v, d, all_nums) for v, d in extract_numbers(brief.headline)):
        verb = "fell" if market.return_pct < 0 else "rose"
        brief.headline = f"{state['company']['name']} {verb} {abs(market.return_pct):.2f}% on {ev['date']}"

    reasons = urgency(brief, market, deps.settings.urgent_move_pct,
                      critic_rejected=bool(state.get("critic_rejected")), escalations=state.get("escalations") or [])
    update = {"brief": brief.model_dump(mode="json"), "urgent_reasons": reasons, "status": "awaiting_review"}
    step = st.done(("URGENT: " + " | ".join(reasons)) if reasons else "routine review")
    deps.store.upsert_run(run_row({**state, **update}, "awaiting_review", [step]))
    return {**update, "trace": [step]}
