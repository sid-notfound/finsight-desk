"""Human review: every brief pauses here (LangGraph interrupt) until the analyst acts.

Code before `interrupt()` runs again on resume, so it must stay side-effect free.
"""

from __future__ import annotations

from datetime import date

from langgraph.types import interrupt

from ..deps import Deps
from ..schemas import Brief, Review
from ..tools.checkers import check_claim
from ..trace import StepTimer
from .common import DeskState, evidence_map
from .finalize import run_row


def brief_summary(brief: dict) -> str:
    drivers = "; ".join(d["claim"]["text"] for d in brief.get("drivers", [])[:3])
    return f"{brief['headline']}. {drivers}"


def diff_briefs(original: dict, edited: dict) -> list[str]:
    changes = []
    if original.get("headline") != edited.get("headline"):
        changes.append(f"headline '{original.get('headline')}' -> '{edited.get('headline')}'")

    def texts(b: dict) -> list[str]:
        return [c["text"] for c in b.get("what_happened", [])] + [d["claim"]["text"] for d in b.get("drivers", [])] + \
               [c["text"] for c in b.get("risks", [])]

    before, after = texts(original), texts(edited)
    changes += [f"removed claim '{t[:200]}'" for t in before if t not in after]
    changes += [f"added claim '{t[:200]}'" for t in after if t not in before]
    return changes


def _mark_edited(brief: Brief, state: DeskState) -> Brief:
    """Analyst edits are kept, but claims the checkers cannot verify are labelled as such."""
    evmap = evidence_map(state)

    def mark(c):
        issues, _ = check_claim(c, evmap)
        return c.model_copy(update={"status": "unverified" if issues else "supported",
                                    "note": ("Analyst edit; " + "; ".join(i.detail for i in issues)) if issues else ""})

    brief.what_happened = [mark(c) for c in brief.what_happened]
    for d in brief.drivers:
        d.claim = mark(d.claim)
    brief.risks = [mark(c) for c in brief.risks]
    return brief


def human_review(state: DeskState, deps: Deps) -> dict:
    decision = interrupt({"run_id": state["run_id"], "headline": state["brief"]["headline"],
                          "urgent_reasons": state.get("urgent_reasons") or []})
    review = Review.model_validate(decision)
    st = StepTimer("human", f"review: {review.action}", ["review_queue"])
    ev = state["event"]
    day = date.fromisoformat(ev["date"])
    store = deps.store

    if review.action == "follow_up":
        q = review.question.strip()
        step = st.done(f"follow-up question: {q[:200]}")
        update = {"followups": [*(state.get("followups") or []), q], "draft_version": 0, "critic_version": 0,
                  "critic": None, "critic_rejected": False, "budget_used": 0, "halt": False,
                  "status": "running", "review": review.model_dump(mode="json"), "next": "supervisor"}
        store.upsert_run(run_row({**state, **update}, "running", [step]))
        return {**update, "trace": [step]}

    brief = state["brief"]
    if review.action == "approve":
        status = "approved"
        store.save_brief(run_id=state["run_id"], event_id=ev["event_id"], ticker=ev["ticker"], day=day, status="final",
                         brief=brief, summary=brief_summary(brief), reviewer=review.reviewer,
                         vector=deps.embedder.embed_query(brief_summary(brief)))
        detail = "approved as final"
    elif review.action == "edit":
        if review.edited_brief is None:
            raise ValueError("edit requires edited_brief")
        edited = _mark_edited(review.edited_brief, state).model_dump(mode="json")
        changes = diff_briefs(brief, edited)
        store.add_feedback(run_id=state["run_id"], ticker=ev["ticker"], day=day, action="edit", reason=review.reason,
                           detail={"changes": changes})
        store.save_brief(run_id=state["run_id"], event_id=ev["event_id"], ticker=ev["ticker"], day=day, status="final",
                         brief=edited, summary=brief_summary(edited), reviewer=review.reviewer,
                         vector=deps.embedder.embed_query(brief_summary(edited)))
        brief, status, detail = edited, "approved", f"edited and approved ({len(changes)} change(s))"
    else:
        status = "rejected"
        store.add_feedback(run_id=state["run_id"], ticker=ev["ticker"], day=day, action="reject", reason=review.reason,
                           detail={"headline": brief["headline"]})
        store.save_brief(run_id=state["run_id"], event_id=ev["event_id"], ticker=ev["ticker"], day=day, status="rejected",
                         brief=brief, summary=brief_summary(brief), reviewer=review.reviewer,
                         vector=deps.embedder.embed_query(brief_summary(brief)))
        detail = f"rejected: {review.reason[:200]}"

    step = st.done(detail)
    update = {"brief": brief, "status": status, "review": review.model_dump(mode="json"), "next": "end"}
    store.upsert_run(run_row({**state, **update}, status, [step]))
    return {**update, "trace": [step]}
