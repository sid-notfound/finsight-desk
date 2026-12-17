"""Memory agent: earlier briefs, their open questions, and analyst corrections for this company."""

from __future__ import annotations

from datetime import date

from ..deps import Deps
from ..schemas import Evidence
from ..trace import StepTimer
from .common import DeskState


def memory_agent(state: DeskState, deps: Deps) -> dict:
    st = StepTimer("memory_agent", "recall earlier briefs and corrections", ["pgvector_brief_search", "feedback_query"])
    ev, market = state["event"], state["market"]
    day = date.fromisoformat(ev["date"])
    hyps = " ".join((state.get("plan") or {}).get("hypotheses", []))
    qvec = deps.embedder.embed_query(f"{state['company']['name']} {market['classification']} move {hyps}")

    found: dict[str, dict] = {}
    for row in deps.store.search_briefs(ev["ticker"], day, qvec, k=5):
        if row["status"] != "final":
            continue
        b = row["brief"]
        drivers = "; ".join(d["claim"]["text"][:160] for d in b.get("drivers", [])[:2])
        unknowns = "; ".join(b.get("unknowns", [])[:2])
        text = f"Brief for {row['day']}: {b.get('headline', '')}."
        if drivers:
            text += f" Drivers then: {drivers}."
        if unknowns:
            text += f" Open questions then: {unknowns}"
        sid = f"MEM:brief:{row['brief_id']}"
        found[sid] = Evidence(source_id=sid, kind="memory", title=f"Approved brief {row['day']}", text=text,
                              published=date.fromisoformat(str(row["day"])[:10])).model_dump(mode="json")
        if len(found) >= 3:
            break

    corrections = []
    for fb in deps.store.list_feedback(ev["ticker"], before=day)[:5]:
        label = {"edit": "edited", "reject": "rejected"}.get(fb["action"], fb["action"])
        if fb["reason"]:
            corrections.append(f"On {fb['day']} the analyst {label} a brief: {fb['reason']}")
        for change in fb["detail"].get("changes", [])[:3]:
            corrections.append(f"On {fb['day']} the analyst changed: {change}")

    return {
        "evidence": found, "memory_done": True, "memory_ids": list(found), "corrections": corrections,
        "trace": [st.done(f"{len(found)} earlier brief(s), {len(corrections)} correction(s)")],
    }
