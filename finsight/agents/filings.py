"""Filings analyst: finds relevant passages with vector search and reads the best page in full."""

from __future__ import annotations

from datetime import date

from ..deps import Deps
from ..schemas import Evidence
from ..tools.filings import read_document_page, read_page, search
from ..trace import StepTimer
from .common import DeskState

PER_QUERY = 4


def pending_queries(state: DeskState) -> list[str]:
    plan = state.get("plan") or {}
    done = set(state.get("queries_done", []))
    wanted = [*(state.get("followups") or []), *plan.get("filing_queries", [])]
    return [q for q in dict.fromkeys(wanted) if q not in done]


def filings_analyst(state: DeskState, deps: Deps) -> dict:
    ev = state["event"]
    day = date.fromisoformat(ev["date"])
    queries = pending_queries(state)
    st = StepTimer("filings_analyst", f"search filings ({len(queries)} queries)", ["vector_search"])
    found: dict[str, dict] = {}
    followup_ids = list(state.get("followup_ids") or [])
    followups = set(state.get("followups") or [])
    best: Evidence | None = None
    trigger = ev.get("filing_doc_id")
    if trigger and not state.get("queries_done"):
        page = read_document_page(deps.store, trigger, 1, day)
        if page is not None:
            st.tools.append("document_reader")
            found[page.source_id] = page.model_dump(mode="json")
    for q in queries:
        for hit in search(deps.store, deps.embedder, ev["ticker"], q, day, k=PER_QUERY):
            prev = found.get(hit.source_id)
            if prev is None or (hit.score or 0) > (prev.get("score") or 0):
                found[hit.source_id] = hit.model_dump(mode="json")
            if q in followups and hit.source_id not in followup_ids:
                followup_ids.append(hit.source_id)
            if best is None or (hit.score or 0) > (best.score or 0):
                best = hit
    detail = f"{len(found)} passages from {len({k.split(':')[1] for k in found})} documents"
    if best is not None:
        st.tools.append("document_reader")
        page_id = ":".join(best.source_id.split(":")[:3]) + ":page"
        found[page_id] = Evidence(
            source_id=page_id, kind="filing", title=best.title.rsplit(", page", 1)[0] + f", full page {best.page}",
            text=read_page(deps.store, best.source_id)[:4000], url=best.url, page=best.page,
            published=best.published, score=best.score, flags=best.flags,
        ).model_dump(mode="json")
        detail += f"; read full page {best.page} of {best.source_id.split(':')[1]}"
    flagged = sum(1 for v in found.values() if v.get("flags"))
    if flagged:
        detail += f"; {flagged} passage(s) flagged as possible prompt injection"
    return {
        "evidence": found,
        "queries_done": [*state.get("queries_done", []), *queries],
        "followup_ids": followup_ids,
        "trace": [st.done(detail)],
    }
