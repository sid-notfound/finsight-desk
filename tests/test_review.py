"""Phase 4: checkpointing, interrupts, review actions and feedback reuse.

Done when a paused run resumes after a restart.
"""

from __future__ import annotations

from datetime import date

from finsight.checkpoint import open_checkpointer
from finsight.deps import build_deps
from finsight.graph import build_graph
from finsight.llm import RateLimitExhausted
from finsight.llm.offline import OfflineLLM
from finsight.runner import is_awaiting_review, resume_run, retry_run, run_state, start_run
from finsight.schemas import Brief, Event, Review
from finsight.store import SqliteStore

from .conftest import ScriptedLLM
from .test_graph import KOTAK, PLAN, good_draft, rbi_chunk

KOTAK_LATER = Event(event_id="KOTAKBANK.NS:2025-01-20:price_move", ticker="KOTAKBANK.NS", date=date(2025, 1, 20), kind="price_move")


def fresh_store(settings, corpus_store):
    """A per-test copy of the indexed corpus (memory tables start empty)."""
    store = SqliteStore(settings.sqlite_path)
    corpus_store._conn.backup(store._conn)
    for t in ("runs", "briefs", "feedback", "events", "llm_cache"):
        store._execute(f"DELETE FROM {t}")
    return store


def test_paused_run_resumes_after_restart(settings, corpus_store):
    store = fresh_store(settings, corpus_store)
    saver = open_checkpointer(settings)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    out = start_run(deps, KOTAK, checkpointer=saver)
    run_id = out["run_id"]
    assert "__interrupt__" in out and out["status"] == "awaiting_review"
    assert store.get_run(run_id)["status"] == "awaiting_review"
    saver.conn.close()
    del deps, saver, out

    # "restart": brand-new store connection, checkpointer and graph over the same files
    store2 = SqliteStore(settings.sqlite_path)
    saver2 = open_checkpointer(settings)
    deps2 = build_deps(settings, store=store2, llm=OfflineLLM())
    graph2 = build_graph(deps2, saver2)
    assert is_awaiting_review(graph2, run_id)
    done = resume_run(deps2, run_id, Review(action="approve", reviewer="sid"), graph=graph2)
    assert done["status"] == "approved"
    assert store2.get_run(run_id)["status"] == "approved"
    finals = store2.list_briefs("KOTAKBANK.NS", status="final")
    assert len(finals) == 1 and finals[0]["reviewer"] == "sid"
    assert not is_awaiting_review(graph2, run_id)


def test_follow_up_resumes_same_run(settings, corpus_store):
    store = fresh_store(settings, corpus_store)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    graph = build_graph(deps, open_checkpointer(settings))
    out = start_run(deps, KOTAK, graph=graph)
    q = "What did the RBI say about the external audit?"
    again = resume_run(deps, out["run_id"], Review(action="follow_up", question=q), graph=graph)
    assert is_awaiting_review(graph, out["run_id"])
    assert again["followups"] == [q] and again["followup_ids"]
    actions = [s["action"] for s in again["trace"]]
    assert "review: follow_up" in actions and actions.count("draft brief") == 2
    assert any("external audit" in c["text"] for c in again["brief"]["what_happened"])
    final = resume_run(deps, out["run_id"], Review(action="approve"), graph=graph)
    assert final["status"] == "approved"


def test_rejection_reason_reused_in_later_run(settings, corpus_store):
    store = fresh_store(settings, corpus_store)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    graph = build_graph(deps, open_checkpointer(settings))
    out = start_run(deps, KOTAK, graph=graph)
    reason = "Always state that the restrictions followed the RBI IT examination for 2022 and 2023."
    resume_run(deps, out["run_id"], Review(action="reject", reason=reason), graph=graph)

    llm = ScriptedLLM({"plan": [PLAN], "write": [good_draft(rbi_chunk(store))] * 3, "critic_review": [{}, {}]})
    later = start_run(build_deps(settings, store=store, llm=llm), KOTAK_LATER, checkpointer=open_checkpointer(settings))
    assert any(reason in c for c in later["corrections"])
    write_prompt = next(u for t, u in llm.calls if t == "write")
    assert "Analyst corrections from earlier reviews" in write_prompt and reason in write_prompt


def test_approved_brief_is_recalled_later(settings, corpus_store):
    store = fresh_store(settings, corpus_store)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    graph = build_graph(deps, open_checkpointer(settings))
    out = start_run(deps, KOTAK, graph=graph)
    resume_run(deps, out["run_id"], Review(action="approve"), graph=graph)
    later = start_run(deps, KOTAK_LATER, graph=graph)
    assert any(k.startswith("MEM:brief:") for k in later["evidence"])
    mem_step = next(s for s in later["trace"] if s["agent"] == "memory_agent")
    assert mem_step["detail"].startswith("1 earlier brief")


def test_edit_is_saved_as_feedback(settings, corpus_store):
    store = fresh_store(settings, corpus_store)
    deps = build_deps(settings, store=store, llm=OfflineLLM())
    graph = build_graph(deps, open_checkpointer(settings))
    out = start_run(deps, KOTAK, graph=graph)
    edited = Brief.model_validate(out["brief"])
    edited.headline = "Kotak fell after RBI barred online onboarding and new credit cards"
    edited.drivers = edited.drivers[:1]
    edited.unknowns.append("Timeline for lifting the restrictions.")
    done = resume_run(deps, out["run_id"], Review(action="edit", edited_brief=edited, reason="tighter headline"), graph=graph)
    assert done["status"] == "approved" and done["brief"]["headline"] == edited.headline
    fb = store.list_feedback("KOTAKBANK.NS")[0]
    assert fb["action"] == "edit" and any(c.startswith("headline") for c in fb["detail"]["changes"])
    assert store.list_briefs("KOTAKBANK.NS", status="final")[0]["brief"]["headline"] == edited.headline


def test_rate_limited_run_is_saved_and_resumes(settings, corpus_store):
    store = fresh_store(settings, corpus_store)
    llm = ScriptedLLM({"plan": [RateLimitExhausted("all models rate limited"), PLAN],
                       "write": [good_draft(rbi_chunk(store))], "critic_review": [{}]})
    deps = build_deps(settings, store=store, llm=llm)
    graph = build_graph(deps, open_checkpointer(settings))
    out = start_run(deps, KOTAK, graph=graph)
    assert out["status"] == "rate_limited"
    assert store.get_run(out["run_id"])["status"] == "rate_limited"
    assert run_state(graph, out["run_id"])["market"] is not None
    resumed = retry_run(deps, out["run_id"], graph=graph)
    assert resumed["status"] == "awaiting_review"
    assert [s["agent"] for s in resumed["trace"]].count("market_analyst") == 1
