"""FinSight Desk - Streamlit app.

Screens: watchlist, review queue (urgent first), brief view with clickable
citations and review actions, and the run trace. The app calls the LangGraph
graph directly; paused runs live in the checkpointer and survive restarts.
"""

from __future__ import annotations

import os
from datetime import date

import streamlit as st

try:
    for _k in ("DATABASE_URL", "FINSIGHT_MODELS", "FINSIGHT_EMBEDDER", "FINSIGHT_URGENT_MOVE_PCT"):
        if _k in st.secrets and not os.environ.get(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # no secrets file locally
    pass

from app.ui import (STATUS_ICON, claims_to_lines, lines_to_claims, market_metrics, render_brief,  # noqa: E402
                    trace_dot, trace_frame)
from finsight.agents.baseline import run_baseline  # noqa: E402
from finsight.bootstrap import ensure_corpus, ensure_replays  # noqa: E402
from finsight.checkpoint import open_checkpointer  # noqa: E402
from finsight.config import get_settings, load_watchlist  # noqa: E402
from finsight.deps import build_deps  # noqa: E402
from finsight.embeddings import get_embedder  # noqa: E402
from finsight.graph import build_graph  # noqa: E402
from finsight.replay import load_replay_events  # noqa: E402
from finsight.runner import is_awaiting_review, resume_run, retry_run, start_run  # noqa: E402
from finsight.schemas import Brief, Event, Review  # noqa: E402
from finsight.store import open_store  # noqa: E402

st.set_page_config(page_title="FinSight Desk", page_icon="📈", layout="wide")
PAGES = ["Watchlist", "Review queue", "Brief", "Run trace"]


@st.cache_resource(show_spinner="Opening database, indexing filings and loading saved replays...")
def shared():
    settings = get_settings()
    store = open_store(settings)
    ensure_corpus(store, get_embedder(settings.embedder))
    ensure_replays(store)
    return settings, store, open_checkpointer(settings)


settings, store, saver = shared()
watchlist = load_watchlist()
ss = st.session_state
ss.setdefault("page", "Review queue")
ss.setdefault("run_id", None)


def session_graph():
    """Deps for this browser session: the visitor's own key (if any) never leaves session state."""
    deps = build_deps(settings, api_key=ss.get("api_key") or None, store=store)
    return deps, build_graph(deps, saver)


def open_run(run_id: str, page: str = "Brief") -> None:
    ss.run_id = run_id
    ss.goto = page


def run_event(event: Event, baseline: bool = False) -> None:
    deps, graph = session_graph()
    try:
        with st.spinner("Agents at work..."):
            run_id = run_baseline(deps, event).run_id if baseline else start_run(deps, event, graph=graph)["run_id"]
    except ValueError as err:
        st.error(f"No trading data for that date: {err}")
        return
    open_run(run_id)
    st.rerun()


def run_label(r: dict) -> str:
    head = ((r.get("brief") or {}).get("brief") or {}).get("headline") or r["event_id"]
    return f"{STATUS_ICON.get(r['status'], '')} {'🔥 ' if r['urgent'] else ''}{r['ticker']} {r['day']} · {r['mode']} · {head[:70]}"


# ---- sidebar ----------------------------------------------------------------------------
if ss.get("goto"):
    ss.page = ss.pop("goto")

with st.sidebar:
    st.title("📈 FinSight Desk")
    st.caption("Multi-agent research desk for an NSE watchlist. Research only: no trades, no buy or sell advice.")
    st.radio("Screen", PAGES, key="page")
    pending = store.list_runs(status="awaiting_review")
    c1, c2 = st.columns(2)
    c1.metric("Awaiting review", len(pending))
    c2.metric("Urgent", sum(r["urgent"] for r in pending))
    st.divider()
    key = st.text_input("Your OpenRouter key (optional)", type="password",
                        help="Used only for live analyses you start. Kept in this browser session; never stored or logged.")
    ss.api_key = key.strip()
    mode = "OpenRouter (free models)" if ss.api_key else "Offline extractive (no key)"
    st.caption(f"Model mode: **{mode}**  \nDatabase: **{store.dialect}** · Embeddings: **{settings.embedder}**  \n"
               f"Budget: {settings.max_model_calls} model calls/run · urgent above {settings.urgent_move_pct:.0f}%")


# ---- screens ----------------------------------------------------------------------------
def watchlist_page() -> None:
    st.header("Watchlist")
    runs = store.list_runs(limit=500)
    latest = {}
    for r in sorted(runs, key=lambda r: r["day"]):
        latest[r["ticker"]] = r
    rows = []
    for c in watchlist.companies:
        r = latest.get(c.ticker)
        mk = ((r or {}).get("brief") or {}).get("market") or {}
        rows.append({"Company": c.name, "Ticker": c.ticker, "Sector": c.sector,
                     "Latest event": r["day"] if r else "", "Move": f"{mk['return_pct']:+.2f}%" if mk else "",
                     "Run status": f"{STATUS_ICON.get(r['status'], '')} {r['status']}" if r else "—"})
    st.dataframe(rows, hide_index=True, use_container_width=True)

    st.subheader("Investigate an event")
    with st.form("new_run"):
        c1, c2, c3 = st.columns([2, 1, 1])
        company = c1.selectbox("Company", watchlist.companies, format_func=lambda c: f"{c.name} ({c.ticker})")
        day = c2.date_input("Event date", value=date(2024, 4, 25), min_value=date(2022, 11, 15))
        system = c3.radio("System", ["Multi-agent", "Single-agent baseline"])
        go = st.form_submit_button("Run analysis", type="primary")
    if go:
        event = Event(event_id=Event.make_id(company.ticker, day, "price_move"), ticker=company.ticker, date=day, kind="price_move")
        run_event(event, baseline=system != "Multi-agent")

    st.subheader("Replay a historical event")
    st.caption("Reruns a saved event from the committed price and filing snapshots: no live data needed.")
    with st.form("replay"):
        events = load_replay_events()
        pick = st.selectbox("Event", events, format_func=lambda e: f"{e.ticker} {e.date} · {e.note}")
        if st.form_submit_button("Replay with the multi-agent desk"):
            run_event(pick)

    st.subheader("Recent events")
    events = store.list_events(limit=50)
    if not events:
        st.caption("No events yet. The scheduled detector adds them; replays are listed in the review queue.")
    for e in events[:20]:
        mv = f"{e['move_pct']:+.2f}%" if e.get("move_pct") is not None else ""
        st.markdown(f"- **{e['ticker']}** {e['date']} · {e['kind']} {mv} · _{e['origin']}_ {e.get('note', '')}")


def queue_page() -> None:
    st.header("Review queue")
    pending = store.list_runs(status="awaiting_review")
    if not pending:
        st.success("Nothing waiting for review.")
    for r in pending:
        brief = (r.get("brief") or {}).get("brief") or {}
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"{'🔥 **URGENT** · ' if r['urgent'] else ''}**{r['ticker']}** · {r['day']} · {r['mode']}")
            c1.markdown(brief.get("headline", r["event_id"]))
            for reason in r["urgent_reasons"]:
                c1.caption(f"⚠ {reason}")
            c2.button("Open", key=f"open-{r['run_id']}", on_click=open_run, args=(r["run_id"],))

    for status, title in (("rate_limited", "Paused on rate limits"), ("approved", "Approved"),
                          ("rejected", "Rejected"), ("replay", "Saved replays")):
        rows = store.list_runs(status=status)
        if rows:
            with st.expander(f"{title} ({len(rows)})", expanded=status == "replay" and not pending):
                for r in rows:
                    st.button(run_label(r), key=f"o-{status}-{r['run_id']}", on_click=open_run, args=(r["run_id"],))


def pick_run() -> dict | None:
    runs = store.list_runs(limit=300)
    if not runs:
        st.info("No runs yet. Start one from the Watchlist screen.")
        return None
    ids = [r["run_id"] for r in runs]
    if ss.run_id not in ids:
        ss.run_id = ids[0]
    labels = {r["run_id"]: run_label(r) for r in runs}
    ss.run_id = st.selectbox("Run", ids, index=ids.index(ss.run_id), format_func=labels.get)
    return store.get_run(ss.run_id)


def review_actions(run: dict, brief: dict) -> None:
    deps, graph = session_graph()
    if not is_awaiting_review(graph, run["run_id"]):
        st.caption("This run has no paused checkpoint in this database, so it cannot be resumed here.")
        return
    st.markdown("### Review")
    approve, edit, reject, follow = st.tabs(["✅ Approve", "✏️ Edit", "❌ Reject", "❓ Follow-up"])
    reviewer = "analyst"

    def submit(review: Review, label: str) -> None:
        with st.spinner(label):
            resume_run(deps, run["run_id"], review, graph=graph)
        st.rerun()

    with approve:
        st.write("Save this brief as final. It becomes memory for future runs on this company.")
        if st.button("Approve brief", type="primary"):
            submit(Review(action="approve", reviewer=reviewer), "Saving...")
    with edit:
        with st.form("edit"):
            st.caption("One claim per line: `text [SOURCE_ID, ...]`. Drivers start with `[high|medium|low]`.")
            headline = st.text_input("Headline", brief["headline"])
            what = st.text_area("What happened", claims_to_lines(brief.get("what_happened", [])), height=120)
            drivers = st.text_area("Drivers", claims_to_lines(brief.get("drivers", []), with_conf=True), height=150)
            risks = st.text_area("Risks", claims_to_lines(brief.get("risks", [])), height=100)
            unknowns = st.text_area("Still unknown", "\n".join(brief.get("unknowns", [])), height=80)
            reason = st.text_input("What was wrong? (saved and shown to future runs)")
            if st.form_submit_button("Save edit and approve", type="primary"):
                edited = Brief(event_id=brief["event_id"], ticker=brief["ticker"], headline=headline,
                               what_happened=lines_to_claims(what), drivers=lines_to_claims(drivers, with_conf=True),
                               risks=lines_to_claims(risks), unknowns=[u for u in unknowns.splitlines() if u.strip()],
                               contradictions=brief.get("contradictions", []))
                submit(Review(action="edit", edited_brief=edited, reason=reason, reviewer=reviewer), "Saving edit...")
    with reject:
        with st.form("reject"):
            reason = st.text_area("Reason (saved and shown to future runs for this company)")
            if st.form_submit_button("Reject brief"):
                submit(Review(action="reject", reason=reason or "rejected", reviewer=reviewer), "Saving...")
    with follow:
        with st.form("follow"):
            q = st.text_input("Question for the desk", placeholder="e.g. What did the filing say about guidance?")
            st.caption("Resumes the same run: the supervisor searches again, the writer revises, the critic re-checks.")
            if st.form_submit_button("Ask") and q.strip():
                submit(Review(action="follow_up", question=q.strip(), reviewer=reviewer), "Investigating follow-up...")


def brief_page() -> None:
    st.header("Brief")
    run = pick_run()
    if not run:
        return
    bundle = run.get("brief") or {}
    brief, market, evidence = bundle.get("brief"), bundle.get("market"), bundle.get("evidence") or {}
    st.caption(f"Run `{run['run_id']}` · {run['mode']} · status **{run['status']}** · {run['model_calls']} model call(s) · "
               f"model `{run.get('model') or 'n/a'}`")
    if run["status"] == "rate_limited":
        st.warning("Paused: every model was rate limited. It resumes from its last completed step.")
        if st.button("Resume run"):
            deps, graph = session_graph()
            with st.spinner("Resuming..."):
                retry_run(deps, run["run_id"], graph=graph)
            st.rerun()
    if market:
        market_metrics(market)
    for r in run["urgent_reasons"]:
        st.error(f"🔥 {r}")
    if not brief:
        st.info("This run has not produced a brief yet.")
        return
    render_brief(brief, evidence, key=run["run_id"])
    review = bundle.get("review")
    if review and review.get("action") in ("edit", "reject") and review.get("reason"):
        st.info(f"Analyst note: {review['reason']}")
    if run["status"] == "replay":
        st.info("Saved replay of a historical event. Rerun it to review it yourself "
                "(offline, or with your own OpenRouter key from the sidebar).")
        if st.button("Rerun this event"):
            run_event(Event.model_validate(store.get_event(run["event_id"]) or {
                "event_id": run["event_id"], "ticker": run["ticker"], "date": run["day"], "kind": "price_move"}))
    elif run["mode"] == "multi" and run["status"] == "awaiting_review":
        review_actions(run, brief)
    elif run["mode"] == "baseline":
        st.caption("Single-agent baseline runs are kept for comparison and are not reviewed.")


def trace_page() -> None:
    st.header("Run trace")
    run = pick_run()
    if not run:
        return
    trace = run.get("trace") or []
    if not trace:
        st.info("No trace recorded.")
        return
    cols = st.columns(5)
    cols[0].metric("Steps", len(trace))
    cols[1].metric("Agents", len({s["agent"] for s in trace}))
    cols[2].metric("Model calls", sum(s.get("model_calls", 0) for s in trace))
    cols[3].metric("Cost", f"${sum(s.get('cost_usd', 0) for s in trace):.3f}")
    cols[4].metric("Agent time", f"{sum(s.get('duration_ms', 0) for s in trace) / 1000:.1f}s")
    st.graphviz_chart(trace_dot(trace), use_container_width=True)
    st.dataframe(trace_frame(trace), hide_index=True, use_container_width=True)
    critic = run.get("critic")
    if critic and critic.get("issues"):
        with st.expander(f"Last critic report: {critic['verdict']} ({len(critic['issues'])} issue(s))"):
            for i in critic["issues"]:
                st.markdown(f"- **{i['problem']}**: {i['claim_text'][:200]}  \n  _{i['detail']}_")


{"Watchlist": watchlist_page, "Review queue": queue_page, "Brief": brief_page, "Run trace": trace_page}[ss.page]()
