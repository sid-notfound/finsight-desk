"""FinSight Desk - Streamlit app (single-agent baseline)."""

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

from app.ui import market_metrics, render_brief  # noqa: E402
from finsight.agents.baseline import run_baseline  # noqa: E402
from finsight.bootstrap import ensure_corpus  # noqa: E402
from finsight.config import get_settings, load_watchlist  # noqa: E402
from finsight.embeddings import get_embedder  # noqa: E402
from finsight.schemas import Event  # noqa: E402
from finsight.store import open_store  # noqa: E402

st.set_page_config(page_title="FinSight Desk", page_icon="📈", layout="wide")


@st.cache_resource(show_spinner="Opening database and indexing filings...")
def shared_store():
    settings = get_settings()
    store = open_store(settings)
    ensure_corpus(store, get_embedder(settings.embedder))
    return store


settings = get_settings()
store = shared_store()
watchlist = load_watchlist()

with st.sidebar:
    st.title("FinSight Desk")
    st.caption("Multi-agent research desk for an NSE watchlist. Research only: no trades, no advice.")
    key = st.text_input("Your OpenRouter key (optional)", type="password",
                        help="Kept in this browser session only; never stored or logged.")
    st.session_state["api_key"] = key.strip()
    st.caption(f"Model mode: **{'OpenRouter' if key.strip() else 'offline extractive'}**  \n"
               f"Database: **{store.dialect}** · Embeddings: **{settings.embedder}**")

st.header("Single-agent brief")
c1, c2 = st.columns(2)
company = c1.selectbox("Company", watchlist.companies, format_func=lambda c: f"{c.name} ({c.ticker})")
day = c2.date_input("Event date", value=date(2023, 4, 17))
if st.button("Run analysis", type="primary"):
    from finsight.deps import build_deps

    deps = build_deps(settings, api_key=st.session_state.get("api_key") or None, store=store)
    event = Event(event_id=Event.make_id(company.ticker, day, "price_move"), ticker=company.ticker, date=day, kind="price_move")
    try:
        with st.spinner("Running..."):
            res = run_baseline(deps, event)
    except ValueError as err:
        st.error(f"No price data for that date: {err}")
    else:
        market_metrics(res.market.model_dump(mode="json"))
        if res.urgent_reasons:
            st.error("Urgent: " + " ".join(res.urgent_reasons))
        render_brief(res.brief.model_dump(mode="json"), {k: v.model_dump(mode="json") for k, v in res.evidence.items()})
