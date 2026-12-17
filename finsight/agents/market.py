"""Market analyst: explains the price and volume move against index and sector. Python only, no model call."""

from __future__ import annotations

from datetime import date

from ..deps import Deps
from ..tools.prices import market_report
from ..trace import StepTimer
from .common import DeskState


def market_analyst(state: DeskState, deps: Deps) -> dict:
    st = StepTimer("market_analyst", "explain price and volume move",
                   ["price_fetch", "return_calc", "volume_ratio_calc", "volatility_calc", "benchmark_compare"])
    ev = state["event"]
    rep = market_report(deps.watchlist.get(ev["ticker"]), date.fromisoformat(ev["date"]), deps.book, deps.watchlist)
    vr = f", volume {rep.volume_ratio:.1f}x" if rep.volume_ratio else ""
    return {
        "market": rep.model_dump(mode="json"),
        "evidence": {e.source_id: e.model_dump(mode="json") for e in rep.evidence},
        "trace": [st.done(f"return {rep.return_pct:+.2f}% vs index {rep.index_return_pct:+.2f}%{vr}; {rep.classification}")],
    }
