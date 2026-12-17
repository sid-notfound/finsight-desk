"""When a brief is flagged urgent for the human reviewer."""

from __future__ import annotations

from ..schemas import Brief, MarketReport


def is_explained(brief: Brief, market: MarketReport) -> bool:
    """True if at least one supported driver cites a filing/memory item, or data showing a market/sector move."""
    broad = market.classification in ("market-wide", "sector-wide")
    for d in brief.drivers:
        if d.claim.status != "supported":
            continue
        ids = d.claim.source_ids
        if any(s.startswith(("FIL:", "MEM:")) for s in ids):
            return True
        if broad and any(s.startswith(("IDX:", "SEC:")) for s in ids):
            return True
    return False


def urgency(brief: Brief, market: MarketReport, threshold_pct: float, *, critic_rejected: bool = False,
            escalations: list[str] | None = None) -> list[str]:
    reasons = []
    if abs(market.return_pct) > threshold_pct:
        reasons.append(f"Price move of {market.return_pct:+.2f}% exceeds the {threshold_pct:.1f}% threshold.")
    if critic_rejected:
        reasons.append("Critic still rejects the draft after the maximum number of revisions.")
    if brief.contradictions:
        reasons.append("Sources contradict each other or the price move.")
    if not is_explained(brief, market):
        reasons.append("No source explains the move.")
    for e in escalations or []:
        reasons.append(e)
    return reasons
