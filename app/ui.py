"""Reusable Streamlit rendering helpers."""

from __future__ import annotations

import streamlit as st

KIND_LABEL = {"PX": "price", "IDX": "index", "SEC": "sector", "STAT": "stats", "FIL": "filing", "MEM": "memory"}


def short_id(source_id: str) -> str:
    parts = source_id.split(":")
    kind = KIND_LABEL.get(parts[0], parts[0].lower())
    if parts[0] == "FIL" and len(parts) >= 3:
        return f"{kind} · {parts[1]} {parts[2]}"
    if parts[0] == "MEM":
        return f"{kind} · {parts[-1]}"
    return f"{kind} · {parts[1] if len(parts) > 1 else ''}"


def citation(source_id: str, evidence: dict, key: str) -> None:
    ev = evidence.get(source_id)
    with st.popover(short_id(source_id), key=key):
        if ev is None:
            st.error(f"Unknown source `{source_id}`")
            return
        st.caption(f"`{source_id}`")
        st.markdown(f"**{ev.get('title', '')}**")
        meta = []
        if ev.get("published"):
            meta.append(f"published {ev['published']}")
        if ev.get("page"):
            meta.append(f"page {ev['page']}")
        if ev.get("flags"):
            meta.append("⚠ flagged: " + ", ".join(ev["flags"]))
        if meta:
            st.caption(" · ".join(meta))
        st.text(ev.get("text", "")[:3000])
        if ev.get("url"):
            st.markdown(f"[Open source document]({ev['url']})")


def claim_row(claim: dict, evidence: dict, key: str, prefix: str = "") -> None:
    status = claim.get("status", "supported")
    badge = "" if status == "supported" else " :orange[unverified]"
    st.markdown(f"{prefix}{claim['text']}{badge}")
    if claim.get("note") and status != "supported":
        st.caption(claim["note"])
    ids = claim.get("source_ids", [])
    if ids:
        cols = st.columns(min(len(ids), 4) or 1)
        for i, sid in enumerate(ids):
            with cols[i % len(cols)]:
                citation(sid, evidence, f"{key}-{i}")


def render_brief(brief: dict, evidence: dict, key: str = "brief") -> None:
    st.subheader(brief["headline"])
    st.caption(brief.get("disclaimer", ""))
    if brief.get("what_happened"):
        st.markdown("#### What happened")
        for i, c in enumerate(brief["what_happened"]):
            claim_row(c, evidence, f"{key}-w{i}")
    st.markdown("#### Likely drivers")
    if not brief.get("drivers"):
        st.info("No driver could be supported by the evidence.")
    for i, d in enumerate(brief.get("drivers", [])):
        claim_row(d["claim"], evidence, f"{key}-d{i}", prefix=f"**[{d.get('confidence', 'medium')}]** ")
    if brief.get("risks"):
        st.markdown("#### Risks")
        for i, c in enumerate(brief["risks"]):
            claim_row(c, evidence, f"{key}-r{i}")
    if brief.get("unknowns"):
        st.markdown("#### Still unknown")
        for u in brief["unknowns"]:
            st.markdown(f"- {u}")
    if brief.get("contradictions"):
        st.markdown("#### Contradictions")
        for c in brief["contradictions"]:
            st.warning(c)


def market_metrics(market: dict) -> None:
    cols = st.columns(5)
    cols[0].metric("Return", f"{market['return_pct']:+.2f}%")
    cols[1].metric("vs index", f"{market['excess_vs_index_pct']:+.2f} pp" if market.get("excess_vs_index_pct") is not None else "n/a")
    cols[2].metric("vs sector", f"{market['excess_vs_sector_pct']:+.2f} pp" if market.get("excess_vs_sector_pct") is not None else "n/a")
    cols[3].metric("Volume", f"{market['volume_ratio']:.1f}x" if market.get("volume_ratio") else "n/a")
    cols[4].metric("Z-score", f"{market['move_zscore']:+.1f}" if market.get("move_zscore") is not None else "n/a")
    st.caption(f"Move classification: **{market['classification']}** (computed in Python)")
