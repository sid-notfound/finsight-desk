"""Reusable Streamlit rendering helpers."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

KIND_LABEL = {"PX": "price", "IDX": "index", "SEC": "sector", "STAT": "stats", "FIL": "filing", "MEM": "memory"}
STATUS_ICON = {"awaiting_review": "🟡", "approved": "🟢", "rejected": "🔴", "running": "⚪", "rate_limited": "🟠",
               "error": "⛔", "replay": "📼"}
AGENT_COLOR = {"supervisor": "#1f4e79", "market_analyst": "#2e7d32", "filings_analyst": "#6a1b9a",
               "memory_agent": "#ef6c00", "writer": "#00838f", "critic": "#c62828", "human": "#424242",
               "single_agent": "#555555"}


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
    badge = "" if status == "supported" else " :orange[**unverified**]"
    st.markdown(f"{prefix}{claim['text']}{badge}")
    if claim.get("note") and status != "supported":
        st.caption(claim["note"])
    ids = claim.get("source_ids", [])
    if ids:
        cols = st.columns(min(len(ids), 4))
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
    def fmt(key: str, pattern: str) -> str:
        return pattern.format(market[key]) if market.get(key) is not None else "n/a"

    top, bottom = st.columns(3), st.columns(3)
    top[0].metric("Return", fmt("return_pct", "{:+.2f}%"))
    top[1].metric("vs Nifty 50", fmt("excess_vs_index_pct", "{:+.2f} pp"))
    top[2].metric("vs sector", fmt("excess_vs_sector_pct", "{:+.2f} pp"))
    bottom[0].metric("Volume vs 20d avg", fmt("volume_ratio", "{:.1f}x"))
    bottom[1].metric("Move z-score", fmt("move_zscore", "{:+.1f}"))
    bottom[2].metric("20d volatility", fmt("volatility_20d_pct", "{:.2f}%"))
    st.caption(f"Move classification: **{market['classification']}** (computed in Python)")


# ---- editing --------------------------------------------------------------------------

_LINE = re.compile(r"^\s*(?:\[(high|medium|low)\]\s*)?(.*?)\s*(?:\[([^\]]*)\])?\s*$")


def claims_to_lines(claims: list[dict], with_conf: bool = False) -> str:
    out = []
    for c in claims:
        claim = c["claim"] if with_conf else c
        conf = f"[{c.get('confidence', 'medium')}] " if with_conf else ""
        out.append(f"{conf}{claim['text']} [{', '.join(claim.get('source_ids', []))}]")
    return "\n".join(out)


def lines_to_claims(text: str, with_conf: bool = False) -> list[dict]:
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _LINE.match(line)
        conf, body, ids = m.group(1), m.group(2), m.group(3)
        claim = {"text": body.strip(), "source_ids": [s.strip() for s in (ids or "").split(",") if s.strip()]}
        out.append({"claim": claim, "confidence": conf or "medium"} if with_conf else claim)
    return out


# ---- trace ------------------------------------------------------------------------------

def trace_frame(trace: list[dict]) -> pd.DataFrame:
    rows = [{"#": i + 1, "agent": s["agent"], "action": s["action"], "tools": ", ".join(s.get("tools", [])),
             "ms": s.get("duration_ms", 0), "model": s.get("model") or "", "model calls": s.get("model_calls", 0),
             "cache hits": s.get("cache_hits", 0), "cost $": s.get("cost_usd", 0.0), "detail": s.get("detail", "")}
            for i, s in enumerate(trace)]
    return pd.DataFrame(rows)


def trace_dot(trace: list[dict]) -> str:
    agents = list(dict.fromkeys(s["agent"] for s in trace))
    lines = ["digraph G {", 'rankdir=LR; size="11,3.5"; nodesep=0.25; ranksep=0.6;',
             'node [shape=box style="rounded,filled" fontcolor=white fontname=Helvetica fontsize=11 height=0.35];',
             'edge [fontname=Helvetica fontsize=10 color="#888888"];']
    for a in agents:
        lines.append(f'"{a}" [fillcolor="{AGENT_COLOR.get(a, "#607d8b")}"];')
    edges: dict[tuple[str, str], list[str]] = {}
    for i in range(1, len(trace)):
        a, b = trace[i - 1]["agent"], trace[i]["agent"]
        if a != b:
            edges.setdefault((a, b), []).append(str(i + 1))
    for (a, b), labels in edges.items():
        lab = ",".join(labels[:6]) + ("…" if len(labels) > 6 else "")
        lines.append(f'"{a}" -> "{b}" [label="{lab}"];')
    lines.append("}")
    return "\n".join(lines)
