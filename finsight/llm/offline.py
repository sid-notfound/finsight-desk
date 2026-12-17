"""Offline extractive model: a deterministic stand-in for the LLM.

It lets the whole pipeline (app, replay, tests, CI, evaluation without a key)
run with zero API calls. It never paraphrases filings: driver and risk claims
are verbatim sentences from cited passages, and the only composed sentences
are templates filled with numbers formatted by Python. It therefore cannot
invent facts, but it also cannot reason across sources the way a model can.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from pydantic import BaseModel

from ..schemas import BriefDraft, Claim, CriticLLMReview, Driver, InvestigationPlan
from .base import Budget, CallMeta, T

FRESH_DAYS = 7
SALIENT = [
    "guidance", "revised", "outlook", "margin", "decline", "declined", "growth", "profit", "revenue", "deposits",
    "casa", "directed", "cease", "desist", "stop", "restriction", "deficienc", "non-compliance", "concerns",
    "charged", "bribery", "fraud", "manipulation", "allegations", "large deal", "highest", "record", "lower sales",
    "impairment", "provision", "downside", "debt", "sequential", "net interest", "onboarding", "gold loan",
    "credit card", "wallet", "deposits or credit",
]
NEGATIVE = ["decline", "declined", "lower", "down", "weak", "cease", "desist", "stop ", "restriction", "deficienc",
            "non-compliance", "concerns", "charged", "bribery", "fraud", "manipulation", "impairment", "downside",
            "erosion", "pressure", "offset", "failure", "violation", "precarious", "no further", "non-adherence",
            "penalt", "barred", "prohibit"]
POSITIVE = ["strong", "highest", "record", "robust", "improved", "expansion", "wins", "momentum", "resilient",
            "broad-based", "up:"]
RISK_WORDS = ["risk", "concern", "deficienc", "non-compliance", "uncertain", "restriction", "pressure", "downside",
              "erosion", "debt", "liquidity", "penalt", "reviewed upon", "terminated"]
BOILERPLATE = re.compile(r"(e-?mail|tel\s*:|fax|cin\s*:|www\.|safe harbor|forward-looking|dial-in|scrip code|"
                         r"dear sir|investor relations|media relations|@|risks that could affect|is being conducted by|"
                         r"will be led by|under the supervision|vice president|head of [a-z ]+, [a-z]|"
                         r"convenience translation|all amounts in|pursuant to regulation \d+|scrutini[sz]er|"
                         r"e-voting|voting results)", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(])")
_STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with".split())


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9%.-]*", text.lower()) if w not in _STOP and len(w) > 2}


def _is_table_row(s: str) -> bool:
    """Financial-statement rows ("Gross Profit 573 49,052 493") quote cleanly but explain nothing."""
    words = s.split()
    alpha = sum(1 for w in words if re.search(r"[A-Za-z]{3,}", w))
    return alpha < 5 or alpha / len(words) < 0.5


def _sentences(text: str) -> list[str]:
    out = []
    for para in text.split("\n"):
        for s in _SENT.split(para):
            s = s.strip(" ·•-|")
            if (45 <= len(s) <= 420 and s.count(" | ") < 2 and not BOILERPLATE.search(s)
                    and not _is_table_row(s)):
                out.append(s)
    return out


def _hits(text: str, words: list[str]) -> int:
    low = text.lower()
    return sum(1 for w in words if w in low)


def _tone(text: str) -> int:
    return _hits(text, POSITIVE) - _hits(text, NEGATIVE)


def _fmt_date(d: Any) -> str:
    return d if isinstance(d, str) else d.isoformat()


class OfflineLLM:
    name = "offline-extractive"
    supports_review = False

    def structured(self, *, task: str, system: str, user: str, schema: type[T], budget: Budget,
                   context: dict | None = None) -> tuple[T, CallMeta]:
        budget.charge()
        ctx = context or {}
        if task == "plan":
            out: BaseModel = self._plan(ctx)
        elif task in ("write", "baseline_write"):
            out = self._write(ctx)
        elif task == "critic_review":
            out = CriticLLMReview()
        else:
            raise ValueError(f"offline model has no handler for task {task!r}")
        return schema.model_validate(out.model_dump()), CallMeta(model=self.name, calls=1)

    # ---- supervisor plan ----------------------------------------------------------
    def _plan(self, ctx: dict) -> InvestigationPlan:
        event, market = ctx["event"], ctx["market"]
        day = date.fromisoformat(_fmt_date(event["date"]))
        fresh = [d for d in ctx.get("documents", [])
                 if 0 <= (day - date.fromisoformat(_fmt_date(d["published"]))).days <= FRESH_DAYS]
        ret = market["return_pct"]
        queries = []
        for d in fresh[:2]:
            title = d["title"].lower()
            if "results" in title or "press release" in title and "rbi" not in title:
                queries.append(f"{d['title']} revenue profit margin guidance growth decline")
            else:
                queries.append(f"{d['title']} directed restrictions concerns charged allegations")
        queries.append("reasons for decline: guidance cut, weak results, regulatory action, allegations" if ret < 0
                       else "drivers of rise: strong results, guidance raised, large deal wins, restrictions lifted")
        if ctx.get("followup"):
            queries.insert(0, ctx["followup"])
        hyps = []
        if market["classification"] in ("market-wide", "sector-wide"):
            hyps.append(f"The move is largely {market['classification']} rather than company-specific.")
        if fresh:
            hyps.append("A filing published just before the move explains it.")
        else:
            hyps.append("No fresh filing in the corpus; the cause may be absent from available sources.")
        return InvestigationPlan(hypotheses=hyps, filing_queries=queries[:4], use_memory=True,
                                 rationale=f"{len(fresh)} fresh document(s); move classified {market['classification']}.")

    # ---- writer --------------------------------------------------------------------
    def _write(self, ctx: dict) -> BriefDraft:
        event, market, company = ctx["event"], ctx["market"], ctx["company"]
        day = date.fromisoformat(_fmt_date(event["date"]))
        ret = market["return_pct"]
        verb = "fell" if ret < 0 else "rose"
        evidence = ctx.get("evidence", [])
        banned = {i["claim_text"] for i in ctx.get("critic_issues", [])}
        px = f"PX:{company['ticker']}:{day.isoformat()}"
        stat = f"STAT:{company['ticker']}:{day.isoformat()}"
        idx = next((e["source_id"] for e in evidence if e["source_id"].startswith("IDX:")), None)
        sec = next((e["source_id"] for e in evidence if e["source_id"].startswith("SEC:")), None)

        vr = market.get("volume_ratio")
        what = [Claim(text=(f"{company['name']} {verb} {abs(ret):.2f}% on {day.isoformat()}, closing at Rs "
                            f"{market['close']:,.2f} against a previous close of Rs {market['prev_close']:,.2f}"
                            + (f", on volume {vr:.2f}x its 20-day average." if vr else ".")),
                      source_ids=[px])]
        if market.get("index_return_pct") is not None:
            parts = [f"the {ctx.get('index_name', 'index')} returned {market['index_return_pct']:+.2f}%"]
            has_sector = market.get("sector_return_pct") is not None
            if has_sector:
                parts.append(f"the {company['sector_index_name']} returned {market['sector_return_pct']:+.2f}%")
            ids = [i for i in (idx, sec if has_sector else None, stat) if i]
            what.append(Claim(text=f"On the same day {' and '.join(parts)}; the move is classified as {market['classification']}.",
                              source_ids=ids))

        q_terms = set().union(*(_terms(q) for q in ctx.get("queries", []))) if ctx.get("queries") else set()
        candidates = []
        for e in evidence:
            if e["kind"] != "filing" or "possible_prompt_injection" in e.get("flags", []):
                continue
            age = (day - date.fromisoformat(_fmt_date(e["published"]))).days
            if age < 0 or age > FRESH_DAYS:
                continue
            for s in _sentences(e["text"]):
                if s in banned:
                    continue
                score = (2.0 * len(q_terms & _terms(s)) / max(1, len(q_terms)) + min(3, _hits(s, SALIENT))
                         + (0.5 if re.search(r"\d", s) else 0) + (e.get("score") or 0))
                candidates.append((score, age, s, e))
        candidates.sort(key=lambda c: -c[0])

        drivers: list[Driver] = []
        used_chunks: set[str] = set()
        used_text: set[str] = set()
        for score, age, s, e in candidates:
            if len(drivers) >= 3:
                break
            if e["source_id"] in used_chunks or s in used_text or _hits(s, SALIENT) == 0:
                continue
            used_chunks.add(e["source_id"])
            used_text.add(s)
            drivers.append(Driver(claim=Claim(text=s, source_ids=[e["source_id"]]),
                                  confidence="high" if age <= 2 and score >= 3 else "medium"))
        if market["classification"] in ("market-wide", "sector-wide") and idx:
            bench = ctx.get("index_name", "index") if market["classification"] == "market-wide" else company["sector_index_name"]
            br = market["index_return_pct"] if market["classification"] == "market-wide" else market["sector_return_pct"]
            drivers.insert(0, Driver(claim=Claim(
                text=f"The move was {market['classification']}: the {bench} returned {br:+.2f}% the same day.",
                source_ids=[idx if market["classification"] == "market-wide" else (sec or idx), stat]), confidence="medium"))

        risks: list[Claim] = []
        for score, age, s, e in candidates:
            if len(risks) >= 2:
                break
            if s not in used_text and _hits(s, RISK_WORDS):
                used_text.add(s)
                risks.append(Claim(text=s, source_ids=[e["source_id"]]))
        for m in ctx.get("memory", [])[:2]:
            if m["source_id"].startswith("MEM:brief") and m.get("text"):
                risks.append(Claim(text=f"Earlier brief on record: {m['text'][:300]}", source_ids=[m["source_id"]]))

        for f in ctx.get("followup_evidence", [])[:1]:
            sents = _sentences(f["text"])
            if sents:
                what.append(Claim(text=sents[0], source_ids=[f["source_id"]]))

        unknowns, contradictions = [], []
        filing_drivers = [d for d in drivers if any(s.startswith("FIL:") for s in d.claim.source_ids)]
        if not filing_drivers:
            unknowns.append(f"No filing in the corpus published on or within {FRESH_DAYS} days before "
                            f"{day.isoformat()} explains the move.")
        tone = sum(_tone(d.claim.text) for d in filing_drivers)
        if filing_drivers and ret <= -3 and tone > 0:
            contradictions.append(f"The cited filing reads positive, but the stock fell {abs(ret):.2f}%.")
        if filing_drivers and ret >= 3 and tone < 0:
            contradictions.append(f"The cited filing reads negative, but the stock rose {abs(ret):.2f}%.")
        if filing_drivers and abs(ret) < 3 and tone < -1:
            contradictions.append(f"The cited filing reads clearly negative, yet the stock moved only {ret:+.2f}%.")
        for c in ctx.get("corrections", [])[:3]:
            unknowns.append(f"Analyst correction on file: {c}")
        unknowns.append("Analyst commentary, fund flows and news coverage are not in the corpus.")

        top = filing_drivers[0].claim.text if filing_drivers else ""
        short = (top[:110].rsplit(" ", 1)[0] + "...") if len(top) > 110 else top
        headline = f"{company['name']} {verb} {abs(ret):.2f}% on {day.isoformat()}" + (
            f": {short}" if short else (f" in a {market['classification']} move" if market["classification"] in ("market-wide", "sector-wide")
                                         else " with no documented driver in the corpus"))
        return BriefDraft(headline=headline, what_happened=what, drivers=drivers, risks=risks,
                          unknowns=unknowns, contradictions=contradictions)
