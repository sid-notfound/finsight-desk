"""Typed objects exchanged between agents.

Agents never pass free text to each other: every hand-off is one of these
Pydantic models, serialised with `.model_dump(mode="json")` into graph state.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SourceKind = Literal["data", "filing", "memory"]


class Event(BaseModel):
    """Something material happened to a watched stock."""

    event_id: str
    ticker: str
    date: date
    kind: Literal["price_move", "filing"]
    move_pct: float | None = None
    volume_ratio: float | None = None
    filing_doc_id: str | None = None
    note: str = ""

    @staticmethod
    def make_id(ticker: str, day: date, kind: str) -> str:
        return f"{ticker}:{day.isoformat()}:{kind}"


class Evidence(BaseModel):
    """One citable unit: a data row computed in Python, a filing passage or a memory item."""

    source_id: str
    kind: SourceKind
    title: str
    text: str
    url: str | None = None
    page: int | None = None
    published: date | None = None
    score: float | None = None
    flags: list[str] = Field(default_factory=list)


class MarketReport(BaseModel):
    """Output of the market analyst. Every number here was computed by Python."""

    ticker: str
    date: date
    close: float
    prev_close: float
    return_pct: float
    index_return_pct: float | None
    sector_return_pct: float | None
    excess_vs_index_pct: float | None
    excess_vs_sector_pct: float | None
    volume: int
    volume_ratio: float | None
    volatility_20d_pct: float | None
    move_zscore: float | None
    classification: Literal["market-wide", "sector-wide", "company-specific", "mixed", "unknown"]
    evidence: list[Evidence]


class InvestigationPlan(BaseModel):
    """Supervisor's plan: what to look for and where."""

    hypotheses: list[str] = Field(default_factory=list, max_length=5)
    filing_queries: list[str] = Field(default_factory=list, max_length=4)
    use_memory: bool = True
    rationale: str = ""

    @field_validator("filing_queries")
    @classmethod
    def _strip(cls, v: list[str]) -> list[str]:
        return [q.strip() for q in v if q and q.strip()]


class Claim(BaseModel):
    text: str
    source_ids: list[str] = Field(default_factory=list)
    status: Literal["supported", "unverified"] = "supported"
    note: str = ""


class Driver(BaseModel):
    claim: Claim
    confidence: Literal["high", "medium", "low"] = "medium"


class BriefDraft(BaseModel):
    """What the writer model must return."""

    headline: str
    what_happened: list[Claim] = Field(default_factory=list)
    drivers: list[Driver] = Field(default_factory=list)
    risks: list[Claim] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)

    def all_claims(self) -> list[Claim]:
        return [*self.what_happened, *(d.claim for d in self.drivers), *self.risks]


class Brief(BriefDraft):
    """A draft bound to an event, as shown to the analyst."""

    event_id: str
    ticker: str
    disclaimer: str = "Research summary only. Not investment advice; no buy or sell recommendation."


class CriticIssue(BaseModel):
    claim_text: str
    problem: Literal["missing_source", "unknown_source", "number_mismatch", "unsupported", "untrusted_source", "advice"]
    detail: str = ""


class CriticReport(BaseModel):
    verdict: Literal["accept", "revise"]
    issues: list[CriticIssue] = Field(default_factory=list)
    claims_total: int = 0
    claims_supported: int = 0
    number_errors: int = 0
    contradictions: list[str] = Field(default_factory=list)
    llm_reviewed: bool = False

    @property
    def supported_share(self) -> float:
        return self.claims_supported / self.claims_total if self.claims_total else 0.0


class CriticLLMReview(BaseModel):
    """Optional semantic review by a model, on top of the Python checkers."""

    unsupported_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    comment: str = ""


class TraceStep(BaseModel):
    agent: str
    action: str
    tools: list[str] = Field(default_factory=list)
    started_at: datetime
    duration_ms: int = 0
    model: str | None = None
    model_calls: int = 0
    cache_hits: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    detail: str = ""


class Review(BaseModel):
    """The analyst's decision on a brief."""

    action: Literal["approve", "edit", "reject", "follow_up"]
    edited_brief: Brief | None = None
    reason: str = ""
    question: str = ""
    reviewer: str = "analyst"
