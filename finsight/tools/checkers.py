"""Citation and number checkers used by the critic (and by the evaluation).

These are deterministic: a claim is supported only if every source ID it cites
exists, its numbers appear in the cited text (allowing for rounding), and its
wording overlaps the cited text enough to be traceable.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from ..schemas import Brief, BriefDraft, Claim, CriticIssue, CriticReport, Driver, Evidence

SUPPORT_THRESHOLD = 0.34
_MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(rf"\b{_MONTHS}\s+\d{{1,2}},?\s+\d{{4}}\b", re.I),
    re.compile(rf"\b\d{{1,2}}\s+{_MONTHS},?\s+\d{{4}}\b", re.I),
    re.compile(r"\b(?:19|20)\d{2}\b"),
]
_NUM = re.compile(r"(?<![A-Za-z0-9.])[-+]?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?%?")
_ADVICE = re.compile(r"\b(buy|sell|accumulate|target price|price target|overweight|underweight|recommend(ed|s)?|"
                     r"should (buy|sell|invest)|investors should)\b", re.I)
_STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was were will with
which who what than then there their our we you they them over into about after before day same also while
during per""".split())


def _strip_dates(text: str) -> str:
    for p in _DATE_PATTERNS:
        text = p.sub(" ", text)
    return text


def extract_numbers(text: str) -> list[tuple[float, int]]:
    """Return (value, decimals) pairs, ignoring dates, years and bare single digits."""
    out = []
    for m in _NUM.finditer(_strip_dates(text)):
        tok = m.group(0)
        pct = tok.endswith("%")
        core = tok.rstrip("%").replace(",", "")
        try:
            val = float(core)
        except ValueError:
            continue
        decimals = len(core.split(".")[1]) if "." in core else 0
        if not pct and decimals == 0 and abs(val) < 10:
            continue
        out.append((val, decimals))
    return out


def number_supported(value: float, decimals: int, source_numbers: list[tuple[float, int]]) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(abs(value) - abs(v)) <= tol for v, _ in source_numbers)


def _stem(w: str) -> str:
    if len(w) > 5:
        w = re.sub(r"(ings|ing|edly|ed|es|s)$", "", w)
    return w


def terms(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z-]+|\d[\d,.]*%?", _strip_dates(text).lower())
    return {_stem(w) for w in words if w not in _STOP and len(w) > 2}


def support_score(claim: str, source_text: str) -> float:
    ct = terms(claim)
    if not ct:
        return 0.0
    return len(ct & terms(source_text)) / len(ct)


def check_claim(claim: Claim, evidence: Mapping[str, Evidence]) -> tuple[list[CriticIssue], int]:
    """Return the issues for one claim and the count of unsupported numbers."""
    issues: list[CriticIssue] = []
    if _ADVICE.search(claim.text):
        issues.append(CriticIssue(claim_text=claim.text, problem="advice", detail="Contains buy/sell or recommendation language."))
    if not claim.source_ids:
        issues.append(CriticIssue(claim_text=claim.text, problem="missing_source", detail="No source ID."))
        return issues, 0
    unknown = [s for s in claim.source_ids if s not in evidence]
    known = [evidence[s] for s in claim.source_ids if s in evidence]
    if unknown:
        issues.append(CriticIssue(claim_text=claim.text, problem="unknown_source", detail=f"Unknown source IDs: {', '.join(unknown)}"))
    if not known:
        return issues, 0
    cited = "\n".join(e.text for e in known)
    src_nums = extract_numbers(cited)
    bad = [v for v, d in extract_numbers(claim.text) if not number_supported(v, d, src_nums)]
    if bad:
        issues.append(CriticIssue(claim_text=claim.text, problem="number_mismatch",
                                  detail="Numbers not found in cited sources: " + ", ".join(f"{b:g}" for b in bad)))
    score = support_score(claim.text, cited)
    if score < SUPPORT_THRESHOLD:
        issues.append(CriticIssue(claim_text=claim.text, problem="unsupported",
                                  detail=f"Low overlap with cited text ({score:.2f})."))
    if all("possible_prompt_injection" in e.flags for e in known):
        issues.append(CriticIssue(claim_text=claim.text, problem="untrusted_source",
                                  detail="Only cites passages flagged as possible prompt injection."))
    return issues, len(bad)


def check_brief(draft: BriefDraft, evidence: Mapping[str, Evidence]) -> CriticReport:
    issues: list[CriticIssue] = []
    supported = number_errors = 0
    claims = draft.all_claims()
    for c in claims:
        ci, nbad = check_claim(c, evidence)
        issues += ci
        number_errors += nbad
        supported += 0 if ci else 1
    return CriticReport(
        verdict="revise" if issues else "accept", issues=issues, claims_total=len(claims),
        claims_supported=supported, number_errors=number_errors, contradictions=list(draft.contradictions),
    )


REMOVE = {"missing_source", "unknown_source", "advice"}


def apply_verdicts(draft: BriefDraft, report: CriticReport, *, event_id: str, ticker: str) -> Brief:
    """Remove claims with no valid citation; mark other failing claims unverified."""
    by_claim: dict[str, list[CriticIssue]] = {}
    for i in report.issues:
        by_claim.setdefault(i.claim_text, []).append(i)

    def fix(c: Claim) -> Claim | None:
        probs = by_claim.get(c.text, [])
        if not probs:
            return c.model_copy(update={"status": "supported", "note": ""})
        if any(p.problem in REMOVE for p in probs):
            return None
        return c.model_copy(update={"status": "unverified", "note": "; ".join(p.detail for p in probs)})

    what = [x for x in (fix(c) for c in draft.what_happened) if x]
    drivers = [Driver(claim=x, confidence=d.confidence) for d in draft.drivers if (x := fix(d.claim))]
    risks = [x for x in (fix(c) for c in draft.risks) if x]
    return Brief(event_id=event_id, ticker=ticker, headline=draft.headline, what_happened=what, drivers=drivers,
                 risks=risks, unknowns=list(draft.unknowns), contradictions=list(dict.fromkeys(report.contradictions)))
