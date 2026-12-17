"""Critic: checks every claim and number against the evidence and sends weak drafts back."""

from __future__ import annotations

import json

from ..deps import Deps
from ..llm import BudgetExceeded, RateLimitExhausted, SchemaEscalation
from ..prompts import CRITIC_SYSTEM, format_evidence
from ..schemas import BriefDraft, CriticIssue, CriticLLMReview
from ..tools.checkers import check_brief
from ..trace import StepTimer
from .common import DeskState, budget_from, budget_update, evidence_map


def _match(text: str, claims: list[str]) -> str | None:
    t = text.strip().lower()[:80]
    for c in claims:
        if c.strip().lower()[:80] == t or (len(t) > 30 and t in c.lower()):
            return c
    return None


def critic(state: DeskState, deps: Deps) -> dict:
    st = StepTimer("critic", f"check draft v{state.get('draft_version', 1)}", ["citation_checker", "number_checker"])
    draft = BriefDraft.model_validate(state["draft"])
    evmap = evidence_map(state)
    report = check_brief(draft, evmap)
    budget = budget_from(state, deps)

    if deps.llm.supports_review and budget.remaining >= 2 and draft.all_claims():
        cited = {s for c in draft.all_claims() for s in c.source_ids if s in evmap}
        try:
            review, meta = deps.llm.structured(
                task="critic_review", system=CRITIC_SYSTEM,
                user=("## Draft\n" + json.dumps(draft.model_dump(mode="json"), indent=1)[:6000] +
                      "\n\n## Cited evidence\n" + format_evidence([evmap[s] for s in sorted(cited)])),
                schema=CriticLLMReview, budget=budget,
            )
            st.add_meta(meta)
            st.tools.append("model_review")
            texts = [c.text for c in draft.all_claims()]
            flagged = {i.claim_text for i in report.issues}
            for u in review.unsupported_claims:
                hit = _match(u, texts)
                if hit and hit not in flagged:
                    report.issues.append(CriticIssue(claim_text=hit, problem="unsupported", detail="Model critic: not supported by cited evidence."))
                    report.claims_supported = max(0, report.claims_supported - 1)
            report.contradictions = list(dict.fromkeys([*report.contradictions, *review.contradictions]))
            report.llm_reviewed = True
            report.verdict = "revise" if report.issues else "accept"
        except (SchemaEscalation, BudgetExceeded, RateLimitExhausted):
            pass

    detail = (f"{report.verdict}: {report.claims_supported}/{report.claims_total} claims supported, "
              f"{report.number_errors} number error(s)")
    if report.issues:
        detail += "; problems: " + ", ".join(sorted({i.problem for i in report.issues}))
    return {"critic": report.model_dump(mode="json"), "critic_version": state.get("draft_version", 1),
            **budget_update(state, budget), "trace": [st.done(detail)]}
