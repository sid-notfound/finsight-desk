"""OpenRouter client policy: 429 backoff, model fallback, schema retry, cache and call budget."""

from __future__ import annotations

import httpx
import openai
import pytest

from finsight.llm import Budget, BudgetExceeded, RateLimitExhausted, SchemaEscalation
from finsight.llm.openrouter import OpenRouterLLM
from finsight.schemas import InvestigationPlan

from .conftest import FakeOpenAI, tool_response

GOOD = {"hypotheses": ["guidance cut"], "filing_queries": ["FY24 guidance"], "use_memory": True, "rationale": "r"}


def rate_limited(retry_after: str | None = "1"):
    headers = {"retry-after": retry_after} if retry_after else {}
    resp = httpx.Response(429, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"), headers=headers)
    return openai.RateLimitError("rate limited", response=resp, body=None)


def make(script, store=None, models=("m/a:free", "m/b:free")):
    sleeps: list[float] = []
    fake = FakeOpenAI(script)
    llm = OpenRouterLLM("k", list(models), "openrouter/free", store=store, client=fake, sleep=sleeps.append)
    return llm, fake, sleeps


def call(llm, budget=None, user="u"):
    return llm.structured(task="plan", system="s", user=user, schema=InvestigationPlan, budget=budget or Budget(6))


def test_retries_after_429_then_succeeds():
    llm, fake, sleeps = make([rate_limited("1"), tool_response(GOOD)])
    plan, meta = call(llm)
    assert plan.filing_queries == ["FY24 guidance"]
    assert sleeps == [1.0] and meta.calls == 1 and meta.model == "m/a:free" and meta.rate_limit_retries == 1


def test_falls_back_to_next_model_after_repeated_429():
    llm, fake, sleeps = make([rate_limited(None)] * 3 + [tool_response(GOOD)])
    _, meta = call(llm)
    assert meta.model == "m/b:free"
    assert meta.models_tried == ["m/a:free", "m/b:free"]
    assert sleeps == [2.0, 4.0]
    assert [r["model"] for r in fake.requests] == ["m/a:free"] * 3 + ["m/b:free"]


def test_openrouter_free_is_last_fallback():
    llm, _, _ = make([])
    assert llm.models[-1] == "openrouter/free"


def test_all_models_rate_limited_raises_resumable_error():
    llm, _, _ = make([rate_limited("0")] * 9)
    with pytest.raises(RateLimitExhausted):
        call(llm)


def test_invalid_output_is_retried_once():
    llm, fake, _ = make([tool_response({"filing_queries": "not a list"}), tool_response(GOOD)])
    plan, meta = call(llm)
    assert plan.hypotheses == ["guidance cut"] and meta.calls == 2
    assert "did not match the required schema" in fake.requests[1]["messages"][-1]["content"]


def test_invalid_output_twice_escalates():
    llm, _, _ = make([tool_response("{broken"), tool_response({"filing_queries": 5})])
    with pytest.raises(SchemaEscalation):
        call(llm)


def test_cache_makes_rerun_free(store):
    llm, fake, _ = make([tool_response(GOOD)], store=store)
    b1 = Budget(6)
    call(llm, b1)
    b2 = Budget(6)
    plan, meta = call(llm, b2)
    assert len(fake.requests) == 1
    assert meta.calls == 0 and meta.cache_hits == 1 and b2.used == 0 and b2.cache_hits == 1


def test_budget_cap_is_enforced():
    llm, fake, _ = make([tool_response(GOOD), tool_response(GOOD)])
    budget = Budget(1)
    call(llm, budget, user="a")
    with pytest.raises(BudgetExceeded):
        call(llm, budget, user="b")
    assert len(fake.requests) == 1


def test_forced_tool_call_carries_schema():
    llm, fake, _ = make([tool_response(GOOD)])
    call(llm)
    req = fake.requests[0]
    assert req["tool_choice"]["function"]["name"] == "submit_plan"
    assert "filing_queries" in req["tools"][0]["function"]["parameters"]["properties"]
