"""OpenRouter client (OpenAI-compatible API) with retry, fallback, caching and a call budget.

Policy, per the project rules:
* Structured output via a forced tool call whose parameters are the Pydantic schema.
* Invalid output is retried once with the validation error, then escalated.
* HTTP 429: wait (Retry-After or exponential backoff) and retry, then try the
  next model; if every model is limited, raise RateLimitExhausted so the run is
  saved and can resume.
* Responses are cached by prompt hash so a rerun costs no requests.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Callable

import openai
from pydantic import BaseModel, ValidationError

from ..config import OPENROUTER_BASE_URL
from ..store import Store
from .base import Budget, CallMeta, RateLimitExhausted, SchemaEscalation, T


def cache_key(models: list[str], task: str, system: str, user: str, schema: type[BaseModel]) -> str:
    blob = json.dumps({"models": models, "task": task, "system": system, "user": user,
                       "schema": schema.model_json_schema()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _extract_json(text: str | None) -> Any:
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
    return None


class OpenRouterLLM:
    supports_review = True

    def __init__(self, api_key: str, models: list[str], fallback: str | None = "openrouter/free", *,
                 store: Store | None = None, client: Any = None, sleep: Callable[[float], None] = time.sleep,
                 max_rate_limit_retries: int = 2, base_delay: float = 2.0, max_delay: float = 30.0,
                 temperature: float = 0.0, timeout: float = 90.0) -> None:
        """`fallback=None` pins the given models exactly (evaluation needs one fixed model)."""
        self.models = list(dict.fromkeys([*models, *([fallback] if fallback else [])]))
        self.name = self.models[0]
        self.store = store
        self.sleep = sleep
        self.max_rate_limit_retries = max_rate_limit_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.temperature = temperature
        self.client = client or openai.OpenAI(
            api_key=api_key, base_url=OPENROUTER_BASE_URL, timeout=timeout, max_retries=0,
            default_headers={"HTTP-Referer": "https://github.com/sid-notfound/finsight-desk", "X-Title": "FinSight Desk"},
        )

    # ---- public ---------------------------------------------------------------
    def structured(self, *, task: str, system: str, user: str, schema: type[T], budget: Budget,
                   context: dict | None = None) -> tuple[T, CallMeta]:
        key = cache_key(self.models, task, system, user, schema)
        if self.store is not None:
            hit = self.store.cache_get(key)
            if hit is not None:
                try:
                    obj = schema.model_validate(hit["response"])
                    budget.cache_hits += 1
                    return obj, CallMeta(model=hit["model"], cache_hits=1)
                except ValidationError:
                    pass

        tool = {"type": "function", "function": {
            "name": f"submit_{task}", "description": f"Submit the {task} result.",
            "parameters": schema.model_json_schema()}}
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        payload, raw, meta = self._complete(messages, tool, budget)
        try:
            obj = schema.model_validate(payload)
        except ValidationError as err:
            messages += [
                {"role": "assistant", "content": raw or json.dumps(payload)[:4000]},
                {"role": "user", "content": (
                    f"Your output did not match the required schema:\n{str(err)[:1500]}\n"
                    f"Call submit_{task} again with corrected arguments only.")},
            ]
            payload, raw, meta2 = self._complete(messages, tool, budget)
            meta.merge(meta2)
            try:
                obj = schema.model_validate(payload)
            except ValidationError as err2:
                raise SchemaEscalation(f"{task}: invalid output after one retry: {str(err2)[:300]}") from err2

        if self.store is not None:
            self.store.cache_put(key, meta.model, obj.model_dump(mode="json"))
        return obj, meta

    # ---- transport ----------------------------------------------------------------
    def _delay(self, err: openai.RateLimitError, attempt: int) -> float:
        retry_after = None
        try:
            retry_after = float(err.response.headers.get("retry-after"))
        except (AttributeError, TypeError, ValueError):
            pass
        return min(self.max_delay, retry_after if retry_after is not None else self.base_delay * (2 ** attempt))

    def _complete(self, messages: list[dict], tool: dict, budget: Budget) -> tuple[Any, str | None, CallMeta]:
        meta = CallMeta(model="")
        last_error: Exception | None = None
        for model in self.models:
            meta.models_tried.append(model)
            for attempt in range(self.max_rate_limit_retries + 1):
                budget.require()
                try:
                    resp = self.client.chat.completions.create(
                        model=model, messages=messages, tools=[tool],
                        tool_choice={"type": "function", "function": {"name": tool["function"]["name"]}},
                        temperature=self.temperature, extra_body={"usage": {"include": True}},
                    )
                except openai.RateLimitError as err:
                    last_error = err
                    meta.rate_limit_retries += 1
                    if attempt < self.max_rate_limit_retries:
                        self.sleep(self._delay(err, attempt))
                        continue
                    break
                except (openai.APIStatusError, openai.APIConnectionError, openai.APITimeoutError) as err:
                    last_error = err
                    break
                if not getattr(resp, "choices", None):
                    last_error = RuntimeError(f"{model}: empty response")
                    break
                budget.charge()
                meta.model = model
                meta.calls += 1
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    meta.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
                    meta.tokens_out += getattr(usage, "completion_tokens", 0) or 0
                    extra = getattr(usage, "model_extra", None) or {}
                    meta.cost_usd += float(extra.get("cost") or 0.0)
                msg = resp.choices[0].message
                calls = getattr(msg, "tool_calls", None) or []
                raw = calls[0].function.arguments if calls else msg.content
                return _extract_json(raw), raw, meta
        if isinstance(last_error, openai.RateLimitError) or meta.rate_limit_retries:
            raise RateLimitExhausted(f"all models rate limited: {', '.join(meta.models_tried)}") from last_error
        raise RuntimeError(f"all models failed: {last_error}") from last_error
