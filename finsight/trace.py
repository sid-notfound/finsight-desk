"""Run-trace recording: which agent did what, with which tools, how long and at what cost."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from .llm.base import CallMeta
from .schemas import TraceStep


class StepTimer:
    def __init__(self, agent: str, action: str, tools: list[str] | None = None) -> None:
        self.agent = agent
        self.action = action
        self.tools = list(tools or [])
        self.meta: CallMeta | None = None
        self.detail = ""
        self._t0 = time.perf_counter()
        self._started = datetime.now(timezone.utc)

    def add_meta(self, meta: CallMeta) -> None:
        self.meta = meta if self.meta is None else self.meta.merge(meta)

    def done(self, detail: str = "") -> dict:
        m = self.meta
        return TraceStep(
            agent=self.agent, action=self.action, tools=self.tools, started_at=self._started,
            duration_ms=int((time.perf_counter() - self._t0) * 1000),
            model=(m.model or None) if m else None, model_calls=m.calls if m else 0,
            cache_hits=m.cache_hits if m else 0, tokens_in=m.tokens_in if m else 0,
            tokens_out=m.tokens_out if m else 0, cost_usd=round(m.cost_usd, 6) if m else 0.0,
            detail=detail or self.detail,
        ).model_dump(mode="json")
