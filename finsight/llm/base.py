"""Model-call contract shared by the OpenRouter client, the offline model and test doubles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class BudgetExceeded(RuntimeError):
    """The run hit its model-call cap; the run escalates to the human."""


class SchemaEscalation(RuntimeError):
    """The model returned invalid output twice; the run escalates to the human."""


class RateLimitExhausted(RuntimeError):
    """Every model is rate limited; the run is saved so it can resume later."""


@dataclass
class Budget:
    max_calls: int
    used: int = 0
    cache_hits: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.used)

    def require(self) -> None:
        if self.used >= self.max_calls:
            raise BudgetExceeded(f"model-call cap of {self.max_calls} reached")

    def charge(self) -> None:
        self.require()
        self.used += 1


@dataclass
class CallMeta:
    model: str
    calls: int = 0
    cache_hits: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    rate_limit_retries: int = 0
    models_tried: list[str] = field(default_factory=list)

    def merge(self, other: "CallMeta") -> "CallMeta":
        self.model = other.model or self.model
        self.calls += other.calls
        self.cache_hits += other.cache_hits
        self.tokens_in += other.tokens_in
        self.tokens_out += other.tokens_out
        self.cost_usd += other.cost_usd
        self.rate_limit_retries += other.rate_limit_retries
        self.models_tried += [m for m in other.models_tried if m not in self.models_tried]
        return self


class LLM(Protocol):
    name: str
    supports_review: bool

    def structured(self, *, task: str, system: str, user: str, schema: type[T], budget: Budget,
                   context: dict[str, Any] | None = None) -> tuple[T, CallMeta]:
        """Return a validated `schema` instance for the prompt."""
        ...
