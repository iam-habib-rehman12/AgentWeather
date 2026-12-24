"""Validated append-only ledger events and versioned graph state contracts.

Callers supply stable identities so retrying a write preserves the same event.
The store controls live/fixture isolation and redacts secrets before publication.
These contracts establish persistence only; they do not execute agents or LLMs.
"""

from datetime import datetime, timezone
import math
from types import MappingProxyType
from typing import Literal

from pydantic import AwareDatetime, Field, JsonValue, field_validator, model_validator

from agentweather.contracts import Contract, FiniteFloat, ForecastRecord
from agentweather.metrics import Metric


def _required_text(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("must not be blank")
    return value


def _finite_json(value: object) -> object:
    """Reject non-finite numbers even inside unstructured JSON details/state."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON values must contain only finite numbers")
    if isinstance(value, dict):
        for nested in value.values():
            _finite_json(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _finite_json(nested)
    return value


def _number(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("must be a number rather than a boolean")
    return value


class _LedgerEvent(Contract):
    run_id: str = Field(min_length=1)
    city: str = Field(min_length=1)
    occurred_at: AwareDatetime

    @field_validator("run_id", "city")
    @classmethod
    def base_required_text(cls, value: str) -> str:
        return _required_text(value)

    @field_validator("occurred_at")
    @classmethod
    def utc_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)


class AgentDecision(_LedgerEvent):
    event_id: str = Field(min_length=1)
    agent: str = Field(min_length=1)
    action: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    details: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("event_id", "agent", "action", "reason")
    @classmethod
    def required_text(cls, value: str) -> str:
        return _required_text(value)

    @field_validator("details", mode="before")
    @classmethod
    def finite_details(cls, value: object) -> object:
        return _finite_json(value)


class LLMCallLog(_LedgerEvent):
    call_id: str = Field(min_length=1)
    agent: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    response: str | None = None
    latency_ms: FiniteFloat = Field(ge=0)
    status: Literal["success", "failed", "fallback"]
    error_code: str | None = None

    @field_validator("call_id", "agent", "provider", "model", "error_code")
    @classmethod
    def required_text(cls, value: str | None) -> str | None:
        return _required_text(value) if value is not None else None

    @field_validator("prompt")
    @classmethod
    def nonblank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        # Preserve the actual prompt, including indentation and final newlines.
        return value

    @field_validator("latency_ms", mode="before")
    @classmethod
    def numeric_latency(cls, value: object) -> object:
        return _number(value)

    @model_validator(mode="after")
    def status_matches_result(self) -> "LLMCallLog":
        if self.status in {"success", "fallback"} and (
            self.response is None or not self.response.strip()
        ):
            raise ValueError("successful and fallback calls require a nonblank response")
        if self.status == "success" and self.error_code is not None:
            raise ValueError("successful calls must not have an error code")
        if self.status in {"failed", "fallback"} and self.error_code is None:
            raise ValueError("failed and fallback calls require an error code")
        return self


class FailureLog(_LedgerEvent):
    event_id: str = Field(min_length=1)
    component: str = Field(min_length=1)
    error_code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    details: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("event_id", "component", "error_code", "message")
    @classmethod
    def required_text(cls, value: str) -> str:
        return _required_text(value)

    @field_validator("details", mode="before")
    @classmethod
    def finite_details(cls, value: object) -> object:
        return _finite_json(value)


class DriftLog(_LedgerEvent):
    event_id: str = Field(min_length=1)
    metric: Metric
    drift_type: Literal["data", "model"]
    score: FiniteFloat
    threshold: FiniteFloat = Field(ge=0)
    action: str = Field(min_length=1)
    sample_count: int = Field(ge=1, strict=True)

    @field_validator("event_id", "action")
    @classmethod
    def required_text(cls, value: str) -> str:
        return _required_text(value)

    @field_validator("score", "threshold", mode="before")
    @classmethod
    def numeric_scores(cls, value: object) -> object:
        return _number(value)


class GraphStateSnapshot(_LedgerEvent):
    state_id: str = Field(min_length=1)
    graph_id: str = Field(min_length=1)
    revision: int = Field(ge=0, strict=True)
    parent_state_id: str | None = None
    state: dict[str, JsonValue]

    @field_validator("state_id", "graph_id", "parent_state_id")
    @classmethod
    def required_text(cls, value: str | None) -> str | None:
        return _required_text(value) if value is not None else None

    @field_validator("state", mode="before")
    @classmethod
    def finite_state(cls, value: object) -> object:
        return _finite_json(value)

    @model_validator(mode="after")
    def valid_parent(self) -> "GraphStateSnapshot":
        if self.revision == 0 and self.parent_state_id is not None:
            raise ValueError("initial graph state must not have a parent")
        if self.revision > 0 and self.parent_state_id is None:
            raise ValueError("later graph state revisions require a parent")
        if self.parent_state_id == self.state_id:
            raise ValueError("graph state must not be its own parent")
        return self


EVENT_CONTRACTS = MappingProxyType({
    "forecasts": ForecastRecord,
    "decisions": AgentDecision,
    "llm_calls": LLMCallLog,
    "failures": FailureLog,
    "drift_events": DriftLog,
    "graph_states": GraphStateSnapshot,
})
