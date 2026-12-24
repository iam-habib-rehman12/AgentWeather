"""Separate measured target observations from the inputs available at each hour."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import AwareDatetime, Field, field_validator

from agentweather.contracts import Contract, FiniteFloat, HourlyObservation
from agentweather.metrics import Metric


class ValueQuality(Contract):
    status: Literal["observed", "carried", "missing"]
    source: str | None = None
    run_id: str | None = None
    measurement_at: AwareDatetime | None = None
    received_at: AwareDatetime | None = None
    age_hours: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reason: str | None = None

    @field_validator("measurement_at", "received_at")
    @classmethod
    def utc(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(timezone.utc) if value else None


class FusedHour(Contract):
    """At hour t, inputs use receipt<=t; observations use the run's as_of cutoff.

    observed values represent the latest measured sample in (t-1h, t]. They
    may arrive later than t and are kept solely for future target creation.
    Inputs never draw from those retrospective values without a receipt check.
    """
    city: str
    hour: AwareDatetime
    observed: HourlyObservation
    feature_values: dict[Metric, FiniteFloat | None]
    quality: dict[Metric, ValueQuality]
    observation_quality: dict[Metric, ValueQuality]
    auxiliary_values: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    auxiliary_quality: dict[str, ValueQuality] = Field(default_factory=dict)

    @field_validator("hour")
    @classmethod
    def utc_hour(cls, value: datetime) -> datetime:
        value = value.astimezone(timezone.utc)
        if value.minute or value.second or value.microsecond:
            raise ValueError("hour must be a UTC hour boundary")
        return value


class FeatureRow(FusedHour):
    features: dict[str, FiniteFloat | None]


class FeatureRun(Contract):
    run_id: str
    city: str
    mode: Literal["live", "fixtures"]
    as_of: AwareDatetime
    timezone: str
    rows: list[FeatureRow]
    input_record_count: int
    excluded_records: dict[str, int] = Field(default_factory=dict)
    schema_version: int = 1
    policy: dict[str, str | int | float | list[int]] = Field(default_factory=dict)

    @field_validator("as_of")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    def summary(self) -> dict:
        missing = {metric.value: sum(row.feature_values[metric] is None for row in self.rows) for metric in Metric}
        return {
            "run_id": self.run_id, "city": self.city, "mode": self.mode,
            "as_of": self.as_of.isoformat(), "hour_count": len(self.rows),
            "first_hour": self.rows[0].hour.isoformat() if self.rows else None,
            "last_hour": self.rows[-1].hour.isoformat() if self.rows else None,
            "feature_count": len(self.rows[0].features) if self.rows else 0,
            "missing_input_counts": missing,
            "carried_input_counts": {metric.value: sum(row.quality[metric].status == "carried" for row in self.rows)
                                     for metric in Metric},
            "observed_value_counts": {metric.value: sum(getattr(row.observed, metric.value) is not None for row in self.rows)
                                      for metric in Metric},
            "input_record_count": self.input_record_count,
            "excluded_records": self.excluded_records,
            "all_metrics_have_some_coverage": bool(self.rows) and all(count < len(self.rows) for count in missing.values()),
        }
