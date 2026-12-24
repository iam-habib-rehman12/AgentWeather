"""Auditable collection records, separate from aligned hourly observations."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import AwareDatetime, Field, JsonValue, field_validator, model_validator

from agentweather.contracts import Contract, FiniteFloat
from agentweather.metrics import METRIC_SPECS, Metric

Source = Literal["openweather_weather", "openweather_air", "aqicn", "historical_archive"]


class RequestAttempt(Contract):
    attempt: int = Field(ge=1)
    received_at: AwareDatetime
    http_status: int | None = None
    error_code: str | None = None
    retry_delay_seconds: float = Field(default=0, ge=0, allow_inf_nan=False)
    retry_after_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    payload: JsonValue | None = None
    raw_text: str | None = None

    @field_validator("received_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)


class FetchResponse(Contract):
    payload: dict[str, JsonValue]
    received_at: AwareDatetime
    http_status: int
    attempts: list[RequestAttempt]

    @field_validator("received_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)


class ProviderObservation(Contract):
    source: Source
    city: str = Field(min_length=1)
    source_observed_at: AwareDatetime
    received_at: AwareDatetime
    # Keep native provider timestamps. Module 3 performs causal hourly fusion.
    measurements: dict[Metric, FiniteFloat | None] = Field(
        default_factory=lambda: {metric: None for metric in Metric}
    )
    aqi_standard: Literal["US_EPA", "OPENWEATHER_1_TO_5", "UNVERIFIED"] = "UNVERIFIED"
    pollutant_values: dict[str, FiniteFloat] = Field(default_factory=dict)
    pollutant_unit: Literal["ug/m3", "individual_AQI"] | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    longitude: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    station_id: str | None = None
    station_name: str | None = None
    auxiliary: dict[str, JsonValue] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("source_observed_at", "received_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def units_and_bounds(self) -> "ProviderObservation":
        for metric, value in self.measurements.items():
            if value is None:
                continue
            spec = METRIC_SPECS[metric]
            if spec.minimum is not None and value < spec.minimum:
                raise ValueError(f"{metric.value} is below its minimum")
            if spec.maximum is not None and (
                value >= spec.maximum if spec.maximum_exclusive else value > spec.maximum
            ):
                raise ValueError(f"{metric.value} exceeds its maximum")
        if self.measurements.get(Metric.AQI) is not None and self.aqi_standard != "US_EPA":
            raise ValueError("canonical AQI requires a verified US EPA scale")
        return self


class CollectionRecord(Contract):
    run_id: str
    source: Source
    city: str
    mode: Literal["live", "fixtures"]
    status: Literal["ok", "stale", "error"]
    received_at: AwareDatetime
    # Safe endpoint only: never store URLs containing authentication queries.
    endpoint: str
    request_parameters: dict[str, JsonValue] = Field(default_factory=dict)
    payload: JsonValue | None = None
    attempts: list[RequestAttempt] = Field(default_factory=list)
    observation: ProviderObservation | None = None
    source_age_seconds: float | None = None
    station_distance_km: float | None = None
    error_code: str | None = None
    message: str | None = None

    @field_validator("received_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)


class CollectionRun(Contract):
    run_id: str
    city: str
    mode: Literal["live", "fixtures"]
    started_at: AwareDatetime
    finished_at: AwareDatetime
    records: list[CollectionRecord] = Field(min_length=1)

    @field_validator("started_at", "finished_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @property
    def status(self) -> str:
        usable = sum(record.status == "ok" for record in self.records)
        return "ok" if usable == len(self.records) else "partial" if usable else "failed"

    def summary(self) -> dict[str, JsonValue]:
        return {
            "run_id": self.run_id,
            "city": self.city,
            "mode": self.mode,
            "status": self.status,
            "sources": [
                {"source": record.source, "status": record.status,
                 "received_at": record.received_at.isoformat(),
                 "error_code": record.error_code, "message": record.message,
                 "source_age_seconds": record.source_age_seconds,
                 "station_distance_km": record.station_distance_km,
                 "source_observed_at": record.observation.source_observed_at.isoformat()
                    if record.observation else None,
                 "station_id": record.observation.station_id if record.observation else None,
                 "aqi_standard": record.observation.aqi_standard if record.observation else None,
                 "available_metrics": [metric.value for metric, value in record.observation.measurements.items()
                                       if value is not None] if record.observation else [],
                 "warnings": record.observation.warnings if record.observation else [],
                 "measurements": record.observation.model_dump(mode="json")["measurements"]
                    if record.observation else None}
                for record in self.records
            ],
            "live_requests_attempted": self.mode == "live" and any(record.attempts for record in self.records),
        }

