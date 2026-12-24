"""Explicit archive provenance, availability policy and target ledger contracts."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import AwareDatetime, Field, JsonValue, field_validator, model_validator

from agentweather.contracts import Contract, FiniteFloat
from agentweather.features.models import ValueQuality
from agentweather.ingestion.models import CollectionRun, Source
from agentweather.metrics import Metric


class ArchiveManifest(Contract):
    schema_version: Literal[1] = 1
    kind: Literal["historical_archive", "synthetic_test_archive"]
    format: Literal["provider_payloads", "canonical_observations"]
    city: str = Field(min_length=1)
    description: str = Field(min_length=1)
    origin: str = Field(min_length=1)
    records_file: str = "records.jsonl"
    availability_policy: Literal["recorded", "assumed_delay"] = "recorded"
    assumed_delay_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    aqi_standard: Literal["US_EPA", "UNVERIFIED"] = "UNVERIFIED"
    units: dict[Metric, str] = Field(default_factory=dict)
    downloaded_at: AwareDatetime | None = None

    @field_validator("downloaded_at")
    @classmethod
    def utc(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(timezone.utc) if value else None

    @model_validator(mode="after")
    def delay_policy(self) -> "ArchiveManifest":
        if self.availability_policy == "assumed_delay" and self.assumed_delay_seconds is None:
            raise ValueError("Assumed availability requires an explicit delay.")
        if self.availability_policy == "recorded" and self.assumed_delay_seconds is not None:
            raise ValueError("Recorded availability must not declare an assumed delay.")
        return self


class ArchiveRecord(Contract):
    source: Source
    available_at: AwareDatetime | None = None
    payload: dict[str, JsonValue] | None = None
    observed_at: AwareDatetime | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    longitude: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    station_id: str | None = None
    measurements: dict[Metric, FiniteFloat | None] = Field(default_factory=dict)

    @field_validator("available_at", "observed_at")
    @classmethod
    def utc(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(timezone.utc) if value else None


class ArchiveImport(Contract):
    archive_id: str
    manifest: ArchiveManifest
    imported_at: AwareDatetime
    runs: list[CollectionRun]
    input_record_count: int
    duplicate_count: int

    @field_validator("imported_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @property
    def mode(self) -> str:
        return "fixtures" if self.manifest.kind == "synthetic_test_archive" else "live"


class TargetQuality(Contract):
    status: Literal["observed", "missing", "not_matured"]
    reason: str | None = None
    provenance: ValueQuality | None = None
    derived_from: str | None = None


class TargetRow(Contract):
    row_id: str
    city: str
    feature_timestamp: AwareDatetime
    valid_at: AwareDatetime
    partition: Literal["labelled", "partial", "unlabelled", "forecast_only"]
    features: dict[str, FiniteFloat | None]
    targets: dict[Metric, FiniteFloat | None]
    target_quality: dict[Metric, TargetQuality]

    @field_validator("feature_timestamp", "valid_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)


class TargetDataset(Contract):
    schema_version: Literal[1] = 1
    dataset_id: str
    city: str
    mode: Literal["live", "fixtures"]
    as_of: AwareDatetime
    feature_run_id: str
    horizon_hours: Literal[24] = 24
    rain_event_threshold_mm: float = Field(default=0, ge=0, allow_inf_nan=False)
    rows: list[TargetRow]
    availability_assumptions: list[str] = Field(default_factory=list)

    @field_validator("as_of")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    def summary(self) -> dict:
        return {
            "dataset_id": self.dataset_id, "city": self.city, "mode": self.mode,
            "as_of": self.as_of.isoformat(), "horizon_hours": self.horizon_hours,
            "row_count": len(self.rows),
            "partition_counts": {name: sum(row.partition == name for row in self.rows)
                                 for name in ("labelled", "partial", "unlabelled", "forecast_only")},
            "label_counts": {metric.value: sum(row.targets[metric] is not None for row in self.rows) for metric in Metric},
            "availability_assumptions": self.availability_assumptions,
            "rain_probability_target": "rain/no-rain event derived from observed hourly precipitation",
        }
