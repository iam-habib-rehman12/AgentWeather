"""Version 1 query columns plus lossless JSON and content revisions."""

from datetime import datetime, timezone
from functools import lru_cache

from agentweather.config import Settings
from agentweather.contracts import HourlyObservation
from agentweather.features.engineering import engineer_hours
from agentweather.features.fusion import AUXILIARY_SPECS
from agentweather.features.models import FusedHour, ValueQuality
from agentweather.metrics import Metric
from agentweather.storage.schema import Column, StorageError, TableSchema


@lru_cache(maxsize=1)
def feature_names() -> tuple[str, ...]:
    """Derive the fixed default engineering schema without a provider request."""
    hour = datetime(2026, 1, 1, tzinfo=timezone.utc)
    missing = ValueQuality(status="missing")
    row = FusedHour(city="Karachi", hour=hour, observed=HourlyObservation(city="Karachi", observed_at=hour),
                    feature_values={metric: None for metric in Metric},
                    quality={metric: missing for metric in Metric}, observation_quality={metric: missing for metric in Metric},
                    auxiliary_values={name: None for name in AUXILIARY_SPECS},
                    auxiliary_quality={name: missing for name in AUXILIARY_SPECS})
    return tuple(sorted(engineer_hours([row])[0].features))


BASE = (Column("city", "string"), Column("mode", "string"), Column("payload_json", "string"), Column("content_hash", "string"))
NUMERIC_METRICS = tuple(Column(metric.value, "double", True) for metric in Metric)

# Each key includes the content revision: even concurrent differing writes cannot
# overwrite each other. The repository rejects ambiguous natural-key histories.
SPECS = {
    "raw_runs": ((Column("run_id", "string"), Column("started_at", "timestamp"), Column("finished_at", "timestamp"), Column("row_count", "bigint")), ("run_id", "city"), "started_at"),
    "raw_events": ((Column("run_id", "string"), Column("record_id", "string"), Column("source", "string"), Column("status", "string"), Column("received_at", "timestamp"), Column("source_observed_at", "timestamp", True)) + NUMERIC_METRICS, ("run_id", "record_id", "city"), "received_at"),
    "feature_runs": ((Column("feature_run_id", "string"), Column("as_of", "timestamp"), Column("row_count", "bigint")), ("feature_run_id", "city"), "as_of"),
    "hourly_features": ((Column("feature_run_id", "string"), Column("feature_timestamp", "timestamp"), Column("as_of", "timestamp")), ("feature_run_id", "city", "feature_timestamp"), "feature_timestamp"),
    "target_datasets": ((Column("dataset_id", "string"), Column("feature_run_id", "string"), Column("as_of", "timestamp"), Column("row_count", "bigint")), ("dataset_id", "city"), "as_of"),
    "hourly_targets": ((Column("dataset_id", "string"), Column("row_id", "string"), Column("feature_run_id", "string"), Column("feature_timestamp", "timestamp"), Column("valid_at", "timestamp"), Column("as_of", "timestamp"), Column("partition", "string")) + tuple(Column("target_" + metric.value, "double", True) for metric in Metric), ("dataset_id", "row_id", "city"), "feature_timestamp"),
    "forecasts": ((Column("run_id", "string"), Column("issued_at", "timestamp"), Column("feature_timestamp", "timestamp"), Column("valid_at", "timestamp"), Column("metric", "string"), Column("value", "double"), Column("model_name", "string"), Column("model_version", "string")), ("run_id", "city", "metric", "valid_at"), "issued_at"),
    "decisions": ((Column("event_id", "string"), Column("run_id", "string"), Column("occurred_at", "timestamp"), Column("agent", "string")), ("event_id", "city"), "occurred_at"),
    "llm_calls": ((Column("call_id", "string"), Column("run_id", "string"), Column("occurred_at", "timestamp"), Column("agent", "string"), Column("provider", "string"), Column("model", "string"), Column("latency_ms", "double"), Column("status", "string")), ("call_id", "city"), "occurred_at"),
    "failures": ((Column("event_id", "string"), Column("run_id", "string"), Column("occurred_at", "timestamp"), Column("component", "string"), Column("error_code", "string")), ("event_id", "city"), "occurred_at"),
    "drift_events": ((Column("event_id", "string"), Column("run_id", "string"), Column("occurred_at", "timestamp"), Column("metric", "string"), Column("drift_type", "string"), Column("score", "double"), Column("threshold", "double"), Column("sample_count", "bigint")), ("event_id", "city"), "occurred_at"),
    "graph_states": ((Column("state_id", "string"), Column("graph_id", "string"), Column("run_id", "string"), Column("occurred_at", "timestamp"), Column("revision", "bigint"), Column("parent_state_id", "string", True)), ("graph_id", "revision", "city"), "occurred_at"),
}


def schema_for(kind: str, *, settings: Settings, mode: str) -> TableSchema:
    if mode not in {"live", "fixtures"} or kind not in SPECS:
        raise StorageError("invalid_schema", "Storage requires a known table and explicit live or fixture mode.")
    columns, keys, event_time = SPECS[kind]
    if kind == "hourly_features":
        columns += tuple(Column(name, "double", True) for name in feature_names())
    return TableSchema(name=f"{settings.feature_store_prefix}_{kind}_{mode}", version=settings.feature_store_version,
                       columns=BASE + columns, primary_key=keys + ("content_hash",), event_time=event_time,
                       description=f"AgentWeather {kind}; {mode}; immutable snapshots, UTC, null means unknown.")
