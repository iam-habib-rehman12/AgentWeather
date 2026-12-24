"""Exact 24-hour joins against measured, matured observations only."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from uuid import NAMESPACE_URL, uuid5

from agentweather.backfill.models import TargetDataset, TargetQuality, TargetRow
from agentweather.features.models import FeatureRow, FeatureRun
from agentweather.metrics import Metric

HORIZON = timedelta(hours=24)
HOUR = timedelta(hours=1)
KNOWN_SOURCES = {"openweather_weather", "openweather_air", "aqicn", "historical_archive"}


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Target cutoff must include a timezone.")
    return value.astimezone(timezone.utc)


def _validate_inputs(feature_run: FeatureRun, as_of: datetime) -> None:
    if feature_run.schema_version != 1:
        raise ValueError("Unsupported feature snapshot schema.")
    metrics = set(Metric)
    previous = None
    feature_keys = None
    for row in feature_run.rows:
        if row.city != feature_run.city or row.observed.city != row.city or row.observed.observed_at != row.hour:
            raise ValueError("Feature and observation city/hour identities must match.")
        if row.hour > as_of:
            raise ValueError("Input feature hours must not be after the target cutoff.")
        if previous is not None and row.hour <= previous:
            raise ValueError("Feature hours must be ordered and unique; gaps are allowed.")
        previous = row.hour
        if feature_keys is None:
            feature_keys = set(row.features)
        elif feature_keys != set(row.features):
            raise ValueError("All rows must use the same feature schema.")
        if set(row.feature_values) != metrics or set(row.quality) != metrics:
            raise ValueError("Input value and quality mappings must cover all metrics.")
        for metric, value in row.feature_values.items():
            quality = row.quality[metric]
            if (value is None) != (quality.status == "missing"):
                raise ValueError("Input values and missingness flags must agree.")
            if value is not None and (
                quality.source is None or quality.measurement_at is None or quality.received_at is None
            ):
                raise ValueError("Available feature inputs require source and availability provenance.")
            if (quality.measurement_at is not None and quality.measurement_at > row.hour) or (
                quality.received_at is not None and quality.received_at > row.hour
            ):
                raise ValueError("Features must not use measurements or receipts after their hour.")
        for name, value in row.auxiliary_values.items():
            quality = row.auxiliary_quality.get(name)
            if value is not None and (quality is None or quality.measurement_at is None or quality.received_at is None):
                raise ValueError("Auxiliary inputs require availability provenance.")
            if quality is not None and (
                (quality.measurement_at is not None and quality.measurement_at > row.hour)
                or (quality.received_at is not None and quality.received_at > row.hour)
            ):
                raise ValueError("Auxiliary inputs must be available by their feature hour.")


def _measured_target(row: FeatureRow | None, metric: Metric, valid_at: datetime, as_of: datetime):
    if row is None:
        return None, TargetQuality(status="missing", reason="target_hour_missing")
    value = getattr(row.observed, metric.value)
    provenance = row.observation_quality.get(metric)
    if value is None:
        return None, TargetQuality(status="missing", reason="observation_missing", provenance=provenance)
    reason = None
    if provenance is None or provenance.status != "observed":
        reason = "target_not_measured"
    elif provenance.source not in KNOWN_SOURCES or provenance.measurement_at is None or provenance.received_at is None:
        reason = "target_provenance_missing"
    elif row.observed.sources.get(metric) != provenance.source:
        reason = "source_provenance_mismatch"
    elif not valid_at - HOUR < provenance.measurement_at <= valid_at:
        reason = "target_measurement_outside_hour"
    elif metric == Metric.PRECIPITATION and provenance.measurement_at != valid_at:
        reason = "precipitation_interval_mismatch"
    elif provenance.received_at < provenance.measurement_at:
        reason = "invalid_receipt_time"
    elif provenance.received_at > as_of:
        reason = "observation_not_available_at_cutoff"
    elif metric == Metric.AQI and (
        row.observed.aqi_standard != "US_EPA" or provenance.source not in {"aqicn", "historical_archive"}
    ):
        reason = "aqi_scale_unverified"
    if reason is not None:
        return None, TargetQuality(status="missing", reason=reason, provenance=provenance)
    return value, TargetQuality(status="observed", provenance=provenance)


def build_targets(
    feature_run: FeatureRun,
    *,
    as_of: datetime | None = None,
    rain_event_threshold_mm: float = 0,
    availability_assumptions: list[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> TargetDataset:
    """Join y(t+24h) by exact city/hour while retaining gaps and future inputs.

    Missing/imputed/late observations never become truth. The probability output
    learns an observed rain/no-rain event, not a shifted provider forecast value.
    Optional start/end filter feature origins only; target lookup retains all
    supplied rows so a +24h observation beyond the exported end remains usable.
    The newest 24 hourly inputs are forecast_only when their valid times are
    after as_of; older gaps remain distinguishable as unlabelled/partial rows.
    """
    if isinstance(rain_event_threshold_mm, bool) or not isinstance(rain_event_threshold_mm, (int, float)):
        raise ValueError("Rain event threshold must be a finite nonnegative amount.")
    if not math.isfinite(rain_event_threshold_mm) or rain_event_threshold_mm < 0:
        raise ValueError("Rain event threshold must be a finite nonnegative amount.")
    rain_event_threshold_mm = float(rain_event_threshold_mm)
    cutoff = _utc(as_of if as_of is not None else feature_run.as_of)
    _validate_inputs(feature_run, cutoff)
    boundary = cutoff.replace(minute=0, second=0, microsecond=0)
    for name, value in (("start", start), ("end", end)):
        if value is not None:
            value = _utc(value)
            if value.minute or value.second or value.microsecond:
                raise ValueError("Origin bounds must be UTC hour boundaries.")
            if value > boundary:
                raise ValueError("Origin bounds must not be after the cutoff hour.")
            if name == "start":
                start = value
            else:
                end = value
    if start is not None and end is not None and start > end:
        raise ValueError("Origin start must not be after end.")
    by_hour = {(row.city, row.hour): row for row in feature_run.rows}
    rows = []
    for source_row in feature_run.rows:
        if (start is not None and source_row.hour < start) or (end is not None and source_row.hour > end):
            continue
        valid_at = source_row.hour + HORIZON
        values, quality = {}, {}
        target_hour = by_hour.get((source_row.city, valid_at))
        if valid_at > cutoff:
            values = {metric: None for metric in Metric}
            quality = {metric: TargetQuality(status="not_matured", reason="valid_time_after_cutoff",
                                             derived_from="precipitation_mm" if metric == Metric.RAIN_PROBABILITY else None)
                       for metric in Metric}
            partition = "forecast_only"
        else:
            for metric in Metric:
                label_metric = Metric.PRECIPITATION if metric == Metric.RAIN_PROBABILITY else metric
                value, provenance = _measured_target(target_hour, label_metric, valid_at, cutoff)
                if metric == Metric.RAIN_PROBABILITY:
                    value = float(value > rain_event_threshold_mm) if value is not None else None
                    provenance = provenance.model_copy(update={"derived_from": Metric.PRECIPITATION.value})
                values[metric], quality[metric] = value, provenance
            available = sum(value is not None for value in values.values())
            partition = "labelled" if available == len(Metric) else "partial" if available else "unlabelled"
        identity = f"agentweather:target-row:v1:{source_row.city}:{source_row.hour.isoformat()}:{valid_at.isoformat()}"
        rows.append(TargetRow(row_id=str(uuid5(NAMESPACE_URL, identity)), city=source_row.city,
                              feature_timestamp=source_row.hour, valid_at=valid_at, partition=partition,
                              features=dict(source_row.features), targets=values, target_quality=quality))
    assumptions = sorted(set(availability_assumptions or []))
    # Omit a transient feature snapshot UUID from semantic identity. Backfill
    # orchestration assigns stable feature IDs while this field preserves linkage.
    content = {"schema_version": 1, "city": feature_run.city, "mode": feature_run.mode,
               "as_of": cutoff.isoformat(), "horizon_hours": 24,
               "rain_event_threshold_mm": rain_event_threshold_mm,
               "rows": [row.model_dump(mode="json") for row in rows],
               "availability_assumptions": assumptions}
    digest = sha256(json.dumps(content, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
    return TargetDataset(dataset_id=str(uuid5(NAMESPACE_URL, f"agentweather:target-dataset:v1:{digest}")),
                         city=feature_run.city, mode=feature_run.mode, as_of=cutoff,
                         feature_run_id=feature_run.run_id, rain_event_threshold_mm=rain_event_threshold_mm,
                         rows=rows, availability_assumptions=assumptions)
