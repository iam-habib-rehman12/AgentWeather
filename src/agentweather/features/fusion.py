"""Fuse source samples on a UTC grid without using later-arriving inputs."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math

from agentweather.config import Settings
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FusedHour, ValueQuality
from agentweather.ingestion.models import CollectionRecord
from agentweather.metrics import Metric

HOUR = timedelta(hours=1)
PRIORITY = {
    Metric.AQI: ("aqicn", "historical_archive"),
    Metric.TEMPERATURE: ("openweather_weather", "aqicn", "historical_archive"),
    Metric.PRECIPITATION: ("openweather_weather", "aqicn", "historical_archive"),
    Metric.RAIN_PROBABILITY: ("openweather_weather", "aqicn", "historical_archive"),
    Metric.HUMIDITY: ("openweather_weather", "aqicn", "historical_archive"),
    Metric.UV: ("openweather_weather", "aqicn", "historical_archive"),
    Metric.WIND_SPEED: ("openweather_weather", "aqicn", "historical_archive"),
    Metric.WIND_DIRECTION: ("openweather_weather", "aqicn", "historical_archive"),
}
INTERVAL_METRICS = {Metric.PRECIPITATION, Metric.RAIN_PROBABILITY}

# Explicit source + units: never merge AQI subindices with pollutant concentrations.
# Fixed columns ensure appending a future record cannot change an earlier schema.
AUXILIARY_SPECS = {
    **{f"openweather_air__{key}_ug_m3": ("openweather_air", "pollutant", key)
       for key in ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3")},
    **{f"aqicn__{key}_individual_aqi": ("aqicn", "pollutant", key)
       for key in ("pm25", "pm10", "no2", "so2", "co", "o3", "no", "nh3")},
    **{f"openweather_weather__{key}": ("openweather_weather", "auxiliary", key)
       for key in ("rain_rate_mm_per_hour", "snow_rate_mm_per_hour")},
    "openweather_weather__pressure_hpa": ("openweather_weather", "auxiliary", "pressure"),
    "openweather_weather__feels_like_c": ("openweather_weather", "auxiliary", "feels_like"),
    "aqicn__pressure_hpa": ("aqicn", "auxiliary", "pressure"),
}


def utc(value: datetime, *, hour_boundary: bool = False) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamps must include a timezone.")
    value = value.astimezone(timezone.utc)
    if hour_boundary and (value.minute or value.second or value.microsecond):
        raise ValueError("Grid bounds must be UTC hour boundaries.")
    return value


def floor_hour(value: datetime) -> datetime:
    return utc(value).replace(minute=0, second=0, microsecond=0)


def ceil_hour(value: datetime) -> datetime:
    floor = floor_hour(value)
    return floor if utc(value) == floor else floor + HOUR


@dataclass(frozen=True)
class Sample:
    record: CollectionRecord
    measurement_at: datetime
    available_at: datetime
    fingerprint: str


def _samples(records, settings, mode, as_of):
    excluded = Counter()
    events = {}
    for record in records:
        observation = record.observation
        if record.mode != mode:
            excluded["mode_mismatch"] += 1
        elif record.city != settings.city or (observation and observation.city != settings.city):
            excluded["city_mismatch"] += 1
        elif record.status != "ok":
            excluded[f"status_{record.status}"] += 1
        elif observation is None:
            excluded["observation_missing"] += 1
        elif observation.source != record.source:
            excluded["source_mismatch"] += 1
        else:
            available = max(record.received_at, observation.received_at)
            measured = observation.source_observed_at
            if measured > available:
                excluded["future_timestamp"] += 1
                continue
            if available > as_of or measured > as_of:
                excluded["after_as_of"] += 1
                continue
            # Keep A -> B -> A revisions. Dedup only identical events at the same
            # availability time; multiple polls never create multiple hourly values.
            content = observation.model_dump(mode="json", exclude={"received_at"})
            fingerprint = sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()
            identity = (record.source, measured, available, fingerprint)
            sample = Sample(record, measured, available, fingerprint)
            previous = events.get(identity)
            if previous is not None:
                excluded["duplicate_event"] += 1
            if previous is None or record.run_id < previous.record.run_id:
                events[identity] = sample
    return sorted(events.values(), key=lambda item: (item.available_at, item.measurement_at, item.fingerprint)), dict(excluded)


def _metric_value(sample: Sample, metric: Metric):
    if sample.record.source not in PRIORITY[metric]:
        return None
    observation = sample.record.observation
    if metric == Metric.AQI and observation.aqi_standard != "US_EPA":
        return None
    return observation.measurements.get(metric)


def _choose_current(samples, metric, hour):
    candidates = [sample for sample in samples if _metric_value(sample, metric) is not None
                  and (metric not in INTERVAL_METRICS or sample.measurement_at == hour)]
    if not candidates:
        return None
    ranks = {source: index for index, source in enumerate(PRIORITY[metric])}
    best_rank = min(ranks[item.record.source] for item in candidates)
    return max((item for item in candidates if ranks[item.record.source] == best_rank),
               key=lambda item: (item.measurement_at, item.available_at, item.fingerprint))


def _quality(sample, hour, status):
    if sample is None:
        return ValueQuality(status="missing", reason="no_eligible_measurement")
    return ValueQuality(status=status, source=sample.record.source, run_id=sample.record.run_id,
                        measurement_at=sample.measurement_at, received_at=sample.available_at,
                        age_hours=(hour - sample.measurement_at).total_seconds() / 3600,
                        reason="bounded_forward_fill" if status == "carried" else None)


def _drop_undefined_direction(values, quality):
    if values.get(Metric.WIND_SPEED) is None or values[Metric.WIND_SPEED] == 0:
        values[Metric.WIND_DIRECTION] = None
        quality[Metric.WIND_DIRECTION] = ValueQuality(status="missing", reason="wind_calm_or_speed_unknown")


def _auxiliary_value(sample, spec):
    source, category, key = spec
    if sample.record.source != source:
        return None
    observation = sample.record.observation
    if category == "pollutant":
        expected_unit = "ug/m3" if source == "openweather_air" else "individual_AQI"
        if observation.pollutant_unit != expected_unit:
            return None
        value = observation.pollutant_values.get(key)
    else:
        value = observation.auxiliary.get(key)
    return value if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) else None


def fuse_records(
    records: list[CollectionRecord],
    *,
    settings: Settings,
    mode: str,
    as_of: datetime,
    start: datetime | None = None,
    end: datetime | None = None,
) -> tuple[list[FusedHour], dict[str, int]]:
    """Build one city/hour row with causal inputs and unimputed observations.

    Receipts after hour t cannot affect input t. Retrospective measured values
    available by as_of are kept separately for future +24h label construction.
    """
    if mode not in {"live", "fixtures"}:
        raise ValueError("Mode must be live or fixtures.")
    as_of = utc(as_of)
    if start is not None:
        start = utc(start, hour_boundary=True)
    end = utc(end, hour_boundary=True) if end is not None else floor_hour(as_of)
    if end > floor_hour(as_of):
        raise ValueError("End must not be after the as_of hour.")
    samples, excluded = _samples(records, settings, mode, as_of)
    if start is None:
        if not samples:
            return [], excluded
        start = min(ceil_hour(item.measurement_at) for item in samples)
    if start > end:
        raise ValueError("Start must not be after end.")
    grid_hours = int((end - start) / HOUR) + 1
    if grid_hours > settings.feature_max_grid_hours:
        raise ValueError("Requested hourly grid exceeds feature_max_grid_hours.")
    buckets = defaultdict(list)
    for sample in samples:
        buckets[ceil_hour(sample.measurement_at)].append(sample)
    rows, active, cursor = [], [], 0
    carry_limit = min(settings.feature_max_carry_hours, settings.source_max_age_seconds / 3600)
    active_lookback = max(1, carry_limit)
    for index in range(grid_hours):
        hour = start + index * HOUR
        while cursor < len(samples) and samples[cursor].available_at <= hour:
            active.append(samples[cursor])
            cursor += 1
        active = [sample for sample in active if (hour - sample.measurement_at).total_seconds() <= active_lookback * 3600
                  and (hour - sample.measurement_at).total_seconds() <= settings.source_max_age_seconds]
        current = [sample for sample in active if hour - HOUR < sample.measurement_at <= hour]
        observed_candidates = buckets[hour]
        observed_values, observed_quality, feature_values, feature_quality = {}, {}, {}, {}
        for metric in Metric:
            sample = _choose_current(observed_candidates, metric, hour)
            observed_values[metric] = _metric_value(sample, metric) if sample else None
            observed_quality[metric] = _quality(sample, hour, "observed")
            sample = _choose_current(current, metric, hour)
            status = "observed"
            if sample is None and metric not in INTERVAL_METRICS:
                older = [item for item in active if _metric_value(item, metric) is not None
                         and 0 <= (hour - item.measurement_at).total_seconds() / 3600 <= carry_limit]
                if older:
                    ranks = {source: rank for rank, source in enumerate(PRIORITY[metric])}
                    # Prefer freshest eligible old sample; priority breaks time ties.
                    sample = max(older, key=lambda item: (item.measurement_at, -ranks[item.record.source],
                                                         item.available_at, item.fingerprint))
                    status = "carried"
            feature_values[metric] = _metric_value(sample, metric) if sample else None
            feature_quality[metric] = _quality(sample, hour, status)
        _drop_undefined_direction(feature_values, feature_quality)
        _drop_undefined_direction(observed_values, observed_quality)
        auxiliary, auxiliary_quality = {}, {}
        for name, spec in AUXILIARY_SPECS.items():
            candidates = [sample for sample in active if _auxiliary_value(sample, spec) is not None
                          and (hour - sample.measurement_at).total_seconds() / 3600 <= max(1, carry_limit)]
            fresh = [sample for sample in candidates if sample.measurement_at > hour - HOUR]
            eligible = fresh or [sample for sample in candidates
                                 if (hour - sample.measurement_at).total_seconds() / 3600 <= carry_limit]
            sample = max(eligible, key=lambda item: (item.measurement_at, item.available_at, item.fingerprint)) if eligible else None
            auxiliary[name] = _auxiliary_value(sample, spec) if sample else None
            auxiliary_quality[name] = _quality(sample, hour, "observed" if fresh else "carried")
        observation = HourlyObservation(city=settings.city, observed_at=hour,
                                        **{metric.value: value for metric, value in observed_values.items()},
                                        sources={metric: quality.source for metric, quality in observed_quality.items()
                                                 if quality.source is not None})
        rows.append(FusedHour(city=settings.city, hour=hour, observed=observation,
                              feature_values=feature_values, quality=feature_quality,
                              observation_quality=observed_quality, auxiliary_values=auxiliary,
                              auxiliary_quality=auxiliary_quality))
    return rows, excluded
