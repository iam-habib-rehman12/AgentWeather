"""Causal transformations of already fused, receipt-checked hourly inputs.

Retrospective observations are preserved in output rows for target creation but
never participate in feature calculations. Missing inputs remain missing; every
rolling statistic reports its number of available samples.
"""

from calendar import isleap
from datetime import timedelta
from math import atan2, cos, hypot, isclose, pi, radians, sin
from statistics import fmean, pstdev
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agentweather.features.models import FeatureRow, FusedHour, ValueQuality
from agentweather.metrics import METRIC_SPECS, Metric


def _validate_hours(hours: list[FusedHour]) -> None:
    expected_metrics = set(Metric)
    for index, row in enumerate(hours):
        if set(row.feature_values) != expected_metrics or set(row.quality) != expected_metrics:
            raise ValueError("Every hour must provide input values and quality for all eight metrics.")
        if row.observed.city != row.city or row.observed.observed_at != row.hour:
            raise ValueError("Observation city and hour must match the fused row.")
        if index:
            if row.city != hours[0].city:
                raise ValueError("Hourly inputs must belong to one city.")
            if row.hour - hours[index - 1].hour != timedelta(hours=1):
                raise ValueError("Hourly inputs must be ordered, unique and consecutive.")
        for metric, value in row.feature_values.items():
            quality = row.quality[metric]
            if (value is None) != (quality.status == "missing"):
                raise ValueError("Input missingness and quality status must agree.")
            if quality.measurement_at is not None and quality.measurement_at > row.hour:
                raise ValueError("Features must not use measurements from a later hour.")
            if quality.received_at is not None and quality.received_at > row.hour:
                raise ValueError("Features must not use data received after the feature hour.")
            if value is None:
                continue
            spec = METRIC_SPECS[metric]
            if spec.minimum is not None and value < spec.minimum:
                raise ValueError(f"{metric.value} is below its canonical minimum.")
            if spec.maximum is not None and (
                value >= spec.maximum if spec.maximum_exclusive else value > spec.maximum
            ):
                raise ValueError(f"{metric.value} is above its canonical maximum.")
        for name, value in row.auxiliary_values.items():
            quality = row.auxiliary_quality.get(name)
            if quality is None:
                continue
            if (value is None) != (quality.status == "missing"):
                raise ValueError("Auxiliary input missingness and quality status must agree.")
            if (quality.measurement_at is not None and quality.measurement_at > row.hour) or (
                quality.received_at is not None and quality.received_at > row.hour
            ):
                raise ValueError("Auxiliary features must not use data unavailable at the feature hour.")


def _clear_undefined_direction(hours: list[FusedHour]) -> list[FusedHour]:
    """Protect direct callers that supplied a heading for calm or unknown wind."""
    normalized = []
    for row in hours:
        speed = row.feature_values.get(Metric.WIND_SPEED)
        direction = row.feature_values.get(Metric.WIND_DIRECTION)
        if direction is not None and (speed is None or speed == 0):
            values = dict(row.feature_values)
            values[Metric.WIND_DIRECTION] = None
            quality = dict(row.quality)
            quality[Metric.WIND_DIRECTION] = ValueQuality(
                status="missing", reason="direction_undefined_without_nonzero_speed",
            )
            row = row.model_copy(update={"feature_values": values, "quality": quality})
        normalized.append(row)
    return normalized


def _circular_statistics(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_sin = fmean(sin(radians(value)) for value in values)
    mean_cos = fmean(cos(radians(value)) for value in values)
    resultant = min(1.0, hypot(mean_sin, mean_cos))
    # With cancelling/opposing headings, an arbitrary atan2 result has no meaning.
    if resultant <= 1e-12:
        return None, resultant
    direction = (atan2(mean_sin, mean_cos) * 180 / pi) % 360
    if isclose(direction, 360, abs_tol=1e-10) or isclose(direction, 0, abs_tol=1e-10):
        direction = 0.0
    return direction, resultant


def _calendar_features(row: FusedHour, display_timezone: ZoneInfo) -> dict[str, float]:
    local = row.hour.astimezone(display_timezone)
    hour_fraction = local.hour + local.minute / 60 + local.second / 3600
    dayofyear = local.timetuple().tm_yday
    year_days = 366 if isleap(local.year) else 365
    hour_angle = 2 * pi * hour_fraction / 24
    year_angle = 2 * pi * (dayofyear - 1) / year_days
    return {
        "hour": float(local.hour),
        "day": float(local.day),
        "month": float(local.month),
        "dayofweek": float(local.weekday()),
        "dayofyear": float(dayofyear),
        "hour_sin": sin(hour_angle),
        "hour_cos": cos(hour_angle),
        "dayofyear_sin": sin(year_angle),
        "dayofyear_cos": cos(year_angle),
    }


def engineer_hours(
    hours: list[FusedHour],
    *,
    timezone_name: str = "Asia/Karachi",
    rolling_windows: tuple[int, ...] = (3, 6, 24),
) -> list[FeatureRow]:
    """Add causal calendar, quality, lag, change and rolling features.

    A rolling window of N includes the current hour and up to N-1 previous
    consecutive hours. Missing samples are excluded from statistics, never
    replaced with zeros. Population standard deviation is zero for one sample.
    Wind direction remains in feature_values for inspection; model features use
    sine/cosine, shortest angular change, circular means and resultant lengths.
    Auxiliary values and their causal statistics use source-qualified names.
    Invalid headings for calm/unknown speed are cleared in the copied output;
    original fused objects and retrospective observations remain untouched.
    """
    try:
        display_timezone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        raise ValueError("timezone_name must be a valid IANA timezone.") from None
    if not rolling_windows or any(
        isinstance(window, bool) or not isinstance(window, int) or window <= 0
        for window in rolling_windows
    ) or len(set(rolling_windows)) != len(rolling_windows):
        raise ValueError("rolling_windows must contain unique positive integers.")
    hours = _clear_undefined_direction(hours)
    _validate_hours(hours)

    output = []
    for index, row in enumerate(hours):
        features: dict[str, float | None] = _calendar_features(row, display_timezone)
        previous = hours[index - 1] if index else None
        for metric in Metric:
            name = metric.value
            current = row.feature_values[metric]
            lag = previous.feature_values[metric] if previous else None
            quality = row.quality[metric]
            features[f"{name}__missing"] = float(current is None)
            features[f"{name}__carried"] = float(quality.status == "carried")
            features[f"{name}__age_hours"] = quality.age_hours if current is not None else None
            if metric != Metric.WIND_DIRECTION:
                features[name] = current
                features[f"{name}__lag_1h"] = lag
                features[f"{name}__change_1h"] = current - lag if current is not None and lag is not None else None
                for window in rolling_windows:
                    values = [candidate.feature_values[metric] for candidate in hours[max(0, index - window + 1):index + 1]
                              if candidate.feature_values[metric] is not None]
                    features[f"{name}__rolling_count_{window}h"] = float(len(values))
                    features[f"{name}__rolling_mean_{window}h"] = fmean(values) if values else None
                    features[f"{name}__rolling_std_{window}h"] = pstdev(values) if values else None
            else:
                features["wind_direction_sin"] = sin(radians(current)) if current is not None else None
                features["wind_direction_cos"] = cos(radians(current)) if current is not None else None
                features["wind_direction_sin__lag_1h"] = sin(radians(lag)) if lag is not None else None
                features["wind_direction_cos__lag_1h"] = cos(radians(lag)) if lag is not None else None
                features[f"{name}__change_1h"] = (current - lag + 180) % 360 - 180 if current is not None and lag is not None else None
                for window in rolling_windows:
                    values = [candidate.feature_values[metric] for candidate in hours[max(0, index - window + 1):index + 1]
                              if candidate.feature_values[metric] is not None]
                    mean, resultant = _circular_statistics(values)
                    features[f"{name}__rolling_count_{window}h"] = float(len(values))
                    features[f"{name}__circular_mean_{window}h"] = mean
                    features[f"{name}__resultant_length_{window}h"] = resultant
        # No union over future rows: later auxiliary coverage cannot alter older rows.
        for name, current in row.auxiliary_values.items():
            lag = previous.auxiliary_values.get(name) if previous else None
            quality = row.auxiliary_quality.get(name)
            auxiliary_features = {
                name: current,
                f"{name}__missing": float(current is None),
                f"{name}__carried": float(quality.status == "carried") if quality else 0.0,
                f"{name}__age_hours": quality.age_hours if current is not None and quality else None,
                f"{name}__lag_1h": lag,
                f"{name}__change_1h": current - lag if current is not None and lag is not None else None,
            }
            for window in rolling_windows:
                values = [candidate.auxiliary_values[name] for candidate in hours[max(0, index - window + 1):index + 1]
                          if candidate.auxiliary_values.get(name) is not None]
                auxiliary_features[f"{name}__rolling_count_{window}h"] = float(len(values))
                auxiliary_features[f"{name}__rolling_mean_{window}h"] = fmean(values) if values else None
                auxiliary_features[f"{name}__rolling_std_{window}h"] = pstdev(values) if values else None
            if set(features).intersection(auxiliary_features):
                raise ValueError("Source-qualified auxiliary names must not collide with derived features.")
            features.update(auxiliary_features)
        output.append(FeatureRow(**row.model_dump(), features=features))
    return output
