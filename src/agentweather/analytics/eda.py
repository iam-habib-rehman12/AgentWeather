"""Descriptive analysis of measured observations, causal inputs and target coverage.

The three views deliberately remain separate: carried features never become
measured values, and immature labels never become observed zeros. Time-lag
comparisons join exact UTC timestamps, even when the hourly grid has gaps.
"""

from collections import Counter
from datetime import timedelta
from math import atan2, cos, degrees, hypot, isfinite, log, radians, sin, sqrt
from statistics import mean, pstdev
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agentweather.analytics.models import AnalyticsError, validated_snapshots
from agentweather.backfill.models import TargetDataset
from agentweather.backfill.targets import _measured_target
from agentweather.features.models import FeatureRun
from agentweather.metrics import METRIC_SPECS, Metric


def _ratio(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def _quantile(values: list[float], fraction: float):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    result = ordered[low] * (1 - weight) + ordered[high] * weight
    return result if isfinite(result) else None


def _distribution(values: list[float]) -> dict:
    count = len(values)
    if not count:
        return {"count": 0, "status": "no_observations", "mean": None, "std": None,
                "min": None, "q25": None, "median": None, "q75": None, "max": None}
    return {"count": count, "status": "insufficient_samples" if count < 2 else "constant" if min(values) == max(values) else "ok",
            "mean": mean(values), "std": pstdev(values) if count > 1 else None,
            "min": min(values), "q25": _quantile(values, .25), "median": _quantile(values, .5),
            "q75": _quantile(values, .75), "max": max(values)}


def _circular_distribution(values: list[float]) -> dict:
    result = _distribution(values)
    result.update(mean=None, std=None, mean_direction_deg=None, resultant_length=None,
                  angular_mae_deg=None, angular_rmse_deg=None,
                  summary_kind="circular", percentiles_kind="linear_degrees")
    if not values:
        return result
    mean_sin, mean_cos = mean(sin(radians(value)) for value in values), mean(cos(radians(value)) for value in values)
    resultant = min(1.0, hypot(mean_sin, mean_cos))
    result["resultant_length"] = resultant
    if resultant <= 1e-12:
        result["status"] = "undefined_mean_direction"
        return result
    heading = degrees(atan2(mean_sin, mean_cos)) % 360
    if heading < 1e-10 or 360 - heading < 1e-10:
        heading = 0.0
    distances = [abs((value - heading + 180) % 360 - 180) for value in values]
    result.update(mean=heading, mean_direction_deg=heading,
                  std=degrees(sqrt(-2 * log(resultant))) if len(values) > 1 else None,
                  angular_mae_deg=mean(distances) if len(values) > 1 else None,
                  angular_rmse_deg=sqrt(mean(value * value for value in distances)) if len(values) > 1 else None)
    return result


def _correlation(pairs: list[tuple[float, float]]) -> dict:
    count = len(pairs)
    if count < 2:
        return {"value": None, "n_pairs": count, "status": "insufficient_samples"}
    x_values, y_values = zip(*pairs)
    if min(x_values) == max(x_values) or min(y_values) == max(y_values):
        return {"value": None, "n_pairs": count, "status": "constant_series"}
    # Scale before centering: bounded values prevent squared/cross-product
    # overflow for otherwise valid, unusually large finite measurements.
    x_scale, y_scale = max(abs(value) for value in x_values), max(abs(value) for value in y_values)
    x, y = [value / x_scale for value in x_values], [value / y_scale for value in y_values]
    x_mean, y_mean = mean(x), mean(y)
    x, y = [value - x_mean for value in x], [value - y_mean for value in y]
    denominator = sqrt(sum(value * value for value in x)) * sqrt(sum(value * value for value in y))
    if denominator == 0 or not isfinite(denominator):
        return {"value": None, "n_pairs": count, "status": "numerically_undefined"}
    coefficient = sum(a * b for a, b in zip(x, y)) / denominator
    return {"value": min(1.0, max(-1.0, coefficient)), "n_pairs": count, "status": "ok"}


def _longest_missing_run(hours: list, values: list) -> int:
    longest, current = 0, 0
    for index, (hour, value) in enumerate(zip(hours, values)):
        if index:
            current += int((hour - hours[index - 1]).total_seconds() / 3600) - 1
        if value is None:
            current += 1
            longest = max(longest, current)
        else:
            longest = max(longest, current)
            current = 0
    return longest


def _validate(features: FeatureRun, dataset: TargetDataset):
    features, dataset = validated_snapshots(features, dataset)
    try:
        display_timezone = ZoneInfo(features.timezone)
    except (ValueError, TypeError, ZoneInfoNotFoundError):
        raise AnalyticsError("invalid_input", "EDA requires a valid display timezone.") from None
    return features, dataset, display_timezone


def analyze_eda(features: FeatureRun, dataset: TargetDataset) -> dict:
    """Return finite, descriptive EDA with exact time joins and explicit coverage.

    Observed rain_probability is a binary rain/no-rain event from hourly measured
    accumulation. Provider probability can still appear in causal input coverage.
    Wind statistics are circular; correlations use separate sine/cosine columns.
    """
    features, dataset, display_timezone = _validate(features, dataset)
    hours = [row.hour for row in features.rows]
    total = len(hours)
    expected_hours = int((hours[-1] - hours[0]).total_seconds() / 3600) + 1 if hours else 0
    gap_sizes = [int((later - earlier).total_seconds() / 3600) - 1 for earlier, later in zip(hours, hours[1:])]
    measured = {metric: [] for metric in Metric}
    measured_reasons = {metric: Counter() for metric in Metric}
    measured_sources = {metric: Counter() for metric in Metric}
    for row in features.rows:
        for metric in Metric:
            source_metric = Metric.PRECIPITATION if metric == Metric.RAIN_PROBABILITY else metric
            value, quality = _measured_target(row, source_metric, row.hour, features.as_of)
            if metric == Metric.WIND_DIRECTION and value is not None:
                speed, _ = _measured_target(row, Metric.WIND_SPEED, row.hour, features.as_of)
                if speed is None or speed == 0:
                    value = None
                    measured_reasons[metric]["direction_undefined_without_nonzero_speed"] += 1
            elif metric == Metric.RAIN_PROBABILITY and value is not None:
                value = float(value > dataset.rain_event_threshold_mm)
            if value is None and quality.reason:
                measured_reasons[metric][quality.reason] += 1
            if value is not None and quality.provenance is not None:
                measured_sources[metric][quality.provenance.source] += 1
            measured[metric].append(value)

    report = {"schema_version": 1, "city": features.city, "mode": features.mode,
              "feature_run_id": features.run_id, "dataset_id": dataset.dataset_id,
              "as_of": features.as_of.isoformat(), "timezone": features.timezone,
              "availability_assumptions": list(dataset.availability_assumptions),
              "time_grid": {"start": hours[0].isoformat() if hours else None,
                            "end": hours[-1].isoformat() if hours else None,
                            "row_count": total, "expected_hours": expected_hours,
                            "gap_hours": expected_hours - total, "max_gap_hours": max(gap_sizes, default=0),
                            "gap_rate": _ratio(expected_hours - total, expected_hours)},
              "metrics": {}, "seasonality": {}, "warnings": []}
    matured = [row for row in dataset.rows if row.partition != "forecast_only"]
    for metric in Metric:
        values = measured[metric]
        known = [value for value in values if value is not None]
        input_values = [row.feature_values[metric] for row in features.rows]
        input_quality = Counter(row.quality[metric].status for row in features.rows)
        input_sources = Counter(row.quality[metric].source for row in features.rows if row.feature_values[metric] is not None)
        label_values = [row.targets[metric] for row in matured]
        label_count = sum(value is not None for value in label_values)
        label_statuses = Counter(row.target_quality[metric].status for row in dataset.rows)
        label_reasons = Counter(row.target_quality[metric].reason or "unspecified" for row in matured if row.targets[metric] is None)
        observed_count = len(known)
        input_count = sum(value is not None for value in input_values)
        report["metrics"][metric.value] = {
            "label": METRIC_SPECS[metric].label, "unit": "binary event" if metric == Metric.RAIN_PROBABILITY else METRIC_SPECS[metric].unit,
            "observed_definition": "rain/no-rain from measured hourly accumulation" if metric == Metric.RAIN_PROBABILITY else "measured observation known by dataset cutoff",
            "distribution": _circular_distribution(known) if metric == Metric.WIND_DIRECTION else _distribution(known),
            "observed_coverage": {"available_count": observed_count, "missing_count": total - observed_count,
                                  "missing_rate": _ratio(total - observed_count, total),
                                  "grid_missing_count": expected_hours - observed_count,
                                  "grid_missing_rate": _ratio(expected_hours - observed_count, expected_hours),
                                  "max_missing_run_hours": _longest_missing_run(hours, values),
                                  "excluded_reasons": dict(sorted(measured_reasons[metric].items()))},
            "input_coverage": {"available_count": input_count, "missing_count": total - input_count,
                               "missing_rate": _ratio(total - input_count, total),
                               "grid_missing_rate": _ratio(expected_hours - input_count, expected_hours),
                               "max_missing_run_hours": _longest_missing_run(hours, input_values),
                               "quality_counts": {status: input_quality[status] for status in ("observed", "carried", "missing")},
                               "source_counts": dict(sorted(input_sources.items()))},
            "label_coverage": {"origin_count": len(dataset.rows), "matured_origin_count": len(matured),
                               "available_count": label_count, "missing_count": len(matured) - label_count,
                               "missing_rate": _ratio(len(matured) - label_count, len(matured)),
                               "not_matured_count": len(dataset.rows) - len(matured),
                               "status_counts": {status: label_statuses[status] for status in ("observed", "missing", "not_matured")},
                               "missing_reasons": dict(sorted(label_reasons.items()))},
            "source_counts": dict(sorted(measured_sources[metric].items())),
        }

        grouped = {"local_hour": {}, "dayofweek": {}, "month": {}}
        calendar_counts = {"local_hour": Counter(), "dayofweek": Counter(), "month": Counter()}
        for hour, value in zip(hours, values):
            local = hour.astimezone(display_timezone)
            keys = {"local_hour": local.hour, "dayofweek": local.weekday(), "month": local.month}
            for group, key in keys.items():
                key = str(key)
                calendar_counts[group][key] += 1
                grouped[group].setdefault(key, [])
                if value is not None:
                    grouped[group][key].append(value)
        summaries = {}
        for group, buckets in grouped.items():
            summaries[group] = [{"bucket": int(key), "row_count": calendar_counts[group][key],
                                 "missing_count": calendar_counts[group][key] - len(bucket_values),
                                 "distribution": _circular_distribution(bucket_values) if metric == Metric.WIND_DIRECTION else _distribution(bucket_values)}
                                for key, bucket_values in sorted(buckets.items(), key=lambda item: int(item[0]))]
        if metric == Metric.WIND_DIRECTION:
            lag_series = {"sin": {hour: sin(radians(value)) if value is not None else None for hour, value in zip(hours, values)},
                          "cos": {hour: cos(radians(value)) if value is not None else None for hour, value in zip(hours, values)}}
        else:
            lag_series = {"value": dict(zip(hours, values))}
        autocorrelations = {}
        for lag in (24, 168):
            autocorrelations[str(lag)] = {}
            for name, series in lag_series.items():
                pairs = []
                for hour, value in series.items():
                    try:
                        earlier = series.get(hour - timedelta(hours=lag))
                    except OverflowError:
                        earlier = None
                    if value is not None and earlier is not None:
                        pairs.append((earlier, value))
                autocorrelations[str(lag)][name] = _correlation(pairs)
        summaries["autocorrelation"] = autocorrelations
        observed_local = [hour.astimezone(display_timezone) for hour, value in zip(hours, values) if value is not None]
        observed_days = {hour.date() for hour in observed_local}
        observed_months = {hour.month for hour in observed_local}
        observed_hours_of_day = {hour.hour for hour in observed_local}
        summaries["support"] = {
            "measured_hours": len(known), "observed_local_days": len(observed_days),
            "observed_months_of_year": sorted(observed_months),
            "observed_hours_of_day": sorted(observed_hours_of_day),
            "daily_weekly_status": "limited" if len(known) < 24 * 14 or len(observed_days) < 14 or len(observed_hours_of_day) < 24 else "descriptive_only",
            "annual_status": "limited" if len(known) < 24 * 365 or len(observed_months) < 12 else "descriptive_only",
        }
        summaries["definition"] = "calendar groups are descriptive sample summaries; lag joins use exact UTC timestamps"
        report["seasonality"][metric.value] = summaries

    correlation_columns = [metric.value for metric in Metric if metric != Metric.WIND_DIRECTION] + ["wind_direction_sin", "wind_direction_cos"]
    series_columns = {metric.value: values for metric, values in measured.items() if metric != Metric.WIND_DIRECTION}
    direction_values = measured[Metric.WIND_DIRECTION]
    series_columns["wind_direction_sin"] = [sin(radians(value)) if value is not None else None for value in direction_values]
    series_columns["wind_direction_cos"] = [cos(radians(value)) if value is not None else None for value in direction_values]
    matrix, pair_counts, statuses = {}, {}, {}
    for left in correlation_columns:
        matrix[left], pair_counts[left], statuses[left] = {}, {}, {}
        for right in correlation_columns:
            paired = [(a, b) for a, b in zip(series_columns[left], series_columns[right]) if a is not None and b is not None]
            result = _correlation(paired)
            matrix[left][right], pair_counts[left][right], statuses[left][right] = result["value"], result["n_pairs"], result["status"]
    report["correlations"] = {"method": "Pearson, pairwise measured observations", "columns": correlation_columns,
                              "matrix": matrix, "pair_counts": pair_counts, "statuses": statuses}
    feature_columns = sorted(features.rows[0].features) if features.rows else []
    column_reports = {}
    for name in feature_columns:
        values = [row.features[name] for row in features.rows]
        known = [value for value in values if value is not None]
        column_reports[name] = {"available_count": len(known), "missing_count": total - len(known),
                                "missing_rate": _ratio(total - len(known), total),
                                "constant": bool(known) and min(known) == max(known),
                                "all_missing": not known}
    all_missing = [name for name, item in column_reports.items() if item["all_missing"]]
    constant = [name for name, item in column_reports.items() if item["constant"]]
    report["feature_missingness"] = {"column_count": len(feature_columns), "columns": column_reports,
                                     "all_missing_columns": all_missing, "all_missing_count": len(all_missing),
                                     "constant_columns": constant, "constant_count": len(constant)}
    report["series"] = [{"hour": hour.isoformat(), "local_hour": hour.astimezone(display_timezone).isoformat(),
                          "values": {metric.value: measured[metric][index] for metric in Metric}}
                         for index, hour in enumerate(hours)]
    if not total:
        report["warnings"].append("No hourly observations are present; descriptive statistics are unavailable.")
    local_times = [hour.astimezone(display_timezone) for hour in hours]
    local_days = {hour.date() for hour in local_times}
    local_hours = {hour.hour for hour in local_times}
    if total < 24 * 14 or len(local_days) < 14 or len(local_hours) < 24:
        report["warnings"].append("Fewer than 14 days of hourly sample support are represented; daily and weekly patterns have limited support.")
    months = {hour.month for hour in local_times}
    if len(months) < 12 or total < 24 * 365 or expected_hours < 24 * 365:
        report["warnings"].append("Less than a full year of month coverage is present; monthly groups do not establish annual seasonality.")
    if features.mode == "fixtures":
        report["warnings"].append("Synthetic observations are format checks and cannot establish real Karachi weather patterns or model performance.")
    if dataset.availability_assumptions:
        report["warnings"].append("Historical publication availability includes explicitly recorded assumptions.")
    report["warnings"].append("This EDA describes observations up to the dataset cutoff; it does not fit preprocessing or use validation data for training.")
    return report
