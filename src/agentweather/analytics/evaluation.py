"""Fixed chronological windows and a causal, exact daily-persistence baseline."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from math import floor, isfinite, sqrt
import warnings

from pydantic import ValidationError

from agentweather.analytics.models import AnalyticsError, validated_snapshots
from agentweather.backfill.models import TargetDataset
from agentweather.backfill.targets import KNOWN_SOURCES
from agentweather.features.models import FeatureRun
from agentweather.metrics import METRIC_SPECS, Metric

HOUR = timedelta(hours=1)
HORIZON = timedelta(hours=24)


def _validated_dataset(dataset: TargetDataset) -> TargetDataset:
    try:
        dataset = TargetDataset.model_validate(dataset.model_dump(mode="json"))
    except (AttributeError, ValidationError, TypeError, ValueError, OverflowError):
        raise AnalyticsError("invalid_dataset", "Evaluation requires a validated 24-hour target dataset.") from None
    previous, identities = None, set()
    for row in dataset.rows:
        try:
            expected_valid_at = row.feature_timestamp + HORIZON
        except OverflowError:
            raise AnalyticsError("invalid_dataset", "The 24-hour valid time must fit within the supported timestamp range.") from None
        if (row.city != dataset.city or row.valid_at != expected_valid_at
                or row.feature_timestamp.minute or row.feature_timestamp.second or row.feature_timestamp.microsecond
                or row.feature_timestamp > dataset.as_of
                or previous is not None and row.feature_timestamp <= previous
                or row.row_id in identities):
            raise AnalyticsError("invalid_dataset", "Target rows must have unique ordered city/hour identities and exact 24-hour valid times.")
        previous = row.feature_timestamp
        identities.add(row.row_id)
        if set(row.targets) != set(Metric) or set(row.target_quality) != set(Metric):
            raise AnalyticsError("invalid_dataset", "Targets and label quality must cover all eight output fields.")
        available = sum(value is not None for value in row.targets.values())
        expected = "forecast_only" if row.valid_at > dataset.as_of else "labelled" if available == len(Metric) else "partial" if available else "unlabelled"
        if row.partition != expected or expected == "forecast_only" and available:
            raise AnalyticsError("invalid_dataset", "Target partitions must agree with the cutoff and measured label coverage.")
        for metric, value in row.targets.items():
            quality = row.target_quality[metric]
            if value is None:
                status = "not_matured" if expected == "forecast_only" else "missing"
                if quality.status != status:
                    raise AnalyticsError("invalid_dataset", "Missing label values must have matching availability status.")
            elif (quality.status != "observed" or quality.provenance is None
                  or quality.provenance.status != "observed" or quality.provenance.received_at is None
                  or quality.provenance.measurement_at is None
                  or quality.provenance.source not in KNOWN_SOURCES
                  or not row.valid_at - HOUR < quality.provenance.measurement_at <= row.valid_at
                  or quality.provenance.received_at < quality.provenance.measurement_at
                  or quality.provenance.received_at > dataset.as_of):
                raise AnalyticsError("invalid_dataset", "Eligible labels require measured provenance known by the dataset cutoff.")
            if value is not None:
                spec = METRIC_SPECS[metric]
                if ((spec.minimum is not None and value < spec.minimum)
                        or spec.maximum is not None and (value >= spec.maximum if spec.maximum_exclusive else value > spec.maximum)
                        or metric in {Metric.PRECIPITATION, Metric.RAIN_PROBABILITY} and quality.provenance.measurement_at != row.valid_at
                        or metric == Metric.RAIN_PROBABILITY and (value not in {0.0, 1.0} or quality.derived_from != "precipitation_mm")
                        or metric == Metric.AQI and quality.provenance.source not in {"aqicn", "historical_archive"}):
                    raise AnalyticsError("invalid_dataset", "Measured targets must satisfy their units, intervals and rain-event contract.")
    return dataset


def _validation_hour(value) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise AnalyticsError("invalid_split", "Validation start must be an aware ISO hour boundary.") from None
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise AnalyticsError("invalid_split", "Validation start must include a timezone.")
    try:
        value = value.astimezone(timezone.utc)
    except OverflowError:
        raise AnalyticsError("invalid_split", "Validation start must fit within the supported UTC timestamp range.") from None
    if value.minute or value.second or value.microsecond:
        raise AnalyticsError("invalid_split", "Validation start must be a UTC hour boundary.")
    return value


def chronological_split(dataset: TargetDataset, validation_fraction: float = 0.2,
                        validation_start: datetime | str | None = None) -> dict:
    """Split every matured origin once, independently of per-metric missingness.

    Partial and unlabelled origins retain their places in this shared window.
    Consumers select their eligible metric labels inside these fixed row IDs.
    Training labels must precede and be available strictly before validation.
    """
    dataset = _validated_dataset(dataset)
    if (isinstance(validation_fraction, bool) or not isinstance(validation_fraction, (int, float))
            or not isfinite(validation_fraction) or not 0 < validation_fraction < 1):
        raise AnalyticsError("invalid_split", "Validation fraction must be finite and strictly between zero and one.")
    requested = _validation_hour(validation_start) if validation_start is not None else None
    matured = [row for row in dataset.rows if row.partition != "forecast_only"]
    future = [row for row in dataset.rows if row.partition == "forecast_only"]
    boundary = None
    if matured:
        if requested is not None:
            eligible = [row for row in matured if row.feature_timestamp >= requested]
            if not eligible:
                raise AnalyticsError("invalid_split", "Validation start must select at least one matured origin.")
            boundary = eligible[0].feature_timestamp
        else:
            index = max(1, min(len(matured) - 1, floor(len(matured) * (1 - validation_fraction)))) if len(matured) > 1 else 0
            boundary = matured[index].feature_timestamp
    elif requested is not None and requested > dataset.as_of:
        raise AnalyticsError("invalid_split", "Validation start must not be after the dataset cutoff.")
    train, validation, purged = [], [], []
    purge_reasons = {}
    for row in matured:
        if boundary is None or row.feature_timestamp >= boundary:
            validation.append(row)
        elif row.valid_at >= boundary:
            purged.append(row)
            purge_reasons[row.row_id] = "target_reaches_validation"
        elif any(row.target_quality[metric].provenance.received_at >= boundary
                 for metric, value in row.targets.items() if value is not None):
            purged.append(row)
            purge_reasons[row.row_id] = "label_unavailable_before_validation"
        else:
            train.append(row)
    label_counts = lambda rows: {metric.value: sum(row.targets[metric] is not None for row in rows) for metric in Metric}
    unlabelled = [row.row_id for row in matured if row.partition == "unlabelled"]
    status = "ready" if train and validation else "insufficient_history" if validation else "insufficient_data"
    if len(matured) < 2:
        status = "insufficient_data"
    return {
        "schema_version": 1, "dataset_id": dataset.dataset_id, "feature_run_id": dataset.feature_run_id,
        "city": dataset.city, "mode": dataset.mode, "as_of": dataset.as_of.isoformat(),
        "status": status, "horizon_hours": 24, "validation_fraction": float(validation_fraction),
        "requested_validation_start": requested.isoformat() if requested is not None else None,
        "validation_start": boundary.isoformat() if boundary is not None else None,
        "train_row_ids": [row.row_id for row in train], "validation_row_ids": [row.row_id for row in validation],
        "purged_row_ids": [row.row_id for row in purged], "forecast_only_row_ids": [row.row_id for row in future],
        "matured_unlabelled_row_ids": unlabelled, "purge_reasons": purge_reasons,
        "counts": {"train": len(train), "validation": len(validation), "purged": len(purged),
                   "forecast_only": len(future), "matured": len(matured), "matured_unlabelled": len(unlabelled)},
        "train_label_counts": label_counts(train), "validation_label_counts": label_counts(validation),
        "policy": {"window": "chronological matured origins; missing metric labels do not move the boundary",
                   "training": "valid_at < validation_start and all available label receipts < validation_start",
                   "forecast_only": "excluded from training and validation",
                   "unlabelled": "retain origin windows; select measured labels per metric"},
    }


def _input_prediction(row, metric: Metric, threshold: float):
    if row is None:
        return None, "origin_hour_missing", None
    label_metric = Metric.PRECIPITATION if metric == Metric.RAIN_PROBABILITY else metric
    value = row.feature_values.get(label_metric)
    quality = row.quality.get(label_metric)
    if value is None or quality is None:
        return None, "origin_value_missing", quality
    if quality.status != "observed":
        return None, "origin_value_not_measured_in_hour", quality
    if quality.source not in KNOWN_SOURCES or quality.measurement_at is None or quality.received_at is None:
        return None, "origin_provenance_missing", quality
    if not timedelta(0) <= row.hour - quality.measurement_at < HOUR:
        return None, "origin_measurement_outside_hour", quality
    if label_metric == Metric.PRECIPITATION and quality.measurement_at != row.hour:
        return None, "origin_precipitation_interval_mismatch", quality
    if quality.received_at < quality.measurement_at or quality.received_at > row.hour:
        return None, "origin_value_not_available_at_issuance", quality
    if metric == Metric.AQI and quality.source not in {"aqicn", "historical_archive"}:
        return None, "origin_aqi_scale_unverified", quality
    if metric == Metric.WIND_DIRECTION:
        speed, _, _ = _input_prediction(row, Metric.WIND_SPEED, threshold)
        if speed is None or speed <= 0:
            return None, "origin_direction_undefined_without_nonzero_speed", quality
    if metric == Metric.RAIN_PROBABILITY:
        value = float(value > threshold)
    return float(value), None, quality


def _scores(truth, prediction, *, metric: Metric) -> dict:
    result = {"rmse": None, "mae": None, "r2": None, "r2_reason": None}
    if metric == Metric.RAIN_PROBABILITY:
        result["brier_score"] = None
    if metric == Metric.WIND_DIRECTION:
        result.update(circular_rmse=None, circular_mae=None,
                      scalar_score_note="Scalar errors cross the 0/360 seam; use circular errors to assess direction.")
    if not truth:
        result["r2_reason"] = "no_eligible_pairs"
        return result
    try:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    except ImportError:
        raise AnalyticsError("missing_dependency", "Install analytics dependencies with pip install -e '.[analytics]'.") from None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mse = float(mean_squared_error(truth, prediction))
        mae = float(mean_absolute_error(truth, prediction))
        result["rmse"] = sqrt(mse) if isfinite(mse) else None
        result["mae"] = mae if isfinite(mae) else None
        if len(truth) < 2:
            result["r2_reason"] = "fewer_than_two_pairs"
        elif all(value == truth[0] for value in truth):
            result["r2_reason"] = "constant_truth"
        else:
            r2 = float(r2_score(truth, prediction, force_finite=False))
            result["r2"] = r2 if isfinite(r2) else None
            if not isfinite(r2):
                result["r2_reason"] = "numeric_overflow"
        if metric == Metric.RAIN_PROBABILITY:
            result["brier_score"] = mse if isfinite(mse) else None
        elif metric == Metric.WIND_DIRECTION:
            errors = [(guess - actual + 180) % 360 - 180 for actual, guess in zip(truth, prediction)]
            result["circular_rmse"] = sqrt(float(mean_squared_error([0.0] * len(errors), errors)))
            result["circular_mae"] = float(mean_absolute_error([0.0] * len(errors), errors))
    return result


def evaluate_baseline(features: FeatureRun, dataset: TargetDataset, split: dict) -> dict:
    """Score exact daily persistence only on the fixed validation origins.

    Predictions use the causal input view at t. A retrospective measurement or
    revision received after t cannot replace the same-hour value known at t.
    No carry, imputation or row-position shift supplies a missing baseline.
    """
    dataset = _validated_dataset(dataset)
    features, dataset = validated_snapshots(features, dataset)
    if not isinstance(split, dict):
        raise AnalyticsError("invalid_split", "Evaluation requires the unchanged chronological split dictionary.")
    expected_split = chronological_split(dataset, validation_fraction=split.get("validation_fraction", 0.2),
                                         validation_start=split.get("requested_validation_start"))
    if split != expected_split:
        raise AnalyticsError("invalid_split", "Evaluation must use the unchanged chronological split for this dataset.")
    lookup = {(row.city, row.hour): row for row in features.rows}
    selected = set(split["validation_row_ids"])
    validation = [row for row in dataset.rows if row.row_id in selected]
    ledger, metrics, metric_rows = [], {}, {}
    for metric in Metric:
        truth, prediction, row_ids = [], [], []
        missing, excluded = Counter(), Counter()
        eligible = 0
        for target in validation:
            actual = target.targets[metric]
            if actual is None:
                excluded["target_label_missing"] += 1
                continue
            if metric == Metric.WIND_DIRECTION and (target.targets[Metric.WIND_SPEED] is None or target.targets[Metric.WIND_SPEED] <= 0):
                excluded["target_direction_undefined_without_nonzero_speed"] += 1
                continue
            eligible += 1
            guess, reason, provenance = _input_prediction(lookup.get((target.city, target.feature_timestamp)), metric,
                                                         dataset.rain_event_threshold_mm)
            if guess is None:
                missing[reason] += 1
                continue
            error = guess - actual
            pair = {"row_id": target.row_id, "city": target.city, "metric": metric.value,
                    "feature_timestamp": target.feature_timestamp.isoformat(), "issued_at": target.feature_timestamp.isoformat(),
                    "valid_at": target.valid_at.isoformat(), "truth": float(actual), "prediction": guess,
                    "error": error if isfinite(error) else None,
                    "absolute_error": abs(error) if isfinite(error) else None,
                    "prediction_provenance": provenance.model_dump(mode="json"),
                    "label_provenance": target.target_quality[metric].model_dump(mode="json")}
            if metric == Metric.WIND_DIRECTION:
                pair["circular_error"] = (error + 180) % 360 - 180
            ledger.append(pair)
            truth.append(float(actual))
            prediction.append(guess)
            row_ids.append(target.row_id)
        scores = _scores(truth, prediction, metric=metric)
        status = "scored" if truth and scores["rmse"] is not None and scores["mae"] is not None else "numeric_overflow" if truth else "no_eligible_pairs"
        metrics[metric.value] = {**scores, "status": status, "n_pairs": len(truth),
                                "eligible_label_count": eligible, "missing_baseline_count": sum(missing.values()),
                                "missing_label_count": len(validation) - eligible,
                                "baseline_unavailable_reasons": dict(sorted(missing.items())),
                                "excluded_label_reasons": dict(sorted(excluded.items()))}
        metric_rows[metric.value] = row_ids
    return {
        "schema_version": 1, "baseline": "exact_daily_persistence", "dataset_id": dataset.dataset_id,
        "feature_run_id": features.run_id, "city": dataset.city, "mode": dataset.mode,
        "synthetic": dataset.mode == "fixtures", "validation_origin_count": len(validation),
        "status": "scored" if any(item["status"] == "scored" for item in metrics.values())
                  else "numeric_overflow" if any(item["n_pairs"] for item in metrics.values()) else "no_eligible_pairs",
        "policy": {"prediction": "same-hour causal measured value at t for valid time t+24h; received <= t; no carry",
                   "rain_probability": "persist measured rain/no-rain at t using the dataset precipitation threshold",
                   "wind_direction": "require measured nonzero speed and report circular errors alongside scalar scores",
                   "comparison": "later models must use the same validation origins and explicit per-metric pair row IDs"},
        "metrics": metrics, "pair_row_ids": metric_rows, "pairs": ledger,
    }
