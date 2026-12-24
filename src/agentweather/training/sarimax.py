"""Frozen SARIMAX parameters with causal hourly state updates and +24h forecasts."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import atan2, cos, degrees, hypot, isclose, isfinite, radians, sin
from numbers import Real
from typing import Any
import warnings

from agentweather.analytics.evaluation import _input_prediction
from agentweather.backfill.models import TargetRow
from agentweather.features.fusion import PRIORITY
from agentweather.features.models import FeatureRow
from agentweather.metrics import METRIC_SPECS, Metric
from agentweather.training.models import TrainingError


HOUR = timedelta(hours=1)
HORIZON = timedelta(hours=24)
_MAX_SERIES_HOURS = 87840
_MIN_DIRECTION_NORM = 1e-8


def _timestamp(value, *, hour=False):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise TrainingError("invalid_statistical_time", "Statistical timestamps must include a timezone.")
    value = value.astimezone(timezone.utc)
    if hour and (value.minute or value.second or value.microsecond):
        raise TrainingError("invalid_statistical_time", "The statistical series requires UTC hour boundaries.")
    return value


def _numeric(value, metric):
    spec = METRIC_SPECS[metric]
    if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            or spec.minimum is not None and value < spec.minimum
            or spec.maximum is not None and (value >= spec.maximum if spec.maximum_exclusive else value > spec.maximum)):
        raise TrainingError("invalid_statistical_value", "Statistical measurements must satisfy finite canonical output bounds.")
    return float(value)


def _label(row, metric, cutoff):
    value = row.targets.get(metric)
    if value is None:
        return None, []
    value = _numeric(value, metric)
    quality = row.target_quality.get(metric)
    provenance = quality.provenance if quality is not None else None
    if (quality is None or quality.status != "observed" or provenance is None
            or provenance.status != "observed" or provenance.source not in PRIORITY[metric]
            or provenance.measurement_at is None or provenance.received_at is None
            or not row.valid_at - HOUR < provenance.measurement_at <= row.valid_at
            or provenance.received_at < provenance.measurement_at
            or cutoff is not None and provenance.received_at >= cutoff):
        raise TrainingError("invalid_statistical_target", "SARIMAX training labels require measured provenance available strictly before the training cutoff.")
    if metric in {Metric.PRECIPITATION, Metric.RAIN_PROBABILITY} and provenance.measurement_at != row.valid_at:
        raise TrainingError("invalid_statistical_target", "Rain targets must describe the exact hourly accumulation interval.")
    if metric == Metric.RAIN_PROBABILITY and (value not in (0, 1) or quality.derived_from != "precipitation_mm"):
        raise TrainingError("invalid_statistical_target", "Statistical rain probability requires observed binary rain/no-rain labels derived from accumulation.")
    receipts = [provenance.received_at]
    if metric == Metric.WIND_DIRECTION:
        speed = row.targets.get(Metric.WIND_SPEED)
        if speed is None:
            return None, []
        speed = _numeric(speed, Metric.WIND_SPEED)
        if speed <= 0:
            return None, []
        _, speed_receipts = _label(row, Metric.WIND_SPEED, cutoff)
        receipts.extend(speed_receipts)
    return value, receipts


def _grid(start, end):
    count = int((end - start).total_seconds() / 3600) + 1
    if not 1 <= count <= _MAX_SERIES_HOURS:
        raise TrainingError("invalid_statistical_grid", "The regular statistical series exceeds the supported hourly range.")
    return [start + index * HOUR for index in range(count)]


def _components(metric, value):
    if metric == Metric.WIND_DIRECTION:
        return {"sin": sin(radians(value)) if value is not None else float("nan"),
                "cos": cos(radians(value)) if value is not None else float("nan")}
    return {"value": value if value is not None else float("nan")}


def _order_empty_parameters(fitted):
    """Keep the serialized model identity stable across Python processes."""
    # statsmodels 0.14 builds placeholders for absent AR/MA terms by iterating
    # a set. Joblib preserves that insertion order. Reinsert only these empty
    # arrays on the new fit, without changing parameters or their fitted order.
    attributes = vars(getattr(fitted, "_results", fitted))
    empty = [key for key, value in attributes.items()
             if key.startswith("_params_") and getattr(value, "size", None) == 0]
    for key in sorted(empty):
        attributes[key] = attributes.pop(key)


def _causal_measurement(row, metric, threshold):
    if row is None:
        return None
    measured_metric = Metric.PRECIPITATION if metric == Metric.RAIN_PROBABILITY else metric
    value = row.feature_values.get(measured_metric)
    if value is not None:
        _numeric(value, measured_metric)
    if metric == Metric.WIND_DIRECTION:
        speed = row.feature_values.get(Metric.WIND_SPEED)
        if speed is not None:
            _numeric(speed, Metric.WIND_SPEED)
    value, _, _ = _input_prediction(row, metric, threshold)
    return value


@dataclass
class SarimaxEstimator:
    metric: Metric
    city: str
    training_count: int
    training_start: datetime
    training_end: datetime
    state_available_at: datetime
    rain_event_threshold_mm: float
    results: dict[str, Any]
    preprocessing: dict[str, Any]

    def predict(self, rows, *, history):
        """Forecast t+24 using only measured inputs from hours at or before t.

        Replay begins after the fitted series. Missing measurements and absent
        hourly rows remain NaN; the Kalman filter propagates its latent state.
        Parameters stay fixed and the persisted fitted result is never changed.
        """
        rows, history = list(rows), list(history)
        if any(not isinstance(row, FeatureRow) or row.city != self.city for row in rows + history):
            raise TrainingError("invalid_statistical_history", "Statistical prediction requires feature rows from the fitted city.")
        origins = [_timestamp(row.hour, hour=True) for row in rows]
        if any(hour < self.training_end or hour < self.state_available_at for hour in origins):
            raise TrainingError("statistical_origin_before_fit", "A forecast origin must be at or after the fitted series and all training-label availability times.")
        lookup = {}
        previous = None
        for row in history:
            hour = _timestamp(row.hour, hour=True)
            if previous is not None and hour <= previous:
                raise TrainingError("invalid_statistical_history", "Statistical history must be ordered and have unique UTC hours.")
            previous = hour
            lookup[hour] = row
        for row in rows:
            if row.hour not in lookup or lookup[row.hour] != row:
                raise TrainingError("invalid_statistical_history", "Every requested origin must match its corresponding complete history row.")
        if not rows:
            return []
        sorted_origins = sorted(set(origins))
        states, previous_end, predicted = dict(self.results), self.training_end, {}
        for origin in sorted_origins:
            if origin > previous_end:
                replay_hours = _grid(previous_end + HOUR, origin)
                values = [_components(self.metric, _causal_measurement(lookup.get(hour), self.metric,
                                                                      self.rain_event_threshold_mm))
                          for hour in replay_hours]
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        for component, state in states.items():
                            trend_offset = int((previous_end - self.training_start).total_seconds() / 3600) + 2
                            states[component] = state.extend([value[component] for value in values],
                                                             trend_offset=trend_offset)
                except (ValueError, TypeError, IndexError, RuntimeError, ArithmeticError) as exc:
                    raise TrainingError("statistical_filter_failed", "The fixed statistical model could not filter the causal hourly observations.") from exc
            try:
                components = {name: float(result.forecast(steps=24)[-1]) for name, result in states.items()}
            except (ValueError, TypeError, IndexError, RuntimeError, ArithmeticError) as exc:
                raise TrainingError("statistical_prediction_failed", "The statistical model could not produce an exact 24-hour forecast.") from exc
            if not all(isfinite(value) for value in components.values()):
                raise TrainingError("statistical_prediction_failed", "The statistical model returned nonfinite forecasts.")
            if self.metric == Metric.WIND_DIRECTION:
                if hypot(components["sin"], components["cos"]) <= _MIN_DIRECTION_NORM:
                    value = None
                else:
                    value = degrees(atan2(components["sin"], components["cos"])) % 360
                    if isclose(value, 0, abs_tol=1e-10) or isclose(value, 360, rel_tol=0, abs_tol=1e-10):
                        value = 0.0
            else:
                value = components["value"]
                spec = METRIC_SPECS[self.metric]
                if spec.minimum is not None:
                    value = max(spec.minimum, value)
                if spec.maximum is not None and not spec.maximum_exclusive:
                    value = min(spec.maximum, value)
            predicted[origin] = value
            previous_end = origin
        return [predicted[origin] for origin in origins]


def fit_sarimax(metric, training_rows, *, config, rain_event_threshold_mm=0.0,
                training_cutoff=None):
    """Fit fixed SARIMAX parameters on a regular grid of measured training labels."""
    from agentweather.training.statistical_models import StatisticalConfig
    if not isinstance(config, StatisticalConfig):
        raise TrainingError("invalid_statistical_config", "SARIMAX fitting requires StatisticalConfig.")
    try:
        metric = Metric(metric)
    except (TypeError, ValueError):
        raise TrainingError("invalid_statistical_target", "Unknown statistical output metric.") from None
    if (isinstance(rain_event_threshold_mm, bool) or not isinstance(rain_event_threshold_mm, Real)
            or not isfinite(rain_event_threshold_mm) or rain_event_threshold_mm < 0):
        raise TrainingError("invalid_statistical_config", "Rain event threshold must be a finite nonnegative number.")
    cutoff = _timestamp(training_cutoff) if training_cutoff is not None else None
    rows = list(training_rows)
    if not rows or any(not isinstance(row, TargetRow) for row in rows):
        raise TrainingError("no_statistical_training_data", "SARIMAX requires a nonempty chronological training target window.")
    city, previous, values, receipts = rows[0].city, None, {}, []
    for row in rows:
        hour = _timestamp(row.valid_at, hour=True)
        if (row.city != city or row.partition == "forecast_only" or row.valid_at != row.feature_timestamp + HORIZON
                or previous is not None and hour <= previous or cutoff is not None and hour >= cutoff):
            raise TrainingError("invalid_statistical_training_window", "SARIMAX training rows must have unique ordered city/hour identities, exact +24h labels and valid times before the cutoff.")
        previous = hour
        value, published = _label(row, metric, cutoff)
        values[hour] = value
        receipts.extend(published)
    training_count = sum(value is not None for value in values.values())
    if training_count < config.min_training_rows:
        raise TrainingError("insufficient_statistical_training_labels", "This statistical output has fewer measured training labels than the configured minimum.")
    start, end = min(values), max(values)
    hours = _grid(start, end)
    components = [_components(metric, values.get(hour)) for hour in hours]
    try:
        import numpy as np
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        raise TrainingError("missing_statistical_dependency", "Install SARIMAX dependencies with pip install -e '.[statistical]'.") from None
    results, diagnostics = {}, {}
    for component in components[0]:
        series = np.asarray([value[component] for value in components], dtype=float)
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                model = SARIMAX(series, order=config.order, seasonal_order=config.seasonal_order,
                                trend=config.trend, enforce_stationarity=True, enforce_invertibility=True)
                fitted = model.fit(method="lbfgs", maxiter=config.maxiter, disp=False)
            converged = bool(fitted.mle_retvals.get("converged", False))
            parameters = np.asarray(fitted.params, dtype=float)
            likelihood = float(fitted.llf)
            if not converged:
                raise TrainingError("statistical_nonconvergence", "SARIMAX optimization did not converge; this output was not fitted or replaced by a fallback.")
            if not np.isfinite(parameters).all() or not isfinite(likelihood):
                raise TrainingError("statistical_invalid_fit", "SARIMAX returned nonfinite parameters or likelihood.")
            _order_empty_parameters(fitted)
            results[component] = fitted
            diagnostics[component] = {
                "converged": True, "iterations": int(fitted.mle_retvals.get("iterations", 0)),
                "log_likelihood": likelihood, "aic": float(fitted.aic) if isfinite(fitted.aic) else None,
                "parameter_names": list(fitted.param_names), "parameters": [float(value) for value in parameters],
                "warning_categories": sorted({type(item.message).__name__ for item in captured}),
            }
        except TrainingError:
            raise
        except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
            raise TrainingError("statistical_fit_failed", "SARIMAX could not fit this measured training series.") from exc
    preprocessing = {
        "fitted_on": "purged_training_labels_only", "training_row_count": training_count,
        "series_hour_count": len(hours), "missing_series_hour_count": len(hours) - training_count,
        "training_start": start.isoformat(), "training_end": end.isoformat(),
        "state_available_at": max(receipts).isoformat(),
        "target_imputation": "never; missing measurements remain NaN for the Kalman filter",
        "state_updates": "causal same-hour measured inputs; parameters frozen; no validation refit",
        "forecast_steps": 24, "order": list(config.order), "seasonal_order": list(config.seasonal_order),
        "trend": config.trend, "diagnostics": diagnostics,
        "input_kind": "regular hourly measured endogenous history; engineered columns are not regressors",
        "all_missing_columns": [], "missing_indicator_columns": [],
    }
    if metric == Metric.RAIN_PROBABILITY:
        preprocessing.update(probability="uncalibrated clipped Gaussian conditional mean of observed binary rain event",
                             rain_event_threshold_mm=float(rain_event_threshold_mm))
    if metric == Metric.WIND_DIRECTION:
        preprocessing.update(target_components=["sin", "cos"], undefined_vector_norm_threshold=_MIN_DIRECTION_NORM)
    return SarimaxEstimator(metric, city, training_count, start, end, max(receipts),
                            float(rain_event_threshold_mm), results, preprocessing)
