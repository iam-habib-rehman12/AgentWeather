"""Deterministic random forests with training-only missing-value preprocessing.

The forests predict canonical scalar values, binary rain-event probabilities,
or the sine/cosine components of a wind heading. Optional ML dependencies are
loaded only when fitting; importing the base application remains inexpensive.
"""

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, isclose, isfinite, radians, sin
from numbers import Real
from typing import Any

from agentweather.backfill.models import TargetRow
from agentweather.features.models import FeatureRow
from agentweather.metrics import METRIC_SPECS, Metric


_CIRCULAR_PREFIX = "wind_direction_deg__circular_mean_"
_MIN_DIRECTION_NORM = 1e-8


def _error(code: str, message: str) -> Exception:
    from agentweather.training.models import TrainingError

    return TrainingError(code, message)


def _encoded_schema(columns: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(columns, tuple) or not columns or any(
        not isinstance(column, str) or not column for column in columns
    ) or len(set(columns)) != len(columns):
        raise _error("invalid_feature_schema", "Feature columns must be a nonempty tuple of unique names.")
    encoded = []
    for column in columns:
        if column.startswith(_CIRCULAR_PREFIX):
            suffix = column[len("wind_direction_deg"):]
            encoded.extend(("wind_direction_sin" + suffix, "wind_direction_cos" + suffix))
        else:
            encoded.append(column)
    if len(set(encoded)) != len(encoded):
        raise _error("invalid_feature_schema", "Circular encoding creates duplicate feature names.")
    return tuple(encoded)


def _encode_rows(
    rows: list[TargetRow | FeatureRow], columns: tuple[str, ...],
) -> list[list[float]]:
    expected = set(columns)
    matrix = []
    for row in rows:
        if not isinstance(row, (TargetRow, FeatureRow)) or not isinstance(row.features, dict) or set(row.features) != expected:
            raise _error("invalid_feature_schema", "Every prediction or training row must match the fitted input columns exactly.")
        values = []
        for column in columns:
            value = row.features[column]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            ):
                raise _error("invalid_feature_value", f"Feature {column!r} must be a finite number or None.")
            if column.startswith(_CIRCULAR_PREFIX):
                if value is not None and not 0 <= value < 360:
                    raise _error("invalid_feature_value", f"Circular feature {column!r} must be in [0, 360).")
                if value is None:
                    values.extend((float("nan"), float("nan")))
                else:
                    angle = radians(value)
                    values.extend((sin(angle), cos(angle)))
            else:
                values.append(float(value) if value is not None else float("nan"))
        matrix.append(values)
    return matrix


def _training_targets(metric: Metric, rows: list[TargetRow]) -> list[float] | list[list[float]]:
    values = []
    spec = METRIC_SPECS[metric]
    for row in rows:
        if not isinstance(row, TargetRow):
            raise _error("invalid_training_target", "Training requires target rows.")
        if not isinstance(row.targets, dict):
            raise _error("invalid_training_target", "Training rows must provide a target mapping.")
        value = row.targets.get(metric)
        if value is None:
            raise _error("invalid_training_target", "Missing targets must be excluded before model fitting; targets are never imputed.")
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise _error("invalid_training_target", f"Target {metric.value} must be a finite number.")
        if spec.minimum is not None and value < spec.minimum:
            raise _error("invalid_training_target", f"Target {metric.value} is below its canonical minimum.")
        if spec.maximum is not None and (
            value >= spec.maximum if spec.maximum_exclusive else value > spec.maximum
        ):
            raise _error("invalid_training_target", f"Target {metric.value} is above its canonical maximum.")
        if metric == Metric.RAIN_PROBABILITY and value not in (0, 1):
            raise _error("invalid_training_target", "Rain probability training requires observed binary rain/no-rain labels.")
        if metric == Metric.WIND_DIRECTION:
            speed = row.targets.get(Metric.WIND_SPEED)
            if speed is None or isinstance(speed, bool) or not isinstance(speed, Real) or not isfinite(speed) or speed <= 0:
                raise _error("invalid_training_target", "Wind direction targets require finite, nonzero observed target wind speed.")
            angle = radians(value)
            values.append([sin(angle), cos(angle)])
        else:
            values.append(float(value))
    return values


@dataclass
class ClassicalEstimator:
    """Fitted forest, ordered input schema and auditable preprocessing metadata.

    ``encoded_columns`` names the inputs to the imputer. Its fitted missingness
    indicators are listed separately in ``preprocessing``. Joblib artifacts
    contain executable Python objects and must only be loaded from trusted paths.
    """

    metric: Metric
    input_columns: tuple[str, ...]
    encoded_columns: tuple[str, ...]
    pipeline: Any
    training_count: int
    preprocessing: dict[str, Any]

    def predict(self, rows: list[TargetRow | FeatureRow]) -> list[float | None]:
        matrix = _encode_rows(rows, self.input_columns)
        if not matrix:
            return []
        try:
            if self.metric == Metric.RAIN_PROBABILITY:
                classes = [float(value) for value in self.pipeline.named_steps["model"].classes_]
                probabilities = self.pipeline.predict_proba(matrix)
                if 1.0 not in classes:
                    output = [0.0] * len(rows)
                else:
                    rain_index = classes.index(1.0)
                    output = [float(row[rain_index]) for row in probabilities]
            elif self.metric == Metric.WIND_DIRECTION:
                output = []
                for components in self.pipeline.predict(matrix):
                    sine, cosine = (float(value) for value in components)
                    if not isfinite(sine) or not isfinite(cosine):
                        raise ValueError("The direction model returned nonfinite components.")
                    if hypot(sine, cosine) <= _MIN_DIRECTION_NORM:
                        output.append(None)
                        continue
                    heading = degrees(atan2(sine, cosine)) % 360
                    if isclose(heading, 0, abs_tol=1e-10) or isclose(heading, 360, rel_tol=0, abs_tol=1e-10):
                        heading = 0.0
                    output.append(heading)
            else:
                output = [float(value) for value in self.pipeline.predict(matrix)]
        except (ValueError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise _error("model_prediction_failed", "The fitted classical estimator could not predict the supplied rows.") from exc
        if len(output) != len(rows) or any(value is not None and not isfinite(value) for value in output):
            raise _error("model_prediction_failed", "The fitted model returned invalid predictions.")
        spec = METRIC_SPECS[self.metric]
        canonical = []
        for value in output:
            if value is not None:
                if spec.minimum is not None:
                    value = max(spec.minimum, value)
                if spec.maximum is not None and not spec.maximum_exclusive:
                    value = min(spec.maximum, value)
            canonical.append(float(value) if value is not None else None)
        return canonical


def fit_classical(
    metric: Metric,
    rows: list[TargetRow],
    feature_columns: tuple[str, ...],
    *,
    n_estimators: int = 64,
    max_depth: int | None = 8,
    min_samples_leaf: int = 2,
    random_state: int = 42,
) -> ClassicalEstimator:
    """Fit one output using only the supplied labelled training rows.

    Median statistics and missing indicators are learned from these rows alone.
    Entirely missing training features are retained with a zero placeholder and
    an indicator. Rain probabilities are forest vote probabilities; calibration
    is not fitted or claimed. Validation rows do not tune the forest settings.
    """
    try:
        metric = Metric(metric)
    except (TypeError, ValueError):
        raise _error("invalid_training_target", "Unknown forecast metric.") from None
    for name, value in (("n_estimators", n_estimators), ("min_samples_leaf", min_samples_leaf)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise _error("invalid_model_parameters", f"{name} must be a positive integer.")
    if max_depth is not None and (isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1):
        raise _error("invalid_model_parameters", "max_depth must be a positive integer or None.")
    if isinstance(random_state, bool) or not isinstance(random_state, int) or not 0 <= random_state < 2 ** 32:
        raise _error("invalid_model_parameters", "random_state must be an integer in [0, 2**32).")
    encoded_columns = _encoded_schema(feature_columns)
    if not rows:
        raise _error("no_training_labels", "At least one labelled training row is required.")
    matrix = _encode_rows(rows, feature_columns)
    targets = _training_targets(metric, rows)
    try:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise _error("ml_dependency_missing", "Install AgentWeather's analytics dependencies to train classical models.") from exc
    settings = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "random_state": random_state,
        "n_jobs": 1,
    }
    model = RandomForestClassifier(**settings) if metric == Metric.RAIN_PROBABILITY else RandomForestRegressor(**settings)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("model", model),
    ])
    try:
        pipeline.fit(matrix, targets)
    except (ValueError, TypeError, OverflowError) as exc:
        raise _error("model_fit_failed", "The classical estimator could not fit the supplied training rows.") from exc
    imputer = pipeline.named_steps["imputer"]
    indicator_columns = [encoded_columns[int(index)] for index in imputer.indicator_.features_]
    all_missing_columns = [
        column for index, column in enumerate(encoded_columns)
        if all(not isfinite(row[index]) for row in matrix)
    ]
    metadata: dict[str, Any] = {
        "strategy": "median",
        "fitted_on": "training_rows_only",
        "training_row_count": len(rows),
        "keep_empty_features": True,
        "all_missing_placeholder": 0.0,
        "all_missing_columns": all_missing_columns,
        "fill_values": {column: float(value) for column, value in zip(encoded_columns, imputer.statistics_)},
        "missing_indicator_columns": indicator_columns,
        "transformed_columns": list(encoded_columns) + [f"{column}__imputed_missing" for column in indicator_columns],
        "circular_encodings": {
            column: ["wind_direction_sin" + column[len("wind_direction_deg"):],
                     "wind_direction_cos" + column[len("wind_direction_deg"):]]
            for column in feature_columns if column.startswith(_CIRCULAR_PREFIX)
        },
        "estimator": {"class": type(model).__name__, **settings},
        "target_imputation": "never",
    }
    if metric == Metric.RAIN_PROBABILITY:
        classes = [float(value) for value in model.classes_]
        metadata["estimator"].update({
            "classes": classes,
            "single_class": len(classes) == 1,
            "probability": "uncalibrated forest vote probability for observed rain class 1",
        })
    elif metric == Metric.WIND_DIRECTION:
        metadata["estimator"].update({
            "target_components": ["sin", "cos"],
            "undefined_vector_norm_threshold": _MIN_DIRECTION_NORM,
        })
    return ClassicalEstimator(metric, feature_columns, encoded_columns, pipeline, len(rows), metadata)
