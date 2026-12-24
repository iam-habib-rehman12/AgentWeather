"""Immutable SARIMAX parameters with causal history supplied at inference."""

from dataclasses import dataclass

from agentweather.features.models import FeatureRow
from agentweather.metrics import Metric
from agentweather.training.models import TrainingError
from agentweather.training.sarimax import SarimaxEstimator


@dataclass
class StatisticalBundle:
    models: dict[Metric, SarimaxEstimator]
    input_columns: tuple[str, ...]
    metadata: dict

    def predict(self, rows, *, history):
        rows, history = list(rows), list(history)
        if any(not isinstance(row, FeatureRow) or row.city != self.metadata["city"]
               or not isinstance(row.features, dict) or set(row.features) != set(self.input_columns)
               for row in rows + history):
            raise TrainingError("invalid_statistical_context", "SARIMAX prediction and history rows must match the fitted city and feature schema.")
        result = {metric.value: self.models[metric].predict(rows, history=history) if metric in self.models
                  else [None] * len(rows) for metric in Metric}
        for index, speed in enumerate(result[Metric.WIND_SPEED.value]):
            if speed is None or speed <= 0:
                result[Metric.WIND_DIRECTION.value][index] = None
        return result


@dataclass
class StatisticalEvaluationAdapter:
    """Bind historical FeatureRows to the common TargetRow-based scorer."""
    estimator: SarimaxEstimator
    history: list

    @property
    def training_count(self):
        return self.estimator.training_count

    def predict(self, target_rows):
        lookup = {(row.city, row.hour): row for row in self.history}
        try:
            rows = [lookup[(row.city, row.feature_timestamp)] for row in target_rows]
        except KeyError:
            raise TrainingError("invalid_statistical_context", "Validation origins must exist in the complete causal feature history.") from None
        return self.estimator.predict(rows, history=self.history)
