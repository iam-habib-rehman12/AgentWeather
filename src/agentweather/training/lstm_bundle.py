"""Per-output LSTM weights with complete causal feature history at inference."""

from dataclasses import dataclass

from agentweather.features.models import FeatureRow
from agentweather.metrics import Metric
from agentweather.training.lstm import LSTMEstimator
from agentweather.training.models import TrainingError


@dataclass
class LSTMBundle:
    models: dict[Metric, LSTMEstimator]
    input_columns: tuple[str, ...]
    metadata: dict

    def predict(self, rows, *, history):
        rows, history = list(rows), list(history)
        if any(not isinstance(row, FeatureRow) or row.city != self.metadata["city"]
               or not isinstance(row.features, dict) or set(row.features) != set(self.input_columns)
               for row in rows + history):
            raise TrainingError("invalid_lstm_history", "LSTM inputs and history must match the fitted city and feature schema.")
        predictions = {metric.value: self.models[metric].predict(rows, history=history) if metric in self.models
                       else [None] * len(rows) for metric in Metric}
        for index, speed in enumerate(predictions[Metric.WIND_SPEED.value]):
            if speed is None or speed <= 0:
                predictions[Metric.WIND_DIRECTION.value][index] = None
        return predictions


@dataclass
class LSTMEvaluationAdapter:
    estimator: LSTMEstimator
    history: list

    @property
    def training_count(self):
        return self.estimator.training_count

    def predict(self, rows):
        lookup = {(row.city, row.hour): row for row in self.history}
        try:
            origins = [lookup[(row.city, row.feature_timestamp)] for row in rows]
        except KeyError:
            raise TrainingError("invalid_lstm_history", "Evaluation origins must exist in the authoritative feature history.") from None
        return self.estimator.predict(origins, history=self.history)
