"""A reusable set of independently fitted classical output estimators."""

from dataclasses import dataclass

from agentweather.metrics import Metric
from agentweather.training.classical import ClassicalEstimator, _encode_rows
from agentweather.training.models import TrainingError


@dataclass
class ClassicalBundle:
    models: dict[Metric, ClassicalEstimator]
    input_columns: tuple[str, ...]
    metadata: dict

    def predict(self, rows) -> dict[str, list[float | None]]:
        """Preserve origin order and represent unfitted outputs as missing."""
        rows = list(rows)
        _encode_rows(rows, self.input_columns)
        if any(row.city != self.metadata["city"] for row in rows):
            raise TrainingError("model_city_mismatch", "Prediction rows must belong to the model's training city.")
        result = {metric.value: self.models[metric].predict(rows) if metric in self.models
                  else [None] * len(rows) for metric in Metric}
        for index, speed in enumerate(result[Metric.WIND_SPEED.value]):
            if speed is None or speed <= 0:
                result[Metric.WIND_DIRECTION.value][index] = None
        return result
