"""Fixed CPU LSTM configuration selected before holdout evaluation."""

from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real

from agentweather.training.models import TrainingError


@dataclass(frozen=True)
class LSTMConfig:
    lookback_hours: int = 24
    hidden_size: int = 32
    num_layers: int = 1
    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = .001
    random_state: int = 42
    min_training_rows: int = 48
    gradient_clip: float = 1.0

    def __post_init__(self):
        ranges = {"lookback_hours": (1, 168), "hidden_size": (1, 256), "num_layers": (1, 3),
                  "epochs": (1, 1000), "batch_size": (1, 4096), "random_state": (0, 2**32 - 1),
                  "min_training_rows": (2, 1000000)}
        for name, (low, high) in ranges.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise TrainingError("invalid_config", "LSTM configuration requires bounded integer parameters.")
        for name, high in (("learning_rate", 1), ("gradient_clip", 100)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not 0 < value <= high:
                raise TrainingError("invalid_config", "LSTM learning rate and gradient clipping must be finite positive values.")

    def document(self):
        return asdict(self)
