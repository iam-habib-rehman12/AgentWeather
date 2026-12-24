"""Explicit errors and fixed classical training configuration."""

from dataclasses import asdict, dataclass


class TrainingError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class ClassicalConfig:
    n_estimators: int = 64
    max_depth: int = 8
    min_samples_leaf: int = 2
    random_state: int = 42
    min_training_rows: int = 48

    def __post_init__(self):
        ranges = {"n_estimators": (1, 512), "max_depth": (1, 64), "min_samples_leaf": (1, 1000),
                  "random_state": (0, 2**32 - 1), "min_training_rows": (2, 1000000)}
        for name, (low, high) in ranges.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise TrainingError("invalid_config", "Classical training configuration requires bounded integer parameters.")

    def document(self) -> dict:
        return asdict(self)
