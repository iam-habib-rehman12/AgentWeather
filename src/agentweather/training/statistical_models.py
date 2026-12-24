"""Fixed statistical configuration chosen before holdout evaluation."""

from dataclasses import asdict, dataclass

from agentweather.training.models import TrainingError


@dataclass(frozen=True)
class StatisticalConfig:
    order: tuple[int, int, int] = (1, 0, 0)
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 24)
    trend: str = "c"
    maxiter: int = 100
    min_training_rows: int = 72

    def __post_init__(self):
        valid = (isinstance(self.order, tuple) and len(self.order) == 3
                 and isinstance(self.seasonal_order, tuple) and len(self.seasonal_order) == 4)
        if not valid:
            raise TrainingError("invalid_config", "SARIMAX orders require tuples of three and four integers.")
        for value, maximum in zip(self.order + self.seasonal_order, (3, 2, 3, 2, 1, 2, 168)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
                raise TrainingError("invalid_config", "SARIMAX order components must be bounded nonnegative integers.")
        if (any(self.seasonal_order[:3]) and self.seasonal_order[3] < 2
                or self.seasonal_order[3] == 1 or self.trend not in {"n", "c", "t", "ct"}):
            raise TrainingError("invalid_config", "Seasonal dynamics require a period of at least two hours and a supported trend.")
        for name, maximum in (("maxiter", 1000), ("min_training_rows", 1000000)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise TrainingError("invalid_config", "SARIMAX iteration and sample limits must be bounded positive integers.")
        if self.min_training_rows < 2:
            raise TrainingError("invalid_config", "SARIMAX requires at least two measured training labels.")

    def document(self):
        document = asdict(self)
        document["order"] = list(self.order)
        document["seasonal_order"] = list(self.seasonal_order)
        return document
