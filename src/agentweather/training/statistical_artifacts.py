"""SARIMAX artifacts using the shared immutable model publication protocol."""

from agentweather.metrics import Metric
from agentweather.training.artifacts import METADATA_KEYS, _load_model, _publish_model
from agentweather.training.models import TrainingError
from agentweather.training.sarimax import SarimaxEstimator
from agentweather.training.statistical_bundle import StatisticalBundle


def _check_statistical_bundle(bundle, document):
    try:
        if (not isinstance(bundle, StatisticalBundle) or document["family"] != "statistical_sarimax"
                or bundle.metadata != {key: document[key] for key in METADATA_KEYS}
                or list(bundle.input_columns) != document["input_columns"]
                or set(bundle.models) - set(Metric)
                or [metric.value for metric in Metric if metric in bundle.models] != document["fitted_outputs"]):
            raise ValueError
        for metric, estimator in bundle.models.items():
            training = document["training"][metric.value]
            if (not isinstance(estimator, SarimaxEstimator) or estimator.metric != metric or estimator.city != document["city"]
                    or estimator.training_count != training["training_count"]
                    or estimator.preprocessing != training["preprocessing"]
                    or estimator.training_start.isoformat() != training["training_start"]
                    or estimator.training_end.isoformat() != training["training_end"]
                    or estimator.state_available_at.isoformat() != training["preprocessing"]["state_available_at"]
                    or estimator.rain_event_threshold_mm != document["rain_event_threshold_mm"]
                    or set(estimator.results) != ({"sin", "cos"} if metric == Metric.WIND_DIRECTION else {"value"})):
                raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        raise TrainingError("invalid_artifact", "SARIMAX estimators, input context and recorded training metadata must agree.") from None


def publish_statistical(document, bundle, output_dir):
    from agentweather.training.statistical_report import render_statistical_report
    return _publish_model(document, bundle, output_dir, check_bundle=_check_statistical_bundle,
                          renderer=render_statistical_report)


def load_statistical(directory, *, expected_city, expected_mode, trusted=False):
    """Load only a caller-trusted SARIMAX artifact in its recorded runtime."""
    from agentweather.training.statistical_pipeline import statistical_versions
    return _load_model(directory, expected_city=expected_city, expected_mode=expected_mode,
                       expected_family="statistical_sarimax", trusted=trusted,
                       check_bundle=_check_statistical_bundle, dependency_versions=statistical_versions)
