"""Weights-only LSTM bundles using immutable shared artifact publication."""

from agentweather.metrics import Metric
from agentweather.training.artifacts import METADATA_KEYS, _load_model, _publish_model
from agentweather.training.lstm import LSTMEstimator
from agentweather.training.lstm_bundle import LSTMBundle
from agentweather.training.models import TrainingError


def _check_lstm_bundle(bundle, document):
    try:
        if (not isinstance(bundle, LSTMBundle) or document["family"] != "deep_lstm"
                or bundle.metadata != {key: document[key] for key in METADATA_KEYS}
                or list(bundle.input_columns) != document["input_columns"] or set(bundle.models) - set(Metric)
                or [metric.value for metric in Metric if metric in bundle.models] != document["fitted_outputs"]):
            raise ValueError
        for metric, estimator in bundle.models.items():
            recorded = document["training"][metric.value]
            if (not isinstance(estimator, LSTMEstimator) or estimator.metric != metric or estimator.city != document["city"]
                    or estimator.training_count != recorded["training_count"] or estimator.input_columns != bundle.input_columns
                    or estimator.training_row_ids != recorded["training_row_ids"]
                    or estimator.preprocessing != recorded["preprocessing"]):
                raise ValueError
    except (TypeError, ValueError, KeyError, AttributeError):
        raise TrainingError("invalid_artifact", "LSTM weights, schema and recorded training metadata must agree.") from None


def publish_lstm(document, bundle, output_dir):
    from agentweather.training.lstm_report import render_lstm_report
    return _publish_model(document, bundle, output_dir, check_bundle=_check_lstm_bundle, renderer=render_lstm_report)


def load_lstm(directory, *, expected_city, expected_mode, trusted=False):
    from agentweather.training.lstm_pipeline import lstm_versions
    return _load_model(directory, expected_city=expected_city, expected_mode=expected_mode,
                       expected_family="deep_lstm", trusted=trusted, check_bundle=_check_lstm_bundle,
                       dependency_versions=lstm_versions)
