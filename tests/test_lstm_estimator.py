"""LSTM sequences, train-only preprocessing and deterministic frozen inference."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentweather.backfill.models import TargetQuality, TargetRow
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FeatureRow, ValueQuality
from agentweather.metrics import Metric
from agentweather.training.lstm import fit_lstm
from agentweather.training.lstm_models import LSTMConfig
from agentweather.training.models import TrainingError


START = datetime(2026, 11, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
HAS_TORCH = importlib.util.find_spec("torch") is not None
CONFIG = LSTMConfig(lookback_hours=4, hidden_size=4, epochs=2, batch_size=4, min_training_rows=2)


def feature(index, features=None):
    hour = START + index * HOUR
    missing = {metric: None for metric in Metric}
    quality = {metric: ValueQuality(status="missing") for metric in Metric}
    return FeatureRow(city="Karachi", hour=hour, observed=HourlyObservation(city="Karachi", observed_at=hour),
                      feature_values=missing, quality=quality, observation_quality=quality,
                      features={"x": float(index), "y": None if index % 3 == 0 else 2.0,
                                "empty": None} if features is None else features)


def target(index, *, metric=Metric.TEMPERATURE, value=None, features=None, receipt_delay=0):
    origin, valid = START + index * HOUR, START + (index + 24) * HOUR
    values = {name: None for name in Metric}
    values[metric] = 20 + index * .5 if value is None else value
    if metric == Metric.WIND_DIRECTION:
        values[Metric.WIND_SPEED] = 3.0
    quality = {}
    for name, scalar in values.items():
        provenance = ValueQuality(status="observed", source="historical_archive", run_id="measurement",
                                  measurement_at=valid, received_at=valid + receipt_delay * HOUR, age_hours=0)
        quality[name] = (TargetQuality(status="observed", provenance=provenance,
                                      derived_from="precipitation_mm" if name == Metric.RAIN_PROBABILITY else None)
                         if scalar is not None else TargetQuality(status="missing"))
    return TargetRow(row_id=f"origin-{index}", city="Karachi", feature_timestamp=origin, valid_at=valid,
                     partition="partial", features=feature(index).features if features is None else features,
                     targets=values, target_quality=quality)


@unittest.skipUnless(HAS_TORCH, "Optional PyTorch dependencies are unavailable")
class LSTMEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.history = [feature(index) for index in range(72)]
        self.rows = [target(index) for index in range(12)]

    def fit(self, rows=None, *, metric=Metric.TEMPERATURE, history=None, config=CONFIG, columns=("x", "y", "empty"), **kwargs):
        return fit_lstm(metric, self.rows if rows is None else rows,
                        history=self.history if history is None else history,
                        feature_columns=columns, config=config, **kwargs)

    def assert_error(self, code, function):
        with self.assertRaises(TrainingError) as failure:
            function()
        self.assertEqual(failure.exception.code, code)

    def test_exact_windows_skip_only_origins_without_complete_past_context(self):
        model = self.fit()
        self.assertEqual(model.training_count, 9)
        self.assertEqual(model.training_row_ids, [f"origin-{index}" for index in range(3, 12)])
        self.assertEqual(model.preprocessing["excluded_training_row_ids"]["sequence_history_unavailable"],
                         ["origin-0", "origin-1", "origin-2"])
        self.assertEqual(model.preprocessing["training_context_hour_count"], 12)
        self.assertEqual(model.preprocessing["training_context_hours"], [row.hour.isoformat() for row in self.history[:12]])

    def test_missing_history_hours_do_not_compress_or_bridge_a_sequence(self):
        history = [row for row in self.history if row.hour != START + 8 * HOUR]
        model = self.fit(history=history)
        self.assertEqual(model.training_row_ids, [f"origin-{index}" for index in range(3, 8)])
        history = [row for row in self.history if row.hour != START + 38 * HOUR]
        self.assertEqual(model.predict([history[-1]], history=history).__len__(), 1)
        origin = next(row for row in history if row.hour == START + 40 * HOUR)
        self.assertEqual(model.predict([origin], history=history), [None])

    def test_default_24_hour_window_has_exactly_23_warmup_origins(self):
        config = replace(CONFIG, lookback_hours=24)
        rows = [target(index) for index in range(40)]
        model = self.fit(rows, config=config)
        self.assertEqual(model.training_count, 17)
        self.assertEqual(model.training_row_ids[0], "origin-23")
        self.assertEqual(len(model.preprocessing["excluded_training_row_ids"]["sequence_history_unavailable"]), 23)
        self.assertTrue(np.isfinite(model.predict([self.history[64]], history=self.history)[0]))

    def test_medians_indicators_and_scaling_use_unique_training_context_cells_only(self):
        model = self.fit()
        preprocessing = model.preprocessing
        self.assertEqual(preprocessing["fill_values"], [5.5, 2.0, 0.0])
        self.assertEqual(preprocessing["input_mean"][0], 5.5)
        self.assertEqual(preprocessing["training_context_hour_count"], 12)
        self.assertEqual(preprocessing["missing_indicator_columns"], ["y", "empty"])
        self.assertEqual(preprocessing["all_missing_columns"], ["empty"])
        self.assertEqual(preprocessing["input_scale"][2], 1.0)
        history = deepcopy(self.history)
        for row in history[12:]:
            row.features["x"] = 1e6
        changed = self.fit(history=history)
        self.assertEqual(changed.preprocessing, preprocessing)
        for name in model.weights:
            np.testing.assert_array_equal(changed.weights[name], model.weights[name])

    def test_target_scaling_excludes_missing_labels_and_sequence_warmup(self):
        rows = deepcopy(self.rows)
        rows[3].targets[Metric.TEMPERATURE] = None
        rows[3].target_quality[Metric.TEMPERATURE] = TargetQuality(status="missing")
        model = self.fit(rows)
        expected = [row.targets[Metric.TEMPERATURE] for row in rows[4:]]
        self.assertEqual(model.training_count, len(expected))
        self.assertEqual(model.preprocessing["target_mean"], float(np.mean(expected)))
        self.assertEqual(model.preprocessing["target_scale"], float(np.std(expected)))
        self.assertIn("origin-3", model.preprocessing["excluded_training_row_ids"]["target_label_missing"])

    def test_constant_target_uses_finite_unit_scale(self):
        rows = [target(index, value=25.) for index in range(12)]
        model = self.fit(rows)
        self.assertEqual(model.preprocessing["target_mean"], 25.)
        self.assertEqual(model.preprocessing["target_scale"], 1.)
        self.assertTrue(np.isfinite(model.predict([self.history[40]], history=self.history)[0]))

    def test_predictions_ignore_future_features_and_retrospective_observations(self):
        model = self.fit()
        origin = self.history[40]
        original = model.predict([origin], history=self.history)
        history = deepcopy(self.history)
        for index, row in enumerate(history):
            history[index] = row.model_copy(update={"observed": row.observed.model_copy(update={"temperature_c": 100.0})})
            if row.hour > origin.hour:
                history[index].features["x"] = 1e10
        self.assertEqual(original, model.predict([history[40]], history=history))
        self.assertEqual(original, model.predict([origin], history=history))

    def test_inference_preserves_requested_order_and_repeat_does_not_mutate_state(self):
        model = self.fit()
        state = deepcopy(model.weights)
        preprocessing = deepcopy(model.preprocessing)
        origins = [self.history[45], self.history[40], self.history[45]]
        batch = model.predict(origins, history=self.history)
        self.assertEqual(batch, [model.predict([row], history=self.history)[0] for row in origins])
        self.assertEqual(model.predict(origins, history=self.history), batch)
        self.assertEqual(model.preprocessing, preprocessing)
        for name, value in model.weights.items():
            np.testing.assert_array_equal(value, state[name])

    def test_same_seed_and_training_data_produce_exact_weights(self):
        first, second = self.fit(), self.fit()
        self.assertEqual(first.preprocessing, second.preprocessing)
        for name in first.weights:
            np.testing.assert_array_equal(first.weights[name], second.weights[name])
        changed = self.fit(config=replace(CONFIG, random_state=7))
        self.assertTrue(any(not np.array_equal(first.weights[name], changed.weights[name]) for name in first.weights))

    def test_weights_are_float_arrays_and_roundtrip_reconstructs_network(self):
        import joblib
        model = self.fit()
        self.assertTrue(all(isinstance(value, np.ndarray) and value.dtype == np.float32 for value in model.weights.values()))
        self.assertEqual(model.preprocessing["architecture"]["version"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.joblib"
            joblib.dump(model, path)
            loaded = joblib.load(path)
            self.assertEqual(model.predict(self.history[40:42], history=self.history),
                             loaded.predict(self.history[40:42], history=self.history))

    def test_rain_uses_binary_cross_entropy_logits_and_bounded_sigmoid(self):
        rows = [target(index, metric=Metric.RAIN_PROBABILITY, value=float(index % 2)) for index in range(12)]
        model = self.fit(rows, metric=Metric.RAIN_PROBABILITY)
        self.assertEqual(model.preprocessing["loss"], "BCEWithLogitsLoss")
        self.assertEqual((model.preprocessing["target_mean"], model.preprocessing["target_scale"]), (0.0, 1.0))
        self.assertTrue(all(0 <= value <= 1 for value in model.predict(self.history[40:44], history=self.history)))
        rows[4].targets[Metric.RAIN_PROBABILITY] = .5
        self.assert_error("invalid_training_target", lambda: self.fit(rows, metric=Metric.RAIN_PROBABILITY))

    def test_single_class_rain_history_remains_trainable_without_synthetic_labels(self):
        rows = [target(index, metric=Metric.RAIN_PROBABILITY, value=0.0) for index in range(12)]
        model = self.fit(rows, metric=Metric.RAIN_PROBABILITY)
        self.assertEqual(model.training_count, 9)
        self.assertTrue(all(0 <= value <= 1 for value in model.predict(self.history[40:42], history=self.history)))

    def test_wind_uses_circular_components_and_zero_vector_is_undefined(self):
        rows = [target(index, metric=Metric.WIND_DIRECTION, value=359. if index % 2 else 1.) for index in range(12)]
        model = self.fit(rows, metric=Metric.WIND_DIRECTION)
        self.assertEqual(model.preprocessing["target_components"], ["sin", "cos"])
        self.assertEqual(model.preprocessing["architecture"]["output_size"], 2)
        heading = model.predict([self.history[40]], history=self.history)[0]
        self.assertTrue(0 <= heading < 360)
        model.weights["head.weight"][:] = 0
        model.weights["head.bias"][:] = 0
        self.assertEqual(model.predict([self.history[40]], history=self.history), [None])

    def test_direction_labels_with_missing_or_calm_target_speed_are_excluded(self):
        rows = [target(index, metric=Metric.WIND_DIRECTION, value=90.) for index in range(12)]
        rows[3].targets[Metric.WIND_SPEED] = None
        rows[4].targets[Metric.WIND_SPEED] = 0.
        model = self.fit(rows, metric=Metric.WIND_DIRECTION)
        self.assertEqual(model.training_count, 7)
        self.assertEqual(model.preprocessing["excluded_training_row_ids"]["target_direction_undefined_without_nonzero_speed"],
                         ["origin-3", "origin-4"])

    def test_strict_label_receipt_cutoff_and_forecast_only_partition_are_rejected(self):
        boundary = START + 36 * HOUR
        self.fit(training_cutoff=boundary)
        rows = deepcopy(self.rows)
        quality = rows[-1].target_quality[Metric.TEMPERATURE]
        rows[-1].target_quality[Metric.TEMPERATURE] = quality.model_copy(
            update={"provenance": quality.provenance.model_copy(update={"received_at": boundary})})
        self.assert_error("invalid_lstm_target", lambda: self.fit(rows, training_cutoff=boundary))
        rows = deepcopy(self.rows)
        rows[-1] = rows[-1].model_copy(update={"partition": "forecast_only"})
        self.assert_error("invalid_lstm_training_window", lambda: self.fit(rows))

    def test_forecast_cannot_precede_fitted_label_availability(self):
        model = self.fit()
        self.assert_error("lstm_origin_before_fit", lambda: model.predict([self.history[34]], history=self.history))
        self.assertTrue(np.isfinite(model.predict([self.history[35]], history=self.history)[0]))

    def test_invalid_feature_values_context_schema_and_time_are_rejected(self):
        for invalid in (True, float("inf"), float("nan")):
            history = deepcopy(self.history)
            history[4].features["x"] = invalid
            rows = deepcopy(self.rows)
            rows[4].features["x"] = invalid
            self.assert_error("invalid_feature_value", lambda: self.fit(rows, history=history))
        history = deepcopy(self.history)
        history[4].features["future_label"] = 5.
        self.assert_error("invalid_lstm_history", lambda: self.fit(history=history))
        history = deepcopy(self.history)
        history[4] = history[4].model_copy(update={"hour": history[3].hour})
        self.assert_error("invalid_lstm_history", lambda: self.fit(history=history))

    def test_mismatched_origin_features_or_invalid_saved_weights_are_rejected(self):
        rows = deepcopy(self.rows)
        rows[4].features["x"] = 100.
        self.assert_error("invalid_lstm_training_context", lambda: self.fit(rows))
        model = self.fit()
        origin = self.history[40].model_copy(update={"city": "Lahore"})
        self.assert_error("invalid_lstm_history", lambda: model.predict([origin], history=self.history))
        model.weights["head.bias"][0] = float("nan")
        self.assert_error("lstm_prediction_failed", lambda: model.predict([self.history[40]], history=self.history))

    def test_missing_labels_or_insufficient_sequences_do_not_fit(self):
        rows = deepcopy(self.rows)
        for row in rows:
            row.targets[Metric.TEMPERATURE] = None
        self.assert_error("insufficient_lstm_training_labels", lambda: self.fit(rows))
        self.assert_error("insufficient_lstm_training_labels", lambda: self.fit(config=replace(CONFIG, lookback_hours=24)))

    def test_circular_input_means_are_encoded_before_scaling(self):
        columns = ("wind_direction_deg__circular_mean_3h",)
        history = [feature(index, {columns[0]: 359. if index % 2 else 1.}) for index in range(72)]
        rows = [target(index, features=history[index].features) for index in range(12)]
        model = self.fit(rows, history=history, columns=columns)
        self.assertEqual(model.encoded_columns, ("wind_direction_sin__circular_mean_3h", "wind_direction_cos__circular_mean_3h"))
        self.assertEqual(model.preprocessing["architecture"]["input_size"], 2)
        self.assertTrue(np.isfinite(model.predict([history[40]], history=history)[0]))


if __name__ == "__main__":
    unittest.main()
