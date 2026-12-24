"""Classical models learn only from supplied train rows and honor output semantics."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from math import cos, radians, sin
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentweather.backfill.models import TargetQuality, TargetRow
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FeatureRow, ValueQuality
from agentweather.metrics import Metric
from agentweather.training.classical import fit_classical
from agentweather.training.models import TrainingError


START = datetime(2026, 11, 1, tzinfo=timezone.utc)
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


def target_row(index=0, *, metric=Metric.TEMPERATURE, target=20.0, features=None):
    hour = START + timedelta(hours=index)
    values = {candidate: None for candidate in Metric}
    values[metric] = target
    if metric == Metric.WIND_DIRECTION:
        values[Metric.WIND_SPEED] = 3.0
    return TargetRow(
        row_id=f"train-{index}", city="Karachi", feature_timestamp=hour,
        valid_at=hour + timedelta(hours=24), partition="partial",
        features={"x": float(index)} if features is None else features,
        targets=values,
        target_quality={candidate: TargetQuality(status="observed" if value is not None else "missing")
                        for candidate, value in values.items()},
    )


def feature_row(features):
    empty = {metric: None for metric in Metric}
    quality = {metric: ValueQuality(status="missing") for metric in Metric}
    return FeatureRow(
        city="Karachi", hour=START,
        observed=HourlyObservation(city="Karachi", observed_at=START),
        feature_values=empty, quality=quality, observation_quality=quality,
        features=features,
    )


@unittest.skipUnless(HAS_SKLEARN, "Optional analytics dependencies are unavailable")
class ClassicalEstimatorTests(unittest.TestCase):
    def fit(self, rows=None, *, metric=Metric.TEMPERATURE, columns=("x",), **settings):
        rows = [target_row(index, metric=metric, target=float(index)) for index in range(8)] if rows is None else rows
        settings.setdefault("n_estimators", 8)
        settings.setdefault("min_samples_leaf", 1)
        return fit_classical(metric, rows, columns, **settings)

    def test_training_medians_and_indicators_do_not_learn_validation_values(self):
        rows = [target_row(index, features={"x": value}) for index, value in enumerate((1.0, None, 9.0))]
        model = self.fit(rows)
        before = model.pipeline.named_steps["imputer"].statistics_.copy()
        model.predict([target_row(8, features={"x": 1e12}), target_row(9, features={"x": None})])
        self.assertEqual(before.tolist(), [5.0])
        self.assertEqual(model.pipeline.named_steps["imputer"].statistics_.tolist(), [5.0])
        self.assertEqual(model.preprocessing["missing_indicator_columns"], ["x"])
        self.assertEqual(model.preprocessing["fitted_on"], "training_rows_only")
        self.assertEqual(model.training_count, 3)
        self.assertIs(type(model.training_count), int)

    def test_all_missing_training_columns_are_retained_with_documented_zero(self):
        rows = [target_row(index, features={"x": None, "y": float(index)}) for index in range(4)]
        model = self.fit(rows, columns=("x", "y"))
        self.assertEqual(model.encoded_columns, ("x", "y"))
        self.assertEqual(model.preprocessing["all_missing_columns"], ["x"])
        self.assertEqual(model.preprocessing["fill_values"], {"x": 0.0, "y": 1.5})
        self.assertEqual(model.preprocessing["all_missing_placeholder"], 0.0)
        transformed = model.pipeline.named_steps["imputer"].transform([[float("nan"), 2.0], [8.0, 2.0]])
        self.assertEqual(transformed.shape, (2, 3))
        self.assertEqual(transformed[:, 0].tolist(), [0.0, 8.0])
        self.assertEqual(transformed[:, 2].tolist(), [1.0, 0.0])
        self.assertEqual(model.preprocessing["transformed_columns"], ["x", "y", "x__imputed_missing"])

    def test_entirely_missing_matrix_can_fit_without_imputing_targets(self):
        rows = [target_row(index, features={"x": None}) for index in range(3)]
        model = self.fit(rows)
        predictions = model.predict([feature_row({"x": None})])
        self.assertEqual(len(predictions), 1)
        self.assertIsInstance(predictions[0], float)
        self.assertEqual(model.preprocessing["target_imputation"], "never")

    def test_feature_encoding_replaces_circular_degrees_and_retains_signed_features(self):
        column = "wind_direction_deg__circular_mean_3h"
        rows = [target_row(index, features={column: angle, "wind_direction_sin": -0.5,
                                           "wind_direction_deg__change_1h": -2.0})
                for index, angle in enumerate((359.0, 1.0))]
        columns = (column, "wind_direction_sin", "wind_direction_deg__change_1h")
        model = self.fit(rows, columns=columns)
        self.assertEqual(model.input_columns, columns)
        self.assertEqual(model.encoded_columns, ("wind_direction_sin__circular_mean_3h",
                                                 "wind_direction_cos__circular_mean_3h",
                                                 "wind_direction_sin", "wind_direction_deg__change_1h"))
        fill = model.preprocessing["fill_values"]
        self.assertAlmostEqual(fill["wind_direction_sin__circular_mean_3h"], 0, places=12)
        self.assertAlmostEqual(fill["wind_direction_cos__circular_mean_3h"], cos(radians(1)), places=12)
        self.assertEqual(fill["wind_direction_sin"], -0.5)
        self.assertEqual(fill["wind_direction_deg__change_1h"], -2.0)

    def test_missing_circular_feature_creates_two_missing_indicators(self):
        column = "wind_direction_deg__circular_mean_6h"
        rows = [target_row(index, features={column: angle}) for index, angle in enumerate((None, 20.0, 40.0))]
        model = self.fit(rows, columns=(column,))
        self.assertEqual(len(model.preprocessing["missing_indicator_columns"]), 2)
        self.assertAlmostEqual(model.preprocessing["fill_values"][model.encoded_columns[0]],
                               (sin(radians(20)) + sin(radians(40))) / 2)

    def test_only_dry_training_returns_zero_rain_probability(self):
        rows = [target_row(index, metric=Metric.RAIN_PROBABILITY, target=0.0) for index in range(4)]
        model = self.fit(rows, metric=Metric.RAIN_PROBABILITY)
        self.assertEqual(model.predict([target_row(8), target_row(9)]), [0.0, 0.0])
        self.assertEqual(model.preprocessing["estimator"]["classes"], [0.0])
        self.assertTrue(model.preprocessing["estimator"]["single_class"])

    def test_only_rain_training_returns_one_rain_probability(self):
        rows = [target_row(index, metric=Metric.RAIN_PROBABILITY, target=1.0) for index in range(4)]
        model = self.fit(rows, metric=Metric.RAIN_PROBABILITY)
        self.assertEqual(model.predict([target_row(8)]), [1.0])
        self.assertEqual(model.preprocessing["estimator"]["classes"], [1.0])
        self.assertTrue(model.preprocessing["estimator"]["single_class"])

    def test_rain_returns_class_probability_instead_of_binary_classifier_prediction(self):
        rows = [target_row(index, metric=Metric.RAIN_PROBABILITY, target=float(index % 2), features={"x": 0.0})
                for index in range(40)]
        model = self.fit(rows, metric=Metric.RAIN_PROBABILITY, n_estimators=32)
        probability = model.predict([target_row(80, features={"x": 0.0})])[0]
        self.assertGreater(probability, 0)
        self.assertLess(probability, 1)
        self.assertEqual(model.preprocessing["estimator"]["classes"], [0.0, 1.0])
        self.assertFalse(model.preprocessing["estimator"]["single_class"])
        self.assertIn("uncalibrated", model.preprocessing["estimator"]["probability"])

    def test_wind_wrap_learns_components_near_north_instead_of_south(self):
        rows = [target_row(index, metric=Metric.WIND_DIRECTION, target=359.0 if index % 2 else 1.0,
                           features={"x": 0.0}) for index in range(40)]
        model = self.fit(rows, metric=Metric.WIND_DIRECTION, n_estimators=32)
        prediction = model.predict([target_row(80, features={"x": 0.0})])[0]
        self.assertLess(abs((prediction + 180) % 360 - 180), 1.0)
        self.assertEqual(model.preprocessing["estimator"]["target_components"], ["sin", "cos"])
        self.assertEqual(model.pipeline.named_steps["model"].n_outputs_, 2)

    def test_cancelling_wind_vector_returns_missing_direction(self):
        rows = [target_row(index, metric=Metric.WIND_DIRECTION, target=90.0) for index in range(4)]
        model = self.fit(rows, metric=Metric.WIND_DIRECTION)
        with patch.object(model.pipeline, "predict", return_value=[[0.0, 0.0], [1e-10, -1e-10]]):
            self.assertEqual(model.predict([target_row(8), target_row(9)]), [None, None])

    def test_wind_vector_reconstruction_returns_canonical_cardinal_headings(self):
        rows = [target_row(index, metric=Metric.WIND_DIRECTION, target=90.0) for index in range(4)]
        model = self.fit(rows, metric=Metric.WIND_DIRECTION)
        with patch.object(model.pipeline, "predict", return_value=[[0.0, 1.0], [1.0, 0.0],
                                                                  [0.0, -1.0], [-1.0, 0.0]]):
            self.assertEqual(model.predict([target_row(index) for index in range(4)]), [0.0, 90.0, 180.0, 270.0])

    def test_prediction_accepts_feature_rows_without_mutating_input(self):
        model = self.fit()
        row = feature_row({"x": 2.0})
        before = deepcopy(row.model_dump())
        self.assertEqual(len(model.predict([row])), 1)
        self.assertEqual(row.model_dump(), before)
        self.assertEqual(model.predict([]), [])

    def test_feature_dictionary_order_does_not_change_predictions(self):
        rows = [target_row(index, features={"x": float(index), "y": float(index * 2)}) for index in range(8)]
        model = self.fit(rows, columns=("x", "y"))
        self.assertEqual(model.predict([feature_row({"x": 2.0, "y": 4.0})]),
                         model.predict([feature_row({"y": 4.0, "x": 2.0})]))

    def test_extra_missing_or_wrong_row_schema_is_rejected(self):
        model = self.fit()
        for features in ({}, {"y": 2.0}, {"x": 2.0, "unexpected": 1.0}):
            with self.subTest(features=features), self.assertRaises(TrainingError) as error:
                model.predict([feature_row(features)])
            self.assertEqual(error.exception.code, "invalid_feature_schema")
        with self.assertRaises(TrainingError):
            model.predict([{"features": {"x": 1.0}}])
        with self.assertRaises(TrainingError):
            model.predict([target_row().model_copy(update={"features": None})])

    def test_nonfinite_boolean_and_string_features_are_rejected_before_sklearn(self):
        model = self.fit()
        for value in (float("nan"), float("inf"), float("-inf"), True, "1.0"):
            with self.subTest(value=value):
                invalid = target_row().model_copy(update={"features": {"x": value}})
                with self.assertRaises(TrainingError) as error:
                    model.predict([invalid])
                self.assertEqual(error.exception.code, "invalid_feature_value")
                with self.assertRaises(TrainingError):
                    self.fit([invalid])

    def test_circular_mean_bounds_are_checked_before_encoding(self):
        column = "wind_direction_deg__circular_mean_24h"
        for value in (-1.0, 360.0, 400.0):
            with self.subTest(value=value), self.assertRaises(TrainingError) as error:
                self.fit([target_row(features={column: value})], columns=(column,))
            self.assertEqual(error.exception.code, "invalid_feature_value")

    def test_invalid_and_colliding_feature_columns_are_rejected(self):
        for columns in ((), ("x", "x"), ("",), ["x"], ("wind_direction_deg__circular_mean_3h",
                                                                "wind_direction_sin__circular_mean_3h")):
            with self.subTest(columns=columns), self.assertRaises(TrainingError) as error:
                self.fit(columns=columns)
            self.assertEqual(error.exception.code, "invalid_feature_schema")

    def test_missing_nonfinite_and_boolean_training_targets_are_never_imputed(self):
        for value in (None, float("nan"), float("inf"), True):
            with self.subTest(value=value):
                invalid = target_row().model_copy(update={"targets": {Metric.TEMPERATURE: value}})
                with self.assertRaises(TrainingError) as error:
                    self.fit([invalid])
                self.assertEqual(error.exception.code, "invalid_training_target")
        with self.assertRaises(TrainingError):
            self.fit([target_row().model_copy(update={"targets": None})])

    def test_training_targets_obey_canonical_bounds_and_rain_is_binary(self):
        for metric, value in ((Metric.PRECIPITATION, -1.0), (Metric.AQI, -1.0), (Metric.UV, -1.0),
                              (Metric.HUMIDITY, 101.0), (Metric.RAIN_PROBABILITY, 0.5),
                              (Metric.WIND_SPEED, -0.1), (Metric.WIND_DIRECTION, 360.0)):
            with self.subTest(metric=metric), self.assertRaises(TrainingError) as error:
                self.fit([target_row(metric=metric, target=value)], metric=metric)
            self.assertEqual(error.exception.code, "invalid_training_target")

    def test_wind_direction_training_requires_nonzero_finite_target_speed(self):
        row = target_row(metric=Metric.WIND_DIRECTION, target=20.0)
        for speed in (None, 0.0, -1.0, float("nan"), True):
            invalid = row.model_copy(update={"targets": {**row.targets, Metric.WIND_SPEED: speed}})
            with self.subTest(speed=speed), self.assertRaises(TrainingError) as error:
                self.fit([invalid], metric=Metric.WIND_DIRECTION)
            self.assertEqual(error.exception.code, "invalid_training_target")

    def test_negative_temperature_is_preserved(self):
        model = self.fit([target_row(index, target=-5.0) for index in range(4)])
        self.assertEqual(model.predict([target_row(8)]), [-5.0])

    def test_output_bounds_are_enforced_without_temperature_clipping(self):
        humidity = self.fit([target_row(index, metric=Metric.HUMIDITY, target=50) for index in range(4)],
                            metric=Metric.HUMIDITY)
        with patch.object(humidity.pipeline, "predict", return_value=[-1.0, 101.0]):
            result = humidity.predict([target_row(8), target_row(9)])
            self.assertEqual(result, [0.0, 100.0])
            self.assertTrue(all(type(value) is float for value in result))
        temperature = self.fit()
        with patch.object(temperature.pipeline, "predict", return_value=[-500.0, 500.0]):
            self.assertEqual(temperature.predict([target_row(8), target_row(9)]), [-500.0, 500.0])

    def test_nonfinite_or_wrong_length_predictions_fail_explicitly(self):
        model = self.fit()
        for output in ([float("nan")], [float("inf")], []):
            with self.subTest(output=output), patch.object(model.pipeline, "predict", return_value=output):
                with self.assertRaises(TrainingError) as error:
                    model.predict([target_row(8)])
                self.assertEqual(error.exception.code, "model_prediction_failed")

    def test_invalid_model_settings_and_empty_training_fail_explicitly(self):
        for settings in ({"n_estimators": 0}, {"n_estimators": True}, {"max_depth": 0},
                         {"min_samples_leaf": 0}, {"random_state": -1}, {"random_state": 2**32},
                         {"random_state": False}):
            with self.subTest(settings=settings), self.assertRaises(TrainingError) as error:
                self.fit(**settings)
            self.assertEqual(error.exception.code, "invalid_model_parameters")
        with self.assertRaises(TrainingError) as error:
            self.fit([])
        self.assertEqual(error.exception.code, "no_training_labels")

    def test_fixed_seed_makes_training_and_predictions_deterministic(self):
        rows = [target_row(index, target=float((index * 7) % 11), features={"x": float(index) if index % 4 else None})
                for index in range(20)]
        left, right = self.fit(rows), self.fit(rows)
        evaluation = [target_row(index, features={"x": value}) for index, value in enumerate((None, 1.0, 6.0, 10.0, 18.0))]
        self.assertEqual(left.predict(evaluation), right.predict(evaluation))
        self.assertEqual(left.preprocessing, right.preprocessing)
        self.assertEqual(left.pipeline.named_steps["model"].n_jobs, 1)
        json.dumps(left.preprocessing, allow_nan=False)

    def test_trusted_joblib_round_trip_preserves_predictions_and_metadata(self):
        import joblib

        model = self.fit()
        evaluation = [feature_row({"x": 2.0}), feature_row({"x": None})]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trusted-test-estimator.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
        self.assertEqual(restored.predict(evaluation), model.predict(evaluation))
        self.assertEqual(restored.preprocessing, model.preprocessing)
        self.assertEqual(restored.input_columns, model.input_columns)


if __name__ == "__main__":
    unittest.main()
