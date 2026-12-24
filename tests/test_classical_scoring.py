"""Classical scores preserve missingness and compare identical holdout pairs."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import unittest

from agentweather.analytics.evaluation import chronological_split, evaluate_baseline
from agentweather.backfill.targets import build_targets
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FeatureRow, FeatureRun, ValueQuality
from agentweather.metrics import Metric
from agentweather.training.evaluation import evaluate_classical
from agentweather.training.models import TrainingError

START = datetime(2026, 11, 1, tzinfo=timezone.utc)


def hourly_row(index, *, rain=0.0, direction=350.0, speed=3.0):
    hour = START + timedelta(hours=index)
    values = {Metric.AQI: 100.0 + index, Metric.TEMPERATURE: 20.0 + index / 10,
              Metric.PRECIPITATION: rain, Metric.RAIN_PROBABILITY: 0.99,
              Metric.HUMIDITY: 50.0, Metric.UV: 1.0, Metric.WIND_SPEED: speed,
              Metric.WIND_DIRECTION: direction}
    quality = {metric: ValueQuality(status="observed", source="historical_archive", run_id=f"input-{index}",
                                    measurement_at=hour, received_at=hour, age_hours=0) for metric in Metric}
    return FeatureRow(city="Karachi", hour=hour,
                      observed=HourlyObservation(city="Karachi", observed_at=hour,
                                                 **{metric.value: value for metric, value in values.items()},
                                                 sources={metric: "historical_archive" for metric in Metric}),
                      feature_values=values, quality=quality, observation_quality=quality,
                      features={"temperature_c": values[Metric.TEMPERATURE], "hour": float(hour.hour)})


class FixedModel:
    def __init__(self, output, training_count=14):
        self.output, self.training_count, self.seen = output, training_count, None

    def predict(self, rows):
        self.seen = rows
        return self.output


class ClassicalScoringTests(unittest.TestCase):
    def example(self, *, rows=None, count=72):
        rows = rows if rows is not None else [hourly_row(index, rain=float(index % 2)) for index in range(count)]
        features = FeatureRun(run_id="features", city="Karachi", mode="fixtures", as_of=rows[-1].hour,
                              timezone="Asia/Karachi", rows=rows, input_record_count=len(rows))
        dataset = build_targets(features)
        split = chronological_split(dataset)
        baseline = evaluate_baseline(features, dataset, split)
        validation = [row for row in dataset.rows if row.row_id in set(split["validation_row_ids"])]
        return features, dataset, split, baseline, validation

    def score(self, models, example=None):
        features, dataset, split, baseline, _ = example if example is not None else self.example()
        return evaluate_classical(models, features, dataset, split, baseline)

    def perfect_models(self, validation):
        return {metric: FixedModel([row.targets[metric] for row in validation]) for metric in Metric}

    def test_full_validation_and_matched_scores_have_explicit_counts_and_lineage(self):
        example = self.example()
        models = self.perfect_models(example[-1])
        result = self.score(models, example)
        self.assertEqual(result["status"], "scored")
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["validation_origin_count"], 10)
        self.assertEqual(result["promotion"], "not_performed")
        for metric in Metric:
            with self.subTest(metric=metric):
                scores = result["metrics"][metric.value]
                self.assertEqual(scores["n_pairs"], 10)
                self.assertEqual(scores["training_count"], 14)
                self.assertEqual(scores["training_label_count"], 14)
                self.assertEqual(scores["matched_baseline_count"], 10)
                self.assertEqual(scores["rmse"], 0.0)
                self.assertEqual(scores["full_validation"]["pair_row_ids"], example[2]["validation_row_ids"])
                self.assertEqual([row.features for row in models[metric].seen], [row.features for row in example[-1]])
        self.assertEqual(len(result["pairs"]), len(Metric) * 10)
        pair = result["pairs"][0]
        self.assertEqual(datetime.fromisoformat(pair["valid_at"]) - datetime.fromisoformat(pair["feature_timestamp"]), timedelta(hours=24))
        self.assertEqual(pair["label_provenance"]["status"], "observed")
        self.assertEqual(pair["baseline_prediction_provenance"]["status"], "observed")
        json.dumps(result, allow_nan=False)

    def test_matched_subset_rescores_both_predictors_after_each_has_missing_rows(self):
        rows = [hourly_row(index) for index in range(72)]
        rows[38] = rows[38].model_copy(update={"feature_values": {**rows[38].feature_values, Metric.TEMPERATURE: 100.0}})
        quality = dict(rows[39].quality)
        quality[Metric.TEMPERATURE] = quality[Metric.TEMPERATURE].model_copy(update={"status": "carried"})
        rows[39] = rows[39].model_copy(update={"quality": quality})
        example = self.example(rows=rows)
        guesses = [row.targets[Metric.TEMPERATURE] for row in example[-1]]
        guesses[0], guesses[1] = None, guesses[1] + 10
        result = self.score({Metric.TEMPERATURE: FixedModel(guesses)}, example)
        scores = result["metrics"][Metric.TEMPERATURE.value]
        comparison = scores["matched_baseline"]
        self.assertEqual(scores["n_pairs"], 9)
        self.assertEqual(comparison["n_pairs"], 8)
        self.assertAlmostEqual(scores["rmse"], (100 / 9) ** 0.5)
        self.assertEqual(comparison["model"]["rmse"], 0.0)
        self.assertAlmostEqual(comparison["baseline"]["rmse"], 2.4)
        self.assertGreater(example[3]["metrics"][Metric.TEMPERATURE.value]["rmse"], 20)
        self.assertEqual(comparison["pair_row_ids"], example[2]["validation_row_ids"][2:])
        self.assertAlmostEqual(comparison["score_delta"], -2.4)
        self.assertTrue(comparison["beats_baseline"])
        self.assertEqual(scores["unmatched_model_pair_count"], 1)
        pairs = [pair for pair in result["pairs"] if pair["metric"] == Metric.TEMPERATURE.value]
        self.assertFalse(pairs[0]["matched_baseline"])
        self.assertIsNotNone(pairs[0]["baseline_prediction"])
        self.assertFalse(pairs[1]["matched_baseline"])
        self.assertIsNone(pairs[1]["baseline_prediction"])

    def test_partial_model_collection_reports_all_eight_outputs(self):
        result = self.score({Metric.TEMPERATURE: FixedModel([26.0] * 10)})
        self.assertEqual(result["status"], "partial")
        self.assertEqual(set(result["metrics"]), {metric.value for metric in Metric})
        missing = result["metrics"][Metric.AQI.value]
        self.assertEqual(missing["model_status"], "unavailable")
        self.assertEqual(missing["prediction_unavailable_reasons"], {"model_unavailable": 10})
        self.assertEqual(missing["matched_baseline"]["status"], "no_matched_pairs")
        self.assertIsNone(missing["matched_baseline"]["beats_baseline"])

    def test_empty_or_none_models_produce_explicit_report(self):
        for models in ({}, None):
            with self.subTest(models=models):
                result = self.score(models)
                self.assertEqual(result["status"], "no_models")
                self.assertEqual(result["model_count"], 0)
                self.assertTrue(all(metric["n_pairs"] == 0 for metric in result["metrics"].values()))
                self.assertTrue(all(pair["prediction"] is None for pair in result["pairs"]))

    def test_missing_prediction_is_not_zero_or_scored(self):
        result = self.score({Metric.TEMPERATURE: FixedModel([None] * 10)})
        scores = result["metrics"][Metric.TEMPERATURE.value]
        self.assertEqual(result["status"], "no_eligible_pairs")
        self.assertEqual(scores["eligible_label_count"], 10)
        self.assertEqual(scores["prediction_count"], 0)
        self.assertEqual(scores["missing_prediction_count"], 10)
        self.assertEqual(scores["prediction_unavailable_reasons"], {"model_prediction_missing": 10})
        self.assertIsNone(scores["rmse"])
        self.assertEqual(scores["r2_reason"], "no_eligible_pairs")

    def test_missing_label_is_excluded_without_imputation(self):
        rows = [hourly_row(index) for index in range(72)]
        rows[62] = rows[62].model_copy(update={"observed": rows[62].observed.model_copy(update={"temperature_c": None})})
        example = self.example(rows=rows)
        result = self.score({Metric.TEMPERATURE: FixedModel([26.0] * 10)}, example)
        scores = result["metrics"][Metric.TEMPERATURE.value]
        self.assertEqual(scores["n_pairs"], 9)
        self.assertEqual(scores["prediction_count"], 10)
        self.assertEqual(scores["missing_label_count"], 1)
        self.assertEqual(scores["excluded_label_reasons"], {"target_label_missing": 1})
        pair = next(pair for pair in result["pairs"] if pair["metric"] == Metric.TEMPERATURE.value)
        self.assertIsNone(pair["truth"])
        self.assertFalse(pair["eligible_label"])
        self.assertIsNone(pair["error"])

    def test_rain_keeps_continuous_probability_and_uses_brier_comparison(self):
        example = self.example()
        guesses = [0.25 if row.targets[Metric.RAIN_PROBABILITY] == 0 else 0.75 for row in example[-1]]
        scores = self.score({Metric.RAIN_PROBABILITY: FixedModel(guesses)}, example)["metrics"][Metric.RAIN_PROBABILITY.value]
        self.assertEqual(scores["brier_score"], 0.0625)
        self.assertEqual(scores["matched_baseline"]["criterion"], "brier_score")
        self.assertEqual(scores["matched_baseline"]["score_delta"], 0.0625)
        self.assertFalse(scores["matched_baseline"]["beats_baseline"])

    def test_wind_compares_circular_error_across_the_seam(self):
        rows = [hourly_row(index, direction=1.0 if index >= 62 else 359.0) for index in range(72)]
        example = self.example(rows=rows)
        result = self.score({Metric.WIND_DIRECTION: FixedModel([0.0] * 10), Metric.WIND_SPEED: FixedModel([3.0] * 10)}, example)
        scores = result["metrics"][Metric.WIND_DIRECTION.value]
        self.assertEqual(scores["circular_rmse"], 1.0)
        comparison = scores["matched_baseline"]
        self.assertEqual(comparison["criterion"], "circular_rmse")
        self.assertEqual(comparison["baseline"]["rmse"], 358.0)
        self.assertEqual(comparison["baseline"]["circular_rmse"], 2.0)
        self.assertEqual(comparison["score_delta"], -1.0)
        self.assertTrue(comparison["beats_baseline"])

    def test_direction_requires_measured_positive_target_speed(self):
        for speed in (0.0, None):
            with self.subTest(speed=speed):
                rows = [hourly_row(index) for index in range(72)]
                rows[62] = rows[62].model_copy(update={"observed": rows[62].observed.model_copy(update={"wind_speed_mps": speed})})
                example = self.example(rows=rows)
                result = self.score({Metric.WIND_DIRECTION: FixedModel([350.0] * 10), Metric.WIND_SPEED: FixedModel([3.0] * 10)}, example)
                scores = result["metrics"][Metric.WIND_DIRECTION.value]
                self.assertEqual(scores["n_pairs"], 9)
                self.assertEqual(scores["eligible_label_count"], 9)
                self.assertEqual(scores["excluded_label_reasons"], {"target_direction_undefined_without_nonzero_speed": 1})

    def test_direction_prediction_is_suppressed_without_positive_model_speed(self):
        for speed_models in ({}, {Metric.WIND_SPEED: FixedModel([None] * 10)}, {Metric.WIND_SPEED: FixedModel([0.0] * 10)}):
            with self.subTest(speed_models=speed_models):
                result = self.score({Metric.WIND_DIRECTION: FixedModel([350.0] * 10), **speed_models})
                scores = result["metrics"][Metric.WIND_DIRECTION.value]
                self.assertEqual(scores["n_pairs"], 0)
                self.assertEqual(scores["prediction_count"], 0)
                self.assertEqual(scores["prediction_unavailable_reasons"], {"predicted_direction_undefined_without_nonzero_speed": 10})

    def test_constant_truth_and_single_pair_retain_r2_reason(self):
        scores = self.score({Metric.HUMIDITY: FixedModel([50.0] * 10)})["metrics"][Metric.HUMIDITY.value]
        self.assertIsNone(scores["r2"])
        self.assertEqual(scores["r2_reason"], "constant_truth")
        example = self.example(count=25)
        scores = self.score({Metric.TEMPERATURE: FixedModel([22.4], training_count=0)}, example)["metrics"][Metric.TEMPERATURE.value]
        self.assertIsNone(scores["r2"])
        self.assertEqual(scores["r2_reason"], "fewer_than_two_pairs")

    def test_tied_comparison_does_not_claim_improvement(self):
        scores = self.score({Metric.HUMIDITY: FixedModel([50.0] * 10)})["metrics"][Metric.HUMIDITY.value]
        self.assertEqual(scores["matched_baseline"]["score_delta"], 0.0)
        self.assertFalse(scores["matched_baseline"]["beats_baseline"])

    def test_invalid_predictions_are_safe_errors(self):
        for metric, value in ((Metric.TEMPERATURE, True), (Metric.TEMPERATURE, "secret-token"),
                              (Metric.TEMPERATURE, float("nan")), (Metric.TEMPERATURE, float("inf")),
                              (Metric.PRECIPITATION, -1.0), (Metric.RAIN_PROBABILITY, 1.1),
                              (Metric.HUMIDITY, 101.0), (Metric.WIND_DIRECTION, 360.0)):
            with self.subTest(metric=metric, value=value), self.assertRaises(TrainingError) as caught:
                self.score({metric: FixedModel([value] * 10)})
            self.assertEqual(caught.exception.code, "invalid_prediction")
            self.assertNotIn("secret-token", str(caught.exception))

    def test_wrong_prediction_length_is_rejected(self):
        for output in ([26.0], [26.0] * 11):
            with self.subTest(output=output), self.assertRaises(TrainingError) as caught:
                self.score({Metric.TEMPERATURE: FixedModel(output)})
            self.assertEqual(caught.exception.code, "invalid_prediction")

    def test_prediction_exception_does_not_expose_estimator_message(self):
        class BrokenModel:
            training_count = 14

            def predict(self, rows):
                raise RuntimeError("secret-token")

        with self.assertRaises(TrainingError) as caught:
            self.score({Metric.TEMPERATURE: BrokenModel()})
        self.assertEqual(caught.exception.code, "prediction_failed")
        self.assertNotIn("secret-token", str(caught.exception))

    def test_invalid_model_mapping_and_training_count_are_rejected(self):
        for models in ([], {"unknown": FixedModel([])}, {Metric.TEMPERATURE: None},
                       {Metric.TEMPERATURE: FixedModel([26.0] * 10, training_count=True)},
                       {Metric.TEMPERATURE: FixedModel([26.0] * 10, training_count=-1)},
                       {Metric.TEMPERATURE: object()}):
            with self.subTest(models=models), self.assertRaises(TrainingError) as caught:
                self.score(models)
            self.assertEqual(caught.exception.code, "invalid_models")

    def test_changed_split_and_baseline_are_rejected_before_model_prediction(self):
        example = self.example()
        features, dataset, split, baseline, _ = example
        model = FixedModel([26.0] * 10)
        changed = deepcopy(split)
        changed["validation_row_ids"].append(dataset.rows[-1].row_id)
        with self.assertRaises(TrainingError) as caught:
            evaluate_classical({Metric.TEMPERATURE: model}, features, dataset, changed, baseline)
        self.assertEqual(caught.exception.code, "invalid_split")
        self.assertIsNone(model.seen)
        for field, value in (("synthetic", False), ("schema_version", True)):
            with self.subTest(field=field):
                changed = deepcopy(baseline)
                changed[field] = value
                with self.assertRaises(TrainingError) as caught:
                    evaluate_classical({Metric.TEMPERATURE: model}, features, dataset, split, changed)
                self.assertEqual(caught.exception.code, "invalid_baseline")
        self.assertIsNone(model.seen)

    def test_changed_baseline_pairs_scores_or_inputs_are_rejected(self):
        features, dataset, split, baseline, _ = self.example()
        for alteration in ("pairs", "scores", "lineage"):
            with self.subTest(alteration=alteration):
                changed = deepcopy(baseline)
                if alteration == "pairs":
                    changed["pair_row_ids"][Metric.TEMPERATURE.value].pop()
                elif alteration == "scores":
                    changed["metrics"][Metric.TEMPERATURE.value]["rmse"] = 0.0
                else:
                    changed["dataset_id"] = "other"
                with self.assertRaises(TrainingError) as caught:
                    evaluate_classical({}, features, dataset, split, changed)
                self.assertEqual(caught.exception.code, "invalid_baseline")
        bad = dataset.model_copy(update={"feature_run_id": "other"})
        with self.assertRaises(TrainingError) as caught:
            evaluate_classical({}, features, bad, split, baseline)
        self.assertEqual(caught.exception.code, "invalid_dataset")

    def test_empty_validation_reports_missing_scores_without_calling_predict(self):
        example = self.example(count=24)
        model = FixedModel([])
        result = self.score({Metric.TEMPERATURE: model}, example)
        self.assertEqual(result["status"], "no_eligible_pairs")
        self.assertIsNone(model.seen)
        self.assertEqual(result["validation_origin_count"], 0)
        self.assertEqual(result["pairs"], [])

    def test_numeric_overflow_is_explicit_and_json_safe(self):
        rows = [hourly_row(index) for index in range(25)]
        rows[24] = rows[24].model_copy(update={"observed": rows[24].observed.model_copy(update={"temperature_c": -1e308})})
        example = self.example(rows=rows)
        result = self.score({Metric.TEMPERATURE: FixedModel([1e308])}, example)
        scores = result["metrics"][Metric.TEMPERATURE.value]
        self.assertEqual(result["status"], "numeric_overflow")
        self.assertEqual(scores["status"], "numeric_overflow")
        self.assertIsNone(scores["rmse"])
        self.assertEqual(scores["matched_baseline"]["status"], "numeric_overflow")
        self.assertIsNone(scores["matched_baseline"]["beats_baseline"])
        pair = next(pair for pair in result["pairs"] if pair["metric"] == Metric.TEMPERATURE.value)
        self.assertIsNone(pair["error"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
