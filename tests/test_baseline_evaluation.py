"""Daily persistence uses measured origin hours without horizon or receipt leakage."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import unittest
from unittest.mock import patch

from agentweather.analytics.evaluation import chronological_split, evaluate_baseline
from agentweather.analytics.models import AnalyticsError
from agentweather.backfill.archive import load_archive
from agentweather.backfill.targets import build_targets
from agentweather.config import Settings
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FeatureRow, FeatureRun, ValueQuality
from agentweather.features.pipeline import build_feature_run
from agentweather.metrics import Metric

START = datetime(2026, 11, 1, tzinfo=timezone.utc)


def hourly_row(index, *, rain=0.0, probability=0.99, direction=350.0, speed=3.0):
    hour = START + timedelta(hours=index)
    values = {Metric.AQI: 100.0 + index, Metric.TEMPERATURE: 20.0 + index / 10,
              Metric.PRECIPITATION: rain, Metric.RAIN_PROBABILITY: probability,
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


def run_of(rows, *, as_of=None):
    return FeatureRun(run_id="features", city="Karachi", mode="fixtures",
                      as_of=as_of if as_of is not None else rows[-1].hour, timezone="Asia/Karachi",
                      rows=rows, input_record_count=len(rows))


class BaselineEvaluationTests(unittest.TestCase):
    def example(self, count=72):
        features = run_of([hourly_row(index, rain=float(index % 2)) for index in range(count)])
        return features, build_targets(features)

    def evaluate_one(self, rows):
        features = run_of(rows)
        dataset = build_targets(features, start=START, end=START)
        return evaluate_baseline(features, dataset, chronological_split(dataset))

    def test_chronological_split_purges_exact_24_hour_horizon(self):
        _, dataset = self.example()
        split = chronological_split(dataset)
        self.assertEqual(split["counts"], {"train": 14, "validation": 10, "purged": 24,
                                           "forecast_only": 24, "matured": 48, "matured_unlabelled": 0})
        self.assertEqual(split["validation_start"], (START + timedelta(hours=38)).isoformat())
        rows = {row.row_id: row for row in dataset.rows}
        boundary = datetime.fromisoformat(split["validation_start"])
        self.assertTrue(all(rows[identity].valid_at < boundary for identity in split["train_row_ids"]))
        self.assertEqual(len(set(split["train_row_ids"]) & set(split["validation_row_ids"])), 0)
        self.assertNotIn(dataset.rows[14].row_id, split["train_row_ids"])
        self.assertIn(dataset.rows[14].row_id, split["purged_row_ids"])

    def test_training_labels_received_at_boundary_are_also_purged(self):
        rows = [hourly_row(index) for index in range(72)]
        quality = dict(rows[24].observation_quality)
        quality[Metric.TEMPERATURE] = quality[Metric.TEMPERATURE].model_copy(update={"received_at": START + timedelta(hours=38)})
        rows[24] = rows[24].model_copy(update={"observation_quality": quality})
        dataset = build_targets(run_of(rows))
        split = chronological_split(dataset)
        self.assertEqual(split["counts"]["train"], 13)
        self.assertEqual(split["counts"]["purged"], 25)
        self.assertEqual(split["purge_reasons"][dataset.rows[0].row_id], "label_unavailable_before_validation")

    def test_partial_and_unlabelled_origins_do_not_change_validation_window(self):
        features, full = self.example()
        rows = list(features.rows)
        rows[24] = rows[24].model_copy(update={"observed": rows[24].observed.model_copy(update={"temperature_c": None})})
        absent = {metric.value: None for metric in Metric}
        rows[63] = rows[63].model_copy(update={"observed": rows[63].observed.model_copy(update=absent)})
        sparse = build_targets(features.model_copy(update={"rows": rows}))
        split = chronological_split(sparse)
        self.assertEqual(split["validation_row_ids"], chronological_split(full)["validation_row_ids"])
        self.assertEqual(split["validation_start"], chronological_split(full)["validation_start"])
        self.assertIn(sparse.rows[39].row_id, split["matured_unlabelled_row_ids"])
        self.assertIn(sparse.rows[39].row_id, split["validation_row_ids"])

    def test_explicit_timezone_boundary_selects_exact_matured_origin(self):
        _, dataset = self.example()
        boundary = (START + timedelta(hours=30)).astimezone(timezone(timedelta(hours=5)))
        split = chronological_split(dataset, validation_start=boundary.isoformat())
        self.assertEqual(split["validation_start"], (START + timedelta(hours=30)).isoformat())
        self.assertEqual(split["counts"]["validation"], 18)

    def test_invalid_fractions_and_boundaries_are_rejected(self):
        _, dataset = self.example()
        for fraction in (False, 0, 1, -0.2, float("nan"), float("inf"), "0.2"):
            with self.subTest(fraction=fraction), self.assertRaises(AnalyticsError):
                chronological_split(dataset, validation_fraction=fraction)
        for boundary in (START.replace(tzinfo=None), START + timedelta(minutes=1), START + timedelta(hours=48)):
            with self.subTest(boundary=boundary), self.assertRaises(AnalyticsError):
                chronological_split(dataset, validation_start=boundary)

    def test_empty_and_single_matured_origin_are_explicitly_insufficient(self):
        features = run_of([hourly_row(index) for index in range(24)])
        future = build_targets(features)
        split = chronological_split(future)
        self.assertEqual(split["status"], "insufficient_data")
        self.assertIsNone(split["validation_start"])
        self.assertEqual(split["counts"]["forecast_only"], 24)
        features = run_of([hourly_row(index) for index in range(25)])
        split = chronological_split(build_targets(features))
        self.assertEqual(split["status"], "insufficient_data")
        self.assertEqual(split["counts"]["validation"], 1)
        self.assertEqual(split["counts"]["train"], 0)

    def test_linear_daily_persistence_scores_known_rmse_mae_and_r2(self):
        features, dataset = self.example()
        result = evaluate_baseline(features, dataset, chronological_split(dataset))
        scores = result["metrics"]["temperature_c"]
        self.assertEqual(scores["n_pairs"], 10)
        self.assertEqual(scores["eligible_label_count"], 10)
        self.assertAlmostEqual(scores["rmse"], 2.4)
        self.assertAlmostEqual(scores["mae"], 2.4)
        self.assertAlmostEqual(scores["r2"], 1 - 57.6 / 0.825)
        pairs = [pair for pair in result["pairs"] if pair["metric"] == "temperature_c"]
        self.assertEqual(pairs[0]["prediction"], features.rows[38].feature_values[Metric.TEMPERATURE])
        self.assertEqual(pairs[0]["truth"], features.rows[62].observed.temperature_c)
        self.assertEqual(datetime.fromisoformat(pairs[0]["valid_at"]) - datetime.fromisoformat(pairs[0]["issued_at"]), timedelta(hours=24))

    def test_constant_truth_and_single_pair_have_null_r2_with_reason(self):
        features, dataset = self.example()
        result = evaluate_baseline(features, dataset, chronological_split(dataset))
        self.assertIsNone(result["metrics"]["humidity_pct"]["r2"])
        self.assertEqual(result["metrics"]["humidity_pct"]["r2_reason"], "constant_truth")
        self.assertEqual(result["metrics"]["humidity_pct"]["mae"], 0.0)
        one = self.evaluate_one([hourly_row(index) for index in range(25)])
        self.assertIsNone(one["metrics"]["temperature_c"]["r2"])
        self.assertEqual(one["metrics"]["temperature_c"]["r2_reason"], "fewer_than_two_pairs")

    def test_late_same_hour_revision_does_not_replace_known_origin_prediction(self):
        features, _ = self.example()
        rows = list(features.rows)
        old_value = rows[38].feature_values[Metric.TEMPERATURE]
        revised = dict(rows[38].observation_quality)
        revised[Metric.TEMPERATURE] = revised[Metric.TEMPERATURE].model_copy(update={"received_at": rows[38].hour + timedelta(minutes=10)})
        rows[38] = rows[38].model_copy(update={"observed": rows[38].observed.model_copy(update={"temperature_c": 900.0}),
                                             "observation_quality": revised})
        features = features.model_copy(update={"rows": rows})
        dataset = build_targets(features)
        result = evaluate_baseline(features, dataset, chronological_split(dataset))
        pair = next(pair for pair in result["pairs"] if pair["metric"] == "temperature_c" and pair["feature_timestamp"] == rows[38].hour.isoformat())
        self.assertEqual(pair["prediction"], old_value)
        self.assertNotEqual(pair["prediction"], rows[38].observed.temperature_c)

    def test_carry_is_excluded_even_with_a_finite_input_value(self):
        rows = [hourly_row(index) for index in range(25)]
        quality = dict(rows[0].quality)
        quality[Metric.TEMPERATURE] = quality[Metric.TEMPERATURE].model_copy(update={"status": "carried", "measurement_at": rows[0].hour - HOUR})
        rows[0] = rows[0].model_copy(update={"quality": quality})
        result = self.evaluate_one(rows)
        scores = result["metrics"]["temperature_c"]
        self.assertEqual(scores["n_pairs"], 0)
        self.assertEqual(scores["eligible_label_count"], 1)
        self.assertEqual(scores["missing_baseline_count"], 1)
        self.assertIsNone(scores["rmse"])
        self.assertEqual(scores["baseline_unavailable_reasons"], {"origin_value_not_measured_in_hour": 1})

    def test_rain_baseline_uses_observed_event_instead_of_provider_probability(self):
        rows = [hourly_row(index, rain=0.0, probability=0.99) for index in range(25)]
        rows[24] = hourly_row(24, rain=1.0, probability=0.01)
        result = self.evaluate_one(rows)
        scores = result["metrics"]["rain_probability"]
        pair = next(pair for pair in result["pairs"] if pair["metric"] == "rain_probability")
        self.assertEqual((pair["prediction"], pair["truth"]), (0.0, 1.0))
        self.assertEqual(scores["brier_score"], 1.0)
        self.assertEqual(scores["rmse"], 1.0)

    def test_precipitation_baseline_requires_exact_hour_ending_interval(self):
        rows = [hourly_row(index, rain=1.0) for index in range(25)]
        quality = dict(rows[0].quality)
        quality[Metric.PRECIPITATION] = quality[Metric.PRECIPITATION].model_copy(update={"measurement_at": rows[0].hour - timedelta(minutes=15)})
        rows[0] = rows[0].model_copy(update={"quality": quality})
        result = self.evaluate_one(rows)
        for metric in ("precipitation_mm", "rain_probability"):
            self.assertEqual(result["metrics"][metric]["n_pairs"], 0)
            self.assertEqual(result["metrics"][metric]["baseline_unavailable_reasons"], {"origin_precipitation_interval_mismatch": 1})

    def test_wind_wrap_reports_circular_and_required_scalar_errors(self):
        rows = [hourly_row(index, direction=359.0) for index in range(25)]
        rows[24] = hourly_row(24, direction=1.0)
        scores = self.evaluate_one(rows)["metrics"]["wind_direction_deg"]
        self.assertEqual(scores["mae"], 358.0)
        self.assertEqual(scores["rmse"], 358.0)
        self.assertEqual(scores["circular_mae"], 2.0)
        self.assertEqual(scores["circular_rmse"], 2.0)

    def test_calm_or_unknown_target_speed_excludes_direction_truth(self):
        for speed in (0.0, None):
            with self.subTest(speed=speed):
                rows = [hourly_row(index) for index in range(25)]
                rows[24] = rows[24].model_copy(update={"observed": rows[24].observed.model_copy(update={"wind_speed_mps": speed})})
                scores = self.evaluate_one(rows)["metrics"]["wind_direction_deg"]
                self.assertEqual(scores["n_pairs"], 0)
                self.assertEqual(scores["eligible_label_count"], 0)
                self.assertEqual(scores["excluded_label_reasons"], {"target_direction_undefined_without_nonzero_speed": 1})

    def test_origin_direction_requires_eligible_nonzero_causal_speed(self):
        rows = [hourly_row(index) for index in range(25)]
        rows[0] = hourly_row(0, speed=0.0)
        scores = self.evaluate_one(rows)["metrics"]["wind_direction_deg"]
        self.assertEqual(scores["n_pairs"], 0)
        self.assertEqual(scores["baseline_unavailable_reasons"], {"origin_direction_undefined_without_nonzero_speed": 1})

    def test_missing_target_hour_does_not_shift_another_hour_into_its_place(self):
        features = run_of([hourly_row(index) for index in range(26) if index != 24])
        dataset = build_targets(features, start=START, end=START + HOUR)
        result = evaluate_baseline(features, dataset, chronological_split(dataset, validation_start=START))
        pairs = [pair for pair in result["pairs"] if pair["metric"] == "temperature_c"]
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["feature_timestamp"], (START + HOUR).isoformat())
        self.assertEqual(pairs[0]["truth"], hourly_row(25).observed.temperature_c)

    def test_old_delayed_archive_has_no_exact_origin_pairs(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings(_env_file=None)
            archive = Path(__file__).parent / "fixtures" / "history"
            features = build_feature_run(load_archive(archive, settings=settings).runs, settings=settings)
        dataset = build_targets(features)
        result = evaluate_baseline(features, dataset, chronological_split(dataset))
        self.assertEqual(result["status"], "no_eligible_pairs")
        self.assertTrue(all(scores["n_pairs"] == 0 for scores in result["metrics"].values()))
        self.assertTrue(all(scores["rmse"] is None for scores in result["metrics"].values()))

    def test_tampered_target_or_linkage_is_rejected(self):
        features, dataset = self.example()
        row = dataset.rows[38]
        for changed in (dataset.model_copy(update={"feature_run_id": "unrelated"}),
                        dataset.model_copy(update={"rows": [*dataset.rows[:38], row.model_copy(update={"targets": {**row.targets, Metric.TEMPERATURE: 99.0}}), *dataset.rows[39:]]})):
            with self.subTest(changed=changed.feature_run_id), self.assertRaises(AnalyticsError):
                evaluate_baseline(features, changed, chronological_split(changed))

    def test_changed_split_cannot_move_forecast_rows_into_validation(self):
        features, dataset = self.example()
        split = deepcopy(chronological_split(dataset))
        split["validation_row_ids"].append(dataset.rows[-1].row_id)
        with self.assertRaises(AnalyticsError):
            evaluate_baseline(features, dataset, split)

    def test_invalid_causal_metric_bounds_are_rejected_before_baseline(self):
        features, dataset = self.example()
        for metric, value in ((Metric.PRECIPITATION, -5.0), (Metric.HUMIDITY, 101.0), (Metric.WIND_DIRECTION, 360.0)):
            with self.subTest(metric=metric):
                rows = list(features.rows)
                rows[38] = rows[38].model_copy(update={"feature_values": {**rows[38].feature_values, metric: value}})
                changed = features.model_copy(update={"rows": rows})
                with self.assertRaises(AnalyticsError):
                    evaluate_baseline(changed, dataset, chronological_split(dataset))

    def test_inconsistent_partition_or_copied_horizon_is_rejected(self):
        _, dataset = self.example()
        for changed in (dataset.model_copy(update={"rows": [dataset.rows[0].model_copy(update={"valid_at": dataset.rows[0].valid_at + HOUR}), *dataset.rows[1:]]}),
                        dataset.model_copy(update={"rows": [dataset.rows[0].model_copy(update={"partition": "forecast_only"}), *dataset.rows[1:]]}),
                        dataset.model_copy(update={"rows": [dataset.rows[0].model_copy(update={"feature_timestamp": datetime(9999, 12, 31, 23, tzinfo=timezone.utc)}), *dataset.rows[1:]]})):
            with self.subTest(changed=changed.rows[0].partition), self.assertRaises(AnalyticsError):
                chronological_split(changed)

    def test_numeric_overflow_returns_finite_json_and_no_false_scored_status(self):
        rows = [hourly_row(index) for index in range(25)]
        for index in (0, 24):
            values = {metric: None for metric in Metric}
            values[Metric.TEMPERATURE] = 1e308 if index == 0 else -1e308
            quality = {metric: ValueQuality(status="missing") for metric in Metric}
            quality[Metric.TEMPERATURE] = rows[index].quality[Metric.TEMPERATURE]
            rows[index] = rows[index].model_copy(update={
                "observed": rows[index].observed.model_copy(update={metric.value: value for metric, value in values.items()}),
                "feature_values": values, "quality": quality,
            })
        result = self.evaluate_one(rows)
        self.assertEqual(result["status"], "numeric_overflow")
        self.assertEqual(result["metrics"]["temperature_c"]["status"], "numeric_overflow")
        self.assertIsNone(result["metrics"]["temperature_c"]["rmse"])
        self.assertIsNone(result["metrics"]["temperature_c"]["mae"])
        self.assertIsNone(result["pairs"][0]["error"])
        import json
        json.dumps(result, allow_nan=False)


HOUR = timedelta(hours=1)

if __name__ == "__main__":
    unittest.main()
