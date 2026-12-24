"""Analysis rejects invalid copied inputs before producing evaluation artifacts."""

from datetime import datetime, timedelta, timezone
import unittest

from agentweather.analytics.models import AnalyticsError, validated_snapshots
from agentweather.backfill.models import TargetDataset
from agentweather.backfill.targets import build_targets
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FeatureRow, FeatureRun, ValueQuality
from agentweather.metrics import Metric

HOUR = datetime(2026, 11, 1, tzinfo=timezone.utc)


def input_row(hour=HOUR, *, temperature=10, columns=None):
    values = {metric: None for metric in Metric}
    values.update({Metric.TEMPERATURE: temperature, Metric.PRECIPITATION: 0,
                   Metric.RAIN_PROBABILITY: .25, Metric.HUMIDITY: 50,
                   Metric.WIND_SPEED: 2, Metric.WIND_DIRECTION: 20})
    quality = {metric: ValueQuality(status="missing" if value is None else "observed",
                                    source="historical_archive" if value is not None else None,
                                    measurement_at=hour if value is not None else None,
                                    received_at=hour if value is not None else None)
               for metric, value in values.items()}
    observation = HourlyObservation(city="Karachi", observed_at=hour,
                                    sources={metric: "historical_archive" for metric, value in values.items() if value is not None},
                                    **{metric.value: value for metric, value in values.items()})
    return FeatureRow(city="Karachi", hour=hour, observed=observation, feature_values=values,
                      quality=quality, observation_quality=quality,
                      features=columns if columns is not None else {"temperature_c": temperature})


def input_snapshots(rows=None):
    rows = [input_row()] if rows is None else rows
    features = FeatureRun(run_id="validation-features", city="Karachi", mode="fixtures",
                          as_of=rows[-1].hour if rows else HOUR, timezone="Asia/Karachi",
                          rows=rows, input_record_count=len(rows))
    return features, build_targets(features)


class AnalyticsValidationTests(unittest.TestCase):
    def test_copied_causal_feature_values_must_obey_physical_metric_bounds(self):
        features, dataset = input_snapshots()
        for metric, value in ((Metric.PRECIPITATION, -1), (Metric.HUMIDITY, 101),
                              (Metric.RAIN_PROBABILITY, 1.1), (Metric.WIND_DIRECTION, 360)):
            with self.subTest(metric=metric):
                row = features.rows[0].model_copy(update={"feature_values": {**features.rows[0].feature_values, metric: value}})
                copied = features.model_copy(update={"rows": [row]})
                with self.assertRaises(AnalyticsError) as failure:
                    validated_snapshots(copied, dataset)
                self.assertEqual(failure.exception.code, "invalid_dataset")

    def test_nested_nonfinite_policy_json_becomes_an_analytics_error(self):
        features, dataset = input_snapshots()
        for invalid in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(invalid=invalid):
                copied = features.model_copy(update={"policy": {"invalid_numeric_setting": invalid}})
                with self.assertRaises(AnalyticsError) as failure:
                    validated_snapshots(copied, dataset)
                self.assertEqual(failure.exception.code, "invalid_dataset")

    def test_unrepresentable_future_horizon_becomes_an_analytics_error(self):
        hour = datetime(9999, 12, 31, 23, tzinfo=timezone.utc)
        features = FeatureRun(run_id="end-of-time", city="Karachi", mode="fixtures", as_of=hour,
                              timezone="Asia/Karachi", rows=[input_row(hour)], input_record_count=1)
        dataset = TargetDataset(dataset_id="end-targets", feature_run_id=features.run_id,
                                city="Karachi", mode="fixtures", as_of=hour, rows=[])
        with self.assertRaises(AnalyticsError) as failure:
            validated_snapshots(features, dataset)
        self.assertEqual(failure.exception.code, "invalid_dataset")

    def test_identity_cutoff_and_requested_scope_mismatches_are_rejected(self):
        features, dataset = input_snapshots()
        for updates in ({"city": "Lahore"}, {"mode": "live"},
                        {"as_of": HOUR + timedelta(hours=1)}, {"feature_run_id": "other-features"}):
            with self.subTest(updates=updates), self.assertRaises(AnalyticsError):
                validated_snapshots(features, dataset.model_copy(update=updates))
        for selector in ({"city": "Lahore"}, {"mode": "live"}):
            with self.subTest(selector=selector), self.assertRaises(AnalyticsError):
                validated_snapshots(features, dataset, **selector)

    def test_legitimate_negative_derived_features_and_temperature_are_preserved(self):
        row = input_row(temperature=-5, columns={"temperature_c": -5,
                        "temperature_c__change_1h": -2, "wind_direction_sin": -.5})
        features, dataset = input_snapshots([row])
        checked_features, checked_dataset = validated_snapshots(features, dataset)
        self.assertEqual(checked_features.rows[0].feature_values[Metric.TEMPERATURE], -5)
        self.assertEqual(checked_features.rows[0].features["temperature_c__change_1h"], -2)
        self.assertEqual(checked_features.rows[0].features["wind_direction_sin"], -.5)
        self.assertEqual(checked_dataset, dataset)

    def test_empty_validated_snapshots_and_dictionary_inputs_remain_supported(self):
        features, dataset = input_snapshots([])
        checked_features, checked_dataset = validated_snapshots(features.model_dump(mode="json"),
                                                               dataset.model_dump(mode="json"),
                                                               city="Karachi", mode="fixtures")
        self.assertEqual(checked_features, features)
        self.assertEqual(checked_dataset, dataset)
        self.assertEqual(checked_dataset.rows, [])


if __name__ == "__main__":
    unittest.main()
