"""Checks for exact joins, actual label provenance and matured forecast horizons."""

from datetime import datetime, timedelta, timezone
import unittest

from agentweather.backfill.targets import build_targets
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FeatureRow, FeatureRun, ValueQuality
from agentweather.metrics import Metric

START = datetime(2026, 11, 12, 7, tzinfo=timezone.utc)


def feature_row(index, *, precipitation=0.0, probability=0.99):
    hour = START + timedelta(hours=index)
    values = {Metric.AQI: 100 + index, Metric.TEMPERATURE: 20 + index / 10,
              Metric.PRECIPITATION: precipitation, Metric.RAIN_PROBABILITY: probability,
              Metric.HUMIDITY: 50.0, Metric.UV: 1.0, Metric.WIND_SPEED: 3.0,
              Metric.WIND_DIRECTION: 350.0}
    source = "historical_archive"
    quality = {metric: ValueQuality(status="observed", source=source, run_id=f"input-{index}",
                                    measurement_at=hour, received_at=hour, age_hours=0) for metric in Metric}
    return FeatureRow(city="Karachi", hour=hour,
                      observed=HourlyObservation(city="Karachi", observed_at=hour,
                                                 **{metric.value: value for metric, value in values.items()},
                                                 sources={metric: source for metric in Metric}),
                      feature_values=values, quality=quality, observation_quality=quality,
                      features={"temperature_c": values[Metric.TEMPERATURE], "hour": float(hour.hour)})


def feature_run(rows, *, as_of=None):
    return FeatureRun(run_id="feature-run", city="Karachi", mode="fixtures",
                      as_of=as_of if as_of is not None else rows[-1].hour,
                      timezone="Asia/Karachi", rows=rows, input_record_count=len(rows))


class TargetJoinTests(unittest.TestCase):
    def test_regular_72_hour_run_keeps_newest_24_inputs_forecast_only(self):
        rows = [feature_row(index, precipitation=float(index % 2)) for index in range(72)]
        dataset = build_targets(feature_run(rows))
        self.assertEqual(dataset.summary()["partition_counts"], {
            "labelled": 48, "partial": 0, "unlabelled": 0, "forecast_only": 24,
        })
        self.assertTrue(all(value == 48 for value in dataset.summary()["label_counts"].values()))
        self.assertEqual(dataset.rows[0].targets[Metric.TEMPERATURE], rows[24].observed.temperature_c)
        self.assertTrue(all(all(value is None for value in row.targets.values()) for row in dataset.rows[-24:]))

    def test_timestamp_gap_does_not_shift_target_to_next_row(self):
        rows = [feature_row(index) for index in range(49) if index != 24]
        dataset = build_targets(feature_run(rows))
        self.assertEqual(dataset.rows[0].valid_at, START + timedelta(hours=24))
        self.assertEqual(dataset.rows[0].partition, "unlabelled")
        self.assertEqual(dataset.rows[0].target_quality[Metric.TEMPERATURE].reason, "target_hour_missing")
        self.assertEqual(dataset.rows[1].targets[Metric.TEMPERATURE], feature_row(25).observed.temperature_c)

    def test_origin_range_keeps_target_context_beyond_export_end(self):
        run = feature_run([feature_row(index) for index in range(49)])
        dataset = build_targets(run, start=START + timedelta(hours=1), end=START + timedelta(hours=2))
        self.assertEqual(len(dataset.rows), 2)
        self.assertEqual(dataset.rows[0].feature_timestamp, START + timedelta(hours=1))
        self.assertEqual(dataset.rows[0].targets[Metric.TEMPERATURE], feature_row(25).observed.temperature_c)
        self.assertEqual(dataset.rows[1].targets[Metric.TEMPERATURE], feature_row(26).observed.temperature_c)

    def test_invalid_origin_ranges_are_rejected(self):
        run = feature_run([feature_row(index) for index in range(25)])
        for bounds in ({"start": START.replace(tzinfo=None)}, {"end": START + timedelta(minutes=1)},
                       {"start": START + timedelta(hours=2), "end": START},
                       {"end": START + timedelta(hours=25)}):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                build_targets(run, **bounds)

    def test_targets_use_observations_not_filled_input_values(self):
        rows = [feature_row(index) for index in range(25)]
        observed = rows[24].observed.model_copy(update={"temperature_c": None})
        rows[24] = rows[24].model_copy(update={"observed": observed})
        dataset = build_targets(feature_run(rows))
        self.assertIsNone(dataset.rows[0].targets[Metric.TEMPERATURE])
        self.assertEqual(rows[24].feature_values[Metric.TEMPERATURE], 22.4)
        self.assertEqual(dataset.rows[0].partition, "partial")

    def test_imputed_target_provenance_cannot_become_truth(self):
        rows = [feature_row(index) for index in range(25)]
        provenance = dict(rows[24].observation_quality)
        provenance[Metric.TEMPERATURE] = provenance[Metric.TEMPERATURE].model_copy(update={"status": "carried"})
        rows[24] = rows[24].model_copy(update={"observation_quality": provenance})
        dataset = build_targets(feature_run(rows))
        self.assertIsNone(dataset.rows[0].targets[Metric.TEMPERATURE])
        self.assertEqual(dataset.rows[0].target_quality[Metric.TEMPERATURE].reason, "target_not_measured")

    def test_late_or_absent_label_provenance_remains_missing(self):
        for changes in ({"received_at": START + timedelta(hours=25)}, {"source": None},
                        {"measurement_at": None}, {"measurement_at": START + timedelta(hours=23)}):
            with self.subTest(changes=changes):
                rows = [feature_row(index) for index in range(25)]
                provenance = dict(rows[24].observation_quality)
                provenance[Metric.TEMPERATURE] = provenance[Metric.TEMPERATURE].model_copy(update=changes)
                rows[24] = rows[24].model_copy(update={"observation_quality": provenance})
                dataset = build_targets(feature_run(rows))
                self.assertIsNone(dataset.rows[0].targets[Metric.TEMPERATURE])

    def test_precipitation_requires_exact_hour_interval(self):
        rows = [feature_row(index, precipitation=1) for index in range(25)]
        provenance = dict(rows[24].observation_quality)
        provenance[Metric.PRECIPITATION] = provenance[Metric.PRECIPITATION].model_copy(
            update={"measurement_at": rows[24].hour - timedelta(minutes=15)},
        )
        rows[24] = rows[24].model_copy(update={"observation_quality": provenance})
        dataset = build_targets(feature_run(rows))
        self.assertIsNone(dataset.rows[0].targets[Metric.PRECIPITATION])
        self.assertIsNone(dataset.rows[0].targets[Metric.RAIN_PROBABILITY])
        self.assertEqual(dataset.rows[0].target_quality[Metric.PRECIPITATION].reason, "precipitation_interval_mismatch")

    def test_rain_target_is_observed_event_not_provider_forecast_probability(self):
        for amount, probability, expected in ((0, 0.99, 0), (1, 0.01, 1)):
            with self.subTest(amount=amount):
                rows = [feature_row(index, precipitation=amount, probability=probability) for index in range(25)]
                dataset = build_targets(feature_run(rows))
                self.assertEqual(dataset.rows[0].targets[Metric.RAIN_PROBABILITY], expected)
                self.assertEqual(dataset.rows[0].target_quality[Metric.RAIN_PROBABILITY].derived_from, "precipitation_mm")

    def test_rain_threshold_is_explicit_and_missing_rain_does_not_mean_dry(self):
        rows = [feature_row(index, precipitation=0.2) for index in range(25)]
        dataset = build_targets(feature_run(rows), rain_event_threshold_mm=0.5)
        self.assertEqual(dataset.rows[0].targets[Metric.RAIN_PROBABILITY], 0)
        rows[24] = rows[24].model_copy(update={"observed": rows[24].observed.model_copy(update={"precipitation_mm": None})})
        self.assertIsNone(build_targets(feature_run(rows)).rows[0].targets[Metric.RAIN_PROBABILITY])

    def test_as_of_timezone_is_normalized_and_naive_cutoff_rejected(self):
        run = feature_run([feature_row(index) for index in range(25)])
        cutoff = run.as_of.astimezone(timezone(timedelta(hours=5)))
        self.assertEqual(build_targets(run, as_of=cutoff).as_of.tzinfo, timezone.utc)
        with self.assertRaises(ValueError):
            build_targets(run, as_of=cutoff.replace(tzinfo=None))

    def test_duplicate_out_of_order_and_mixed_city_rows_are_rejected(self):
        rows = [feature_row(0), feature_row(1)]
        for invalid in ([rows[0], rows[0]], list(reversed(rows)),
                        [rows[0], rows[1].model_copy(update={"city": "Lahore"})]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                build_targets(feature_run(invalid, as_of=START + timedelta(hours=1)))

    def test_invalid_schema_and_future_input_hours_are_rejected(self):
        run = feature_run([feature_row(index) for index in range(25)])
        with self.assertRaises(ValueError):
            build_targets(run.model_copy(update={"schema_version": 2}))
        with self.assertRaises(ValueError):
            build_targets(run, as_of=START + timedelta(hours=23))
        changed = list(run.rows)
        changed[-1] = changed[-1].model_copy(update={"features": {"different": 1}})
        with self.assertRaises(ValueError):
            build_targets(run.model_copy(update={"rows": changed}))

    def test_causal_input_guard_rejects_post_hour_receipt(self):
        row = feature_row(0)
        quality = dict(row.quality)
        quality[Metric.TEMPERATURE] = quality[Metric.TEMPERATURE].model_copy(update={"received_at": START + timedelta(minutes=5)})
        with self.assertRaises(ValueError):
            build_targets(feature_run([row.model_copy(update={"quality": quality})]))

    def test_target_source_identity_and_aqi_scale_are_checked(self):
        rows = [feature_row(index) for index in range(25)]
        provenance = dict(rows[24].observation_quality)
        provenance[Metric.AQI] = provenance[Metric.AQI].model_copy(update={"source": "openweather_air"})
        observed = rows[24].observed.model_copy(update={"sources": {**rows[24].observed.sources, Metric.AQI: "openweather_air"}})
        rows[24] = rows[24].model_copy(update={"observation_quality": provenance, "observed": observed})
        self.assertIsNone(build_targets(feature_run(rows)).rows[0].targets[Metric.AQI])

    def test_row_and_dataset_ids_are_stable_across_transient_run_ids(self):
        run = feature_run([feature_row(index) for index in range(25)])
        first = build_targets(run, availability_assumptions=["delay=300", "delay=300"])
        second = build_targets(run.model_copy(update={"run_id": "different-transient-id"}),
                               availability_assumptions=["delay=300"])
        self.assertEqual(first.dataset_id, second.dataset_id)
        self.assertEqual([row.row_id for row in first.rows], [row.row_id for row in second.rows])
        self.assertEqual(first.availability_assumptions, ["delay=300"])
        self.assertEqual(second.feature_run_id, "different-transient-id")
        self.assertEqual(build_targets(run, rain_event_threshold_mm=0).dataset_id,
                         build_targets(run, rain_event_threshold_mm=0.0).dataset_id)

    def test_invalid_rain_threshold_is_rejected(self):
        run = feature_run([feature_row(0)])
        for threshold in (-1, True, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                build_targets(run, rain_event_threshold_mm=threshold)

    def test_empty_feature_run_produces_empty_dataset(self):
        empty = FeatureRun(run_id="empty", city="Karachi", mode="fixtures", as_of=START,
                           timezone="Asia/Karachi", rows=[], input_record_count=0)
        dataset = build_targets(empty)
        self.assertEqual(dataset.rows, [])
        self.assertEqual(dataset.summary()["row_count"], 0)


if __name__ == "__main__":
    unittest.main()
