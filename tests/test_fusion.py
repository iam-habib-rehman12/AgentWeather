"""Causal fusion checks using synthetic provider records, without HTTP or model fitting."""

from datetime import datetime, timedelta, timezone
import os
import unittest
from unittest.mock import patch

from agentweather.config import Settings
from agentweather.ingestion.models import CollectionRecord, ProviderObservation
from agentweather.metrics import Metric
from agentweather.features.fusion import fuse_records


HOUR = datetime(2026, 11, 16, 7, tzinfo=timezone.utc)


def sample(*, source="openweather_weather", at=HOUR, received=None, values=None,
           auxiliary=None, pollutants=None, pollutant_unit=None, aqi_standard="UNVERIFIED",
           run_id="sample", city="Karachi", observation_city=None, status="ok", mode="fixtures"):
    received = received or at
    measurements = {metric: None for metric in Metric}
    measurements.update(values or {})
    observation = ProviderObservation(
        source=source, city=observation_city or city, source_observed_at=at,
        received_at=received, measurements=measurements, aqi_standard=aqi_standard,
        pollutant_values=pollutants or {}, pollutant_unit=pollutant_unit,
        latitude=24.8607, longitude=67.0011, station_id="100001" if source == "aqicn" else None,
        auxiliary=auxiliary or {},
    )
    return CollectionRecord(
        run_id=run_id, source=source, city=city, mode=mode, status=status,
        received_at=received, endpoint="https://example.test/provider", observation=observation,
        payload={"kind": "synthetic_test_record"},
    )


class FusionTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = Settings(_env_file=None)

    def fuse(self, records, *, start=HOUR, end=HOUR, as_of=HOUR + timedelta(hours=1)):
        return fuse_records(records, settings=self.settings, mode="fixtures", as_of=as_of, start=start, end=end)

    def test_delayed_observation_can_be_a_label_but_not_an_earlier_feature(self):
        record = sample(received=HOUR + timedelta(minutes=5), values={Metric.TEMPERATURE: 30})
        rows, _ = self.fuse([record])
        self.assertEqual(rows[0].observed.temperature_c, 30)
        self.assertIsNone(rows[0].feature_values[Metric.TEMPERATURE])
        self.assertEqual(rows[0].quality[Metric.TEMPERATURE].status, "missing")
        self.assertEqual(rows[0].observation_quality[Metric.TEMPERATURE].received_at, record.received_at)

    def test_feature_cutoff_uses_both_record_and_observation_receipt_times(self):
        original = sample(values={Metric.TEMPERATURE: 30})
        late = HOUR + timedelta(minutes=5)
        for record in (
            original.model_copy(update={"received_at": late}),
            original.model_copy(update={"observation": original.observation.model_copy(update={"received_at": late})}),
        ):
            with self.subTest(record=record):
                rows, _ = self.fuse([record])
                self.assertIsNone(rows[0].feature_values[Metric.TEMPERATURE])
                self.assertEqual(rows[0].observed.temperature_c, 30)

    def test_current_hour_source_priority_does_not_average_providers(self):
        weather = sample(values={Metric.TEMPERATURE: 30, Metric.HUMIDITY: 50}, run_id="weather")
        aqicn = sample(source="aqicn", values={Metric.TEMPERATURE: 32, Metric.HUMIDITY: 70}, run_id="aqicn")
        rows, _ = self.fuse([aqicn, weather])
        self.assertEqual(rows[0].feature_values[Metric.TEMPERATURE], 30)
        self.assertEqual(rows[0].observed.humidity_pct, 50)
        self.assertEqual(rows[0].quality[Metric.TEMPERATURE].source, "openweather_weather")

    def test_sparse_primary_provider_falls_back_per_metric(self):
        weather = sample(values={Metric.TEMPERATURE: None, Metric.HUMIDITY: 50})
        aqicn = sample(source="aqicn", values={Metric.TEMPERATURE: 32, Metric.HUMIDITY: 70})
        rows, _ = self.fuse([weather, aqicn])
        self.assertEqual(rows[0].feature_values[Metric.TEMPERATURE], 32)
        self.assertEqual(rows[0].feature_values[Metric.HUMIDITY], 50)
        self.assertEqual(rows[0].quality[Metric.TEMPERATURE].source, "aqicn")

    def test_carry_prefers_freshest_available_measurement(self):
        weather = sample(at=HOUR - timedelta(hours=2), values={Metric.TEMPERATURE: 30})
        aqicn = sample(source="aqicn", at=HOUR - timedelta(hours=1), values={Metric.TEMPERATURE: 32})
        rows, _ = self.fuse([weather, aqicn])
        self.assertEqual(rows[0].feature_values[Metric.TEMPERATURE], 32)
        self.assertEqual(rows[0].quality[Metric.TEMPERATURE].source, "aqicn")
        self.assertEqual(rows[0].quality[Metric.TEMPERATURE].age_hours, 1)

    def test_carry_expires_from_original_sample_and_never_fills_labels(self):
        record = sample(received=HOUR + timedelta(minutes=5), values={Metric.TEMPERATURE: 30})
        rows, _ = self.fuse([record], end=HOUR + timedelta(hours=3), as_of=HOUR + timedelta(hours=3))
        self.assertIsNone(rows[0].feature_values[Metric.TEMPERATURE])
        self.assertEqual(rows[1].feature_values[Metric.TEMPERATURE], 30)
        self.assertEqual(rows[2].feature_values[Metric.TEMPERATURE], 30)
        self.assertEqual(rows[1].quality[Metric.TEMPERATURE].status, "carried")
        self.assertEqual(rows[2].quality[Metric.TEMPERATURE].measurement_at, HOUR)
        self.assertEqual(rows[2].quality[Metric.TEMPERATURE].age_hours, 2)
        self.assertIsNone(rows[3].feature_values[Metric.TEMPERATURE])
        self.assertTrue(all(row.observed.temperature_c is None for row in rows[1:]))

    def test_interval_specific_outputs_are_not_carried_and_zero_survives(self):
        record = sample(values={Metric.PRECIPITATION: 0, Metric.RAIN_PROBABILITY: 0})
        rows, _ = self.fuse([record], end=HOUR + timedelta(hours=1))
        self.assertEqual(rows[0].feature_values[Metric.PRECIPITATION], 0)
        self.assertEqual(rows[0].observed.rain_probability, 0)
        self.assertIsNone(rows[1].feature_values[Metric.PRECIPITATION])
        self.assertIsNone(rows[1].feature_values[Metric.RAIN_PROBABILITY])
        self.assertIsNone(rows[1].observed.precipitation_mm)

    def test_unaligned_precipitation_is_not_relabelled_as_a_different_hour_total(self):
        at = HOUR + timedelta(minutes=15)
        record = sample(at=at, values={Metric.PRECIPITATION: 2, Metric.TEMPERATURE: 30})
        rows, _ = self.fuse([record], start=HOUR + timedelta(hours=1), end=HOUR + timedelta(hours=1))
        self.assertEqual(rows[0].observed.temperature_c, 30)
        self.assertIsNone(rows[0].observed.precipitation_mm)
        self.assertIsNone(rows[0].feature_values[Metric.PRECIPITATION])

    def test_missing_metrics_stay_null_and_calm_wind_has_no_direction(self):
        record = sample(values={Metric.HUMIDITY: 0, Metric.WIND_SPEED: 0, Metric.WIND_DIRECTION: 0})
        rows, _ = self.fuse([record])
        self.assertEqual(rows[0].feature_values[Metric.HUMIDITY], 0)
        self.assertEqual(rows[0].feature_values[Metric.WIND_SPEED], 0)
        self.assertIsNone(rows[0].feature_values[Metric.UV])
        self.assertIsNone(rows[0].feature_values[Metric.WIND_DIRECTION])
        self.assertIsNone(rows[0].observed.wind_direction_deg)

    def test_future_records_cannot_change_an_existing_hour(self):
        old = sample(values={Metric.TEMPERATURE: 30})
        future = sample(at=HOUR + timedelta(hours=2), values={Metric.TEMPERATURE: 100}, run_id="future")
        before, _ = self.fuse([old], end=HOUR + timedelta(hours=1))
        after, _ = self.fuse([old, future], end=HOUR + timedelta(hours=1))
        self.assertEqual([row.model_dump() for row in before], [row.model_dump() for row in after])

    def test_same_event_replay_is_deduplicated_and_input_order_independent(self):
        original = sample(values={Metric.TEMPERATURE: 30}, run_id="first")
        repeated = sample(values={Metric.TEMPERATURE: 30}, run_id="later")
        forward, counts = self.fuse([original, repeated])
        reverse, _ = self.fuse([repeated, original])
        self.assertEqual(forward[0].feature_values[Metric.TEMPERATURE], 30)
        self.assertEqual(forward[0].quality[Metric.TEMPERATURE].received_at, HOUR)
        self.assertEqual(forward[0].model_dump(), reverse[0].model_dump())
        self.assertGreaterEqual(sum(counts.values()), 1)

    def test_reversion_to_an_earlier_value_is_preserved_as_a_new_revision(self):
        original = sample(values={Metric.TEMPERATURE: 30}, run_id="original")
        changed = sample(received=HOUR + timedelta(minutes=10), values={Metric.TEMPERATURE: 40}, run_id="changed")
        reverted = sample(received=HOUR + timedelta(minutes=20), values={Metric.TEMPERATURE: 30}, run_id="reverted")
        rows, _ = self.fuse([reverted, original, changed], end=HOUR + timedelta(hours=1))
        self.assertEqual(rows[0].feature_values[Metric.TEMPERATURE], 30)
        self.assertEqual(rows[0].observed.temperature_c, 30)
        self.assertEqual(rows[1].feature_values[Metric.TEMPERATURE], 30)
        self.assertEqual(rows[1].quality[Metric.TEMPERATURE].received_at, reverted.received_at)

    def test_later_revision_is_used_only_after_its_receipt_cutoff(self):
        original = sample(values={Metric.TEMPERATURE: 30}, run_id="first")
        revision = sample(received=HOUR + timedelta(minutes=10), values={Metric.TEMPERATURE: 40}, run_id="revision")
        rows, _ = self.fuse([revision, original], end=HOUR + timedelta(hours=1))
        self.assertEqual(rows[0].feature_values[Metric.TEMPERATURE], 30)
        self.assertEqual(rows[0].observed.temperature_c, 40)
        self.assertEqual(rows[1].feature_values[Metric.TEMPERATURE], 40)
        self.assertEqual(rows[1].quality[Metric.TEMPERATURE].received_at, revision.received_at)

    def test_failed_stale_wrong_city_mixed_mode_and_future_receipts_are_excluded(self):
        good = sample(values={Metric.TEMPERATURE: 30})
        invalid = [
            sample(values={Metric.TEMPERATURE: 100}, status="error", run_id="error"),
            sample(values={Metric.TEMPERATURE: 100}, status="stale", run_id="stale"),
            sample(values={Metric.TEMPERATURE: 100}, city="Lahore", run_id="city"),
            sample(values={Metric.TEMPERATURE: 100}, observation_city="Lahore", run_id="observation-city"),
            sample(values={Metric.TEMPERATURE: 100}, mode="live", run_id="mode"),
            sample(received=HOUR + timedelta(hours=2), values={Metric.TEMPERATURE: 100}, run_id="after-as-of"),
        ]
        rows, counts = self.fuse([good, *invalid])
        self.assertEqual(rows[0].feature_values[Metric.TEMPERATURE], 30)
        self.assertEqual(sum(counts.values()), len(invalid))

    def test_provider_timestamp_after_receipt_is_excluded(self):
        future_dated = sample(at=HOUR, received=HOUR - timedelta(minutes=1), values={Metric.TEMPERATURE: 30})
        rows, counts = self.fuse([future_dated])
        self.assertIsNone(rows[0].feature_values[Metric.TEMPERATURE])
        self.assertEqual(sum(counts.values()), 1)

    def test_aqi_scale_and_pollutant_units_stay_separate(self):
        air = sample(source="openweather_air", auxiliary={"openweather_aqi_category": 4},
                     pollutants={"pm2_5": 62.4}, pollutant_unit="ug/m3", aqi_standard="OPENWEATHER_1_TO_5")
        aqicn = sample(source="aqicn", auxiliary={"reported_aqi": 156}, pollutants={"pm25": 156},
                       pollutant_unit="individual_AQI")
        rows, _ = self.fuse([air, aqicn])
        self.assertIsNone(rows[0].feature_values[Metric.AQI])
        self.assertEqual(rows[0].auxiliary_values["openweather_air__pm2_5_ug_m3"], 62.4)
        self.assertEqual(rows[0].auxiliary_values["aqicn__pm25_individual_aqi"], 156)
        verified = sample(source="aqicn", values={Metric.AQI: 156}, aqi_standard="US_EPA")
        verified_rows, _ = self.fuse([air, verified])
        self.assertEqual(verified_rows[0].feature_values[Metric.AQI], 156)

    def test_newest_wind_direction_is_selected_without_scalar_averaging(self):
        old = sample(at=HOUR - timedelta(minutes=30), values={Metric.WIND_SPEED: 3, Metric.WIND_DIRECTION: 359})
        new = sample(values={Metric.WIND_SPEED: 3, Metric.WIND_DIRECTION: 1})
        rows, _ = self.fuse([old, new])
        self.assertEqual(rows[0].feature_values[Metric.WIND_DIRECTION], 1)
        self.assertEqual(rows[0].observed.wind_direction_deg, 1)

    def test_explicit_empty_grid_preserves_one_row_per_hour(self):
        rows, counts = self.fuse([], end=HOUR + timedelta(hours=2), as_of=HOUR + timedelta(hours=2))
        self.assertEqual([row.hour for row in rows], [HOUR + timedelta(hours=index) for index in range(3)])
        self.assertTrue(all(value is None for row in rows for value in row.feature_values.values()))
        self.assertTrue(all(row.observed.temperature_c is None for row in rows))
        self.assertEqual(sum(counts.values()), 0)

    def test_naive_unaligned_reversed_and_future_grid_bounds_are_rejected(self):
        arguments = (
            {"as_of": HOUR.replace(tzinfo=None)},
            {"start": HOUR + timedelta(minutes=1)},
            {"end": HOUR + timedelta(minutes=1)},
            {"start": HOUR + timedelta(hours=1), "end": HOUR},
            {"end": HOUR + timedelta(hours=2)},
        )
        for values in arguments:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.fuse([], **values)


if __name__ == "__main__":
    unittest.main()
