"""Historical archive provenance, availability and normalization checks."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentweather.backfill.archive import load_archive
from agentweather.config import Settings
from agentweather.metrics import Metric

FIXTURES = Path(__file__).parent / "fixtures"
HISTORY = FIXTURES / "history"
NOW = datetime(2026, 11, 16, 12, tzinfo=timezone.utc)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = Settings(_env_file=None)
        self.manifest = json.loads((HISTORY / "manifest.json").read_text(encoding="utf-8"))
        self.record = json.loads((HISTORY / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])

    def write_archive(self, manifest=None, records=None, *, raw_text=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        (path / "manifest.json").write_text(json.dumps(manifest or self.manifest), encoding="utf-8")
        content = raw_text if raw_text is not None else "\n".join(json.dumps(row) for row in (records if records is not None else [self.record]))
        (path / "records.jsonl").write_text(content, encoding="utf-8")
        return path

    def load(self, path, settings=None, clock=None):
        return load_archive(path, settings=settings or self.settings, clock=clock or (lambda: NOW))

    def provider(self, source, filename):
        manifest = dict(self.manifest, format="provider_payloads", units={})
        row = {"source": source, "available_at": "2026-11-16T07:05:00Z",
               "payload": json.loads((FIXTURES / filename).read_text(encoding="utf-8"))}
        return manifest, row

    def test_fixture_has_72_unique_hours_and_stable_ids_across_imports(self):
        first = self.load(HISTORY)
        later = self.load(HISTORY, clock=lambda: NOW + timedelta(hours=1))
        self.assertEqual(first.mode, "fixtures")
        self.assertEqual(first.input_record_count, 73)
        self.assertEqual(first.duplicate_count, 1)
        self.assertEqual(len(first.runs), 72)
        self.assertEqual(first.archive_id, later.archive_id)
        self.assertEqual([run.run_id for run in first.runs], [run.run_id for run in later.runs])
        self.assertNotEqual(first.imported_at, later.imported_at)
        self.assertEqual(first.runs[0].finished_at, datetime(2026, 11, 12, 7, 5, tzinfo=timezone.utc))

    def test_canonical_units_zero_values_and_original_provenance_survive(self):
        row = dict(self.record, observed_at="2026-11-12T12:00:00+05:00", available_at="2026-11-12T12:05:00+05:00")
        row["measurements"] = dict(row["measurements"], precipitation_mm=0, uv_index=0)
        archive = self.load(self.write_archive(records=[row]))
        record = archive.runs[0].records[0]
        self.assertEqual(record.observation.source_observed_at.hour, 7)
        self.assertEqual(record.observation.received_at.tzinfo, timezone.utc)
        self.assertEqual(record.observation.measurements[Metric.PRECIPITATION], 0)
        self.assertEqual(record.observation.measurements[Metric.UV], 0)
        self.assertEqual(record.payload["archive_provenance"]["origin"], self.manifest["origin"])
        self.assertEqual(record.observation.measurements[Metric.RAIN_PROBABILITY], 0.99)

    def test_weather_payload_reuses_current_provider_parser_semantics(self):
        manifest, row = self.provider("openweather_weather", "openweather_weather.json")
        record = self.load(self.write_archive(manifest, [row])).runs[0].records[0]
        self.assertEqual(record.observation.measurements[Metric.TEMPERATURE], 29.5)
        self.assertIsNone(record.observation.measurements[Metric.PRECIPITATION])
        self.assertEqual(record.observation.auxiliary["rain_rate_mm_per_hour"], 0.6)
        self.assertEqual(record.payload["archive_record"]["payload"]["main"]["temp"], 29.5)

    def test_air_payload_retains_concentrations_and_ordinal_scale(self):
        manifest, row = self.provider("openweather_air", "openweather_air.json")
        observation = self.load(self.write_archive(manifest, [row])).runs[0].records[0].observation
        self.assertEqual(observation.pollutant_unit, "ug/m3")
        self.assertEqual(observation.pollutant_values["pm2_5"], 62.4)
        self.assertIsNone(observation.measurements[Metric.AQI])
        self.assertEqual(observation.auxiliary["openweather_aqi_category"], 4)

    def test_aqicn_scale_and_pinned_station_require_explicit_confirmation(self):
        manifest, row = self.provider("aqicn", "aqicn.json")
        manifest["aqi_standard"] = "UNVERIFIED"
        unverified = self.load(self.write_archive(manifest, [row])).runs[0].records[0].observation
        self.assertIsNone(unverified.measurements[Metric.AQI])
        self.assertEqual(unverified.pollutant_unit, "individual_AQI")
        manifest["aqi_standard"] = "US_EPA"
        verified = self.load(self.write_archive(manifest, [row])).runs[0].records[0].observation
        self.assertEqual(verified.measurements[Metric.AQI], 156)
        with self.assertRaises(ValueError):
            self.load(self.write_archive(manifest, [row]), settings=Settings(_env_file=None, aqicn_station_id=999))

    def test_recorded_availability_cannot_be_missing_or_precede_measurement(self):
        for available in (None, "2026-11-12T06:00:00Z"):
            with self.subTest(available=available), self.assertRaises(ValueError):
                self.load(self.write_archive(records=[dict(self.record, available_at=available)]))

    def test_assumed_availability_is_explicit_and_marked(self):
        manifest = dict(self.manifest, availability_policy="assumed_delay", assumed_delay_seconds=300)
        row = dict(self.record, available_at=None)
        archive = self.load(self.write_archive(manifest, [row]))
        observation = archive.runs[0].records[0].observation
        self.assertEqual(observation.received_at - observation.source_observed_at, timedelta(minutes=5))
        self.assertIn("historical_availability_assumed", observation.warnings)
        for invalid_manifest, invalid_record in (
            (dict(manifest, assumed_delay_seconds=None), row),
            (manifest, self.record),
            (dict(self.manifest, assumed_delay_seconds=300), self.record),
        ):
            with self.subTest(manifest=invalid_manifest), self.assertRaises(ValueError):
                self.load(self.write_archive(invalid_manifest, [invalid_record]))

    def test_delayed_original_publication_keeps_measured_labels_without_backdating(self):
        row = dict(self.record, available_at="2026-11-15T13:00:00Z")
        record = self.load(self.write_archive(records=[row])).runs[0].records[0]
        self.assertEqual(record.status, "ok")
        self.assertEqual(record.received_at, datetime(2026, 11, 15, 13, tzinfo=timezone.utc))
        self.assertIn("historical_delayed_publication", record.observation.warnings)
        self.assertGreater(record.source_age_seconds, 10800)

    def test_canonical_wrong_units_or_unverified_aqi_are_rejected(self):
        for manifest in (dict(self.manifest, units={}),
                         dict(self.manifest, units={**self.manifest["units"], "temperature_c": "°F"}),
                         dict(self.manifest, aqi_standard="UNVERIFIED")):
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                self.load(self.write_archive(manifest))

    def test_invalid_physical_values_and_ambiguous_times_are_rejected(self):
        for changes in ({"humidity_pct": 101}, {"wind_direction_deg": 360}, {"uv_index": -1}, {"precipitation_mm": True}):
            row = dict(self.record, measurements={**self.record["measurements"], **changes})
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.load(self.write_archive(records=[row]))
        for timestamp in ("2026-11-12T07:00:00", "2026-11-12T07:00:00+05:99", "2026-11-12T07:15:00Z"):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                self.load(self.write_archive(records=[dict(self.record, observed_at=timestamp)]))

    def test_path_escape_empty_archive_and_invalid_json_fail_before_writes(self):
        for file_name in ("../outside.jsonl", "/outside.jsonl"):
            with self.subTest(file_name=file_name), self.assertRaises(ValueError):
                self.load(self.write_archive(dict(self.manifest, records_file=file_name)))
        for content in ("", "[]", "not json", '{"source":"historical_archive","measurements":{"aqi":NaN}}',
                        '{"source":"historical_archive","measurements":{"aqi":1e999}}'):
            path = self.write_archive(raw_text=content)
            before = sorted(item.name for item in path.iterdir())
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.load(path)
            self.assertEqual(before, sorted(item.name for item in path.iterdir()))

    def test_city_provenance_missing_location_and_outside_station_are_rejected(self):
        for manifest in (dict(self.manifest, city="Lahore"), dict(self.manifest, origin=" "),
                         {key: value for key, value in self.manifest.items() if key != "description"}):
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                self.load(self.write_archive(manifest))
        for coordinates in ({"latitude": None}, {"latitude": 31.52, "longitude": 74.35}):
            with self.subTest(coordinates=coordinates), self.assertRaises(ValueError):
                self.load(self.write_archive(records=[dict(self.record, **coordinates)]))

    def test_distinct_revision_events_preserve_a_b_a_reversions(self):
        rows = []
        for temperature, minute in ((20, 5), (30, 10), (20, 20)):
            row = dict(self.record, available_at=f"2026-11-12T07:{minute:02d}:00Z",
                       measurements={**self.record["measurements"], "temperature_c": temperature})
            rows.append(row)
        archive = self.load(self.write_archive(records=[rows[0], *rows]))
        self.assertEqual(archive.input_record_count, 4)
        self.assertEqual(archive.duplicate_count, 1)
        self.assertEqual(len(archive.runs), 3)
        self.assertEqual([run.records[0].observation.measurements[Metric.TEMPERATURE] for run in archive.runs], [20, 30, 20])

    def test_credentials_are_redacted_without_losing_raw_weather_fields(self):
        manifest, row = self.provider("openweather_weather", "openweather_weather.json")
        row["payload"].update(message="echo test-weather-key", token="test-aqicn-token")
        settings = Settings(_env_file=None, openweather_api_key="test-weather-key", aqicn_api_token="test-aqicn-token")
        archive = self.load(self.write_archive(manifest, [row]), settings=settings)
        content = archive.model_dump_json()
        self.assertNotIn("test-weather-key", content)
        self.assertNotIn("test-aqicn-token", content)
        self.assertEqual(archive.runs[0].records[0].payload["archive_record"]["payload"]["main"]["temp"], 29.5)

    def test_manifest_controls_mode_without_relabelling_synthetic_fixture(self):
        synthetic = self.load(self.write_archive())
        declared_real = self.load(self.write_archive(dict(self.manifest, kind="historical_archive")))
        self.assertEqual(synthetic.mode, "fixtures")
        self.assertEqual(declared_real.mode, "live")
        self.assertTrue(all(run.mode == "fixtures" for run in synthetic.runs))

    def test_future_events_and_provider_timestamp_overrides_are_rejected(self):
        row = dict(self.record, observed_at="2026-11-17T07:00:00Z", available_at="2026-11-17T07:05:00Z")
        with self.assertRaises(ValueError):
            self.load(self.write_archive(records=[row]))
        manifest, provider = self.provider("openweather_weather", "openweather_weather.json")
        provider["observed_at"] = "2026-11-16T06:00:00Z"
        with self.assertRaises(ValueError):
            self.load(self.write_archive(manifest, [provider]))


if __name__ == "__main__":
    unittest.main()
