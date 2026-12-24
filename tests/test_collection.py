"""Module 2 integration: partial failures, causal timestamps and auditable storage."""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agentweather.cli import main
from agentweather.config import Settings
from agentweather.ingestion.collector import collect, credential_values
from agentweather.ingestion.errors import FetchError
from agentweather.ingestion.models import FetchResponse, RequestAttempt
from agentweather.ingestion.storage import save_run
from agentweather.metrics import Metric

FIXTURES = Path(__file__).parent / "fixtures"
NOW = datetime(2026, 11, 16, 7, 5, tzinfo=timezone.utc)


class FakeTransport:
    def __init__(self, replacements=None):
        self.replacements = replacements or {}
        self.calls = []

    def get_json(self, url, params, *, secrets=()):
        source = "aqicn" if "waqi.info" in url else "openweather_air" if "air_pollution" in url else "openweather_weather"
        self.calls.append((url, params))
        payload = self.replacements.get(source, json.loads((FIXTURES / f"{source}.json").read_text(encoding="utf-8")))
        if isinstance(payload, Exception):
            raise payload
        return FetchResponse(payload=payload, received_at=NOW, http_status=200, attempts=[
            RequestAttempt(attempt=1, received_at=NOW, http_status=200, payload=payload, raw_text=json.dumps(payload)),
        ])


class CollectionTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def settings(self, **values):
        return Settings(_env_file=None, **values)

    def live_settings(self, **values):
        return self.settings(openweather_api_key="test-weather-key", aqicn_api_token="test-aqicn-token", **values)

    def test_fixture_replay_never_calls_transport_and_preserves_source_times(self):
        transport = FakeTransport()
        run = collect(self.settings(), fixture_dir=FIXTURES, transport=transport)
        self.assertEqual(transport.calls, [])
        self.assertEqual(run.mode, "fixtures")
        self.assertEqual(run.status, "ok")
        self.assertEqual(run.started_at, NOW)
        self.assertFalse(run.summary()["live_requests_attempted"])
        self.assertEqual(len(run.records), 3)
        self.assertEqual(run.records[0].source_age_seconds, 300)
        self.assertIsNone(run.records[0].observation.measurements[Metric.UV])
        self.assertEqual(run.records[1].observation.pollutant_values["no"], 0)
        self.assertEqual(run.records[2].observation.auxiliary["reported_aqi"], 156)
        self.assertIsNone(run.records[2].observation.measurements[Metric.AQI])

    def test_live_requests_use_coordinates_metric_units_and_https(self):
        transport = FakeTransport()
        run = collect(self.live_settings(), transport=transport, clock=lambda: NOW)
        self.assertEqual(run.status, "ok")
        self.assertTrue(run.summary()["live_requests_attempted"])
        self.assertEqual(transport.calls[0][1]["units"], "metric")
        self.assertEqual(transport.calls[0][1]["lat"], 24.8607)
        self.assertTrue(all(url.startswith("https://") for url, _ in transport.calls))
        self.assertIn("geo:24.8607;67.0011", transport.calls[2][0])
        self.assertEqual(run.records[0].request_parameters["appid"], "[REDACTED]")

    def test_missing_credentials_do_not_construct_or_call_http(self):
        with patch("agentweather.ingestion.transport.JsonTransport") as transport:
            run = collect(self.settings(), clock=lambda: NOW)
        transport.assert_not_called()
        self.assertEqual(run.status, "failed")
        self.assertTrue(all(record.error_code == "missing_credentials" for record in run.records))
        self.assertFalse(run.summary()["live_requests_attempted"])

    def test_one_configured_provider_still_collects_without_the_other(self):
        transport = FakeTransport()
        run = collect(self.settings(openweather_api_key="test-weather-key"), transport=transport, clock=lambda: NOW)
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(run.status, "partial")
        self.assertEqual(run.records[2].error_code, "missing_credentials")

    def test_transport_failure_keeps_successes_and_failed_raw_attempt(self):
        failed = RequestAttempt(attempt=1, received_at=NOW, http_status=429, error_code="retry_deferred",
                                retry_after_seconds=120, payload={"message": "quota exceeded"})
        transport = FakeTransport({"aqicn": FetchError("rate_limited", "Collection deferred.", [failed])})
        run = collect(self.live_settings(), transport=transport, clock=lambda: NOW)
        self.assertEqual(run.status, "partial")
        self.assertEqual(run.records[0].status, "ok")
        self.assertEqual(run.records[2].payload, {"message": "quota exceeded"})
        self.assertEqual(run.records[2].attempts[0].retry_after_seconds, 120)

    def test_http_200_provider_error_is_logged_without_losing_weather(self):
        run = collect(self.live_settings(), transport=FakeTransport({"aqicn": {"status": "error", "data": "Unknown station"}}), clock=lambda: NOW)
        self.assertEqual(run.status, "partial")
        self.assertEqual(run.records[2].error_code, "provider_error")
        self.assertEqual(run.records[2].payload["status"], "error")

    def test_stale_and_future_records_are_retained_but_unusable(self):
        for timestamp, expected in ((NOW - timedelta(hours=4), "stale"), (NOW + timedelta(minutes=1), "error")):
            payload = json.loads((FIXTURES / "openweather_weather.json").read_text(encoding="utf-8"))
            payload["dt"] = int(timestamp.timestamp())
            with self.subTest(timestamp=timestamp):
                run = collect(self.live_settings(), transport=FakeTransport({"openweather_weather": payload}), clock=lambda: NOW)
                self.assertEqual(run.records[0].status, expected)
                self.assertIsNotNone(run.records[0].observation)
                self.assertEqual(run.records[0].payload["dt"], payload["dt"])

    def test_distant_station_is_rejected_even_with_ok_provider_status(self):
        payload = json.loads((FIXTURES / "aqicn.json").read_text(encoding="utf-8"))
        payload["data"]["city"]["geo"] = [31.52, 74.35]
        run = collect(self.live_settings(), transport=FakeTransport({"aqicn": payload}), clock=lambda: NOW)
        self.assertEqual(run.records[2].error_code, "location_mismatch")
        self.assertGreater(run.records[2].station_distance_km, 1000)
        self.assertIsNotNone(run.records[2].observation)

    def test_missing_location_is_rejected(self):
        payload = json.loads((FIXTURES / "aqicn.json").read_text(encoding="utf-8"))
        del payload["data"]["city"]["geo"]
        run = collect(self.live_settings(), transport=FakeTransport({"aqicn": payload}), clock=lambda: NOW)
        self.assertEqual(run.records[2].error_code, "location_missing")

    def test_station_pinning_checks_returned_id_and_scale_opt_in(self):
        transport = FakeTransport()
        run = collect(self.live_settings(aqicn_station_id=100001, aqicn_aqi_standard="US_EPA"), transport=transport, clock=lambda: NOW)
        self.assertIn("/feed/@100001/", transport.calls[2][0])
        self.assertEqual(run.records[2].observation.measurements[Metric.AQI], 156)
        rejected = collect(self.live_settings(aqicn_station_id=999), transport=FakeTransport(), clock=lambda: NOW)
        self.assertEqual(rejected.records[2].error_code, "station_mismatch")

    def test_missing_fixture_does_not_destroy_other_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            fixtures = Path(directory) / "fixtures"
            shutil.copytree(FIXTURES, fixtures)
            (fixtures / "aqicn.json").unlink()
            run = collect(self.settings(), fixture_dir=fixtures)
        self.assertEqual(run.status, "partial")
        self.assertEqual(run.records[2].error_code, "fixture_unavailable")

    def test_storage_redacts_credentials_in_all_nested_fields(self):
        settings = self.live_settings()
        payload = json.loads((FIXTURES / "openweather_weather.json").read_text(encoding="utf-8"))
        payload["message"] = "echo test-weather-key"
        payload["test-aqicn-token"] = "https://x.test?token=test-aqicn-token"
        run = collect(settings, transport=FakeTransport({"openweather_weather": payload}), clock=lambda: NOW)
        with tempfile.TemporaryDirectory() as directory:
            target = save_run(run, Path(directory), secrets=credential_values(settings))
            content = target.read_text(encoding="utf-8")
            self.assertIn("live", target.parts)
            self.assertNotIn("test-weather-key", content)
            self.assertNotIn("test-aqicn-token", content)
            document = json.loads(content)
        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(len(document["records"]), 3)
        self.assertEqual(document["records"][0]["payload"]["main"]["temp"], 29.5)

    def test_storage_refuses_overwrite_and_unsafe_run_id(self):
        run = collect(self.settings(), fixture_dir=FIXTURES)
        with tempfile.TemporaryDirectory() as directory:
            target = save_run(run, Path(directory))
            before = target.read_bytes()
            with self.assertRaises(FileExistsError):
                save_run(run, Path(directory))
            self.assertEqual(target.read_bytes(), before)
            with self.assertRaises(ValueError):
                save_run(run.model_copy(update={"run_id": "../../outside"}), Path(directory))

    def test_failed_atomic_write_cleans_temporary_file(self):
        run = collect(self.settings(), fixture_dir=FIXTURES)
        with tempfile.TemporaryDirectory() as directory:
            with patch("agentweather.ingestion.storage.os.link", side_effect=OSError("disk failure")), self.assertRaises(OSError):
                save_run(run, Path(directory))
            self.assertEqual(list(Path(directory).rglob("*.tmp")), [])
            self.assertEqual(list(Path(directory).rglob("*.json")), [])

    def test_non_utc_collection_clock_is_normalized_in_records_and_filenames(self):
        karachi_clock = datetime(2026, 11, 16, 12, 5, tzinfo=timezone(timedelta(hours=5)))
        run = collect(self.settings(), clock=lambda: karachi_clock)
        self.assertEqual(run.started_at.tzinfo, timezone.utc)
        self.assertEqual(run.finished_at.tzinfo, timezone.utc)
        self.assertTrue(all(record.received_at.tzinfo == timezone.utc for record in run.records))
        with tempfile.TemporaryDirectory() as directory:
            target = save_run(run, Path(directory))
        self.assertTrue(target.name.startswith("20261116T070500Z_"))

    def test_created_http_session_is_closed_after_collection(self):
        context = unittest.mock.MagicMock()
        context.__enter__.return_value = FakeTransport()
        with patch("agentweather.ingestion.transport.JsonTransport", return_value=context):
            run = collect(self.live_settings(), clock=lambda: NOW)
        self.assertEqual(run.status, "ok")
        context.__exit__.assert_called_once()

    def test_cli_fixture_checkpoint_has_success_exit_and_fixture_label(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            code = main(["collect", "--env-file", "nonexistent.env", "--fixtures", str(FIXTURES), "--output-dir", directory, "--json"])
            summary = json.loads(output.getvalue())
            self.assertTrue(Path(summary["output_file"]).exists())
        self.assertEqual(code, 0)
        self.assertEqual(summary["mode"], "fixtures")
        self.assertFalse(summary["live_requests_attempted"])

    def test_cli_without_keys_saves_failure_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            code = main(["collect", "--env-file", "nonexistent.env", "--output-dir", directory, "--json"])
            summary = json.loads(output.getvalue())
            self.assertTrue(Path(summary["output_file"]).exists())
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "failed")

    def test_cli_bad_manifest_fails_without_publishing_snapshot(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            code = main(["collect", "--env-file", "nonexistent.env", "--fixtures", directory, "--output-dir", directory, "--json"])
            self.assertEqual(list(Path(directory).rglob("*.json")), [])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output.getvalue())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
