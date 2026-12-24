"""Checks for time, metric and configuration errors that would corrupt later modules."""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from agentweather.cli import main
from agentweather.config import Settings
from agentweather.contracts import ForecastRecord, HourlyObservation
from agentweather.metrics import METRIC_SPECS, PUBLIC_METRIC_GROUPS, Metric


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_karachi_defaults_and_no_mandatory_secrets(self):
        settings = Settings(_env_file=None)
        self.assertEqual(settings.city, "Karachi")
        self.assertEqual(settings.timezone, "Asia/Karachi")
        self.assertEqual(settings.latitude, 24.8607)
        self.assertEqual(settings.missing_credentials("ingestion"), ["OPENWEATHER_API_KEY", "AQICN_API_TOKEN"])

    def test_environment_overrides_dotenv_and_blank_key_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("AGENTWEATHER_LATITUDE=24.9\nOPENWEATHER_API_KEY=\n", encoding="utf-8")
            with patch.dict(os.environ, {"AGENTWEATHER_LATITUDE": "25.0"}):
                settings = Settings(_env_file=env_file)
        self.assertEqual(settings.latitude, 25.0)
        self.assertIsNone(settings.openweather_api_key)

    def test_bad_coordinates_and_timezone_are_rejected(self):
        for values in ({"latitude": 91}, {"longitude": -181}, {"timezone": "Not/AZone"}, {"latitude": float("nan")}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                Settings(_env_file=None, **values)

    def test_other_city_requires_both_coordinates(self):
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, city="Lahore")
        self.assertEqual(Settings(_env_file=None, city="Lahore", latitude=31.52, longitude=74.35).city, "Lahore")

    def test_secrets_do_not_appear_in_repr_or_cli(self):
        secret = "test-key-never-display"
        with patch.dict(os.environ, {"OPENWEATHER_API_KEY": secret, "AQICN_API_TOKEN": secret}):
            self.assertNotIn(secret, repr(Settings(_env_file=None)))
            output = StringIO()
            with redirect_stdout(output):
                code = main(["doctor", "--env-file", "nonexistent.env", "--services", "ingestion", "--json"])
        self.assertEqual(code, 0)
        self.assertNotIn(secret, output.getvalue())
        self.assertFalse(json.loads(output.getvalue())["external_connections_tested"])

    def test_city_override_cannot_reuse_copied_karachi_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "AGENTWEATHER_CITY=Karachi\nAGENTWEATHER_LATITUDE=24.8607\nAGENTWEATHER_LONGITUDE=67.0011\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"AGENTWEATHER_CITY": "Lahore"}), self.assertRaises(ValidationError):
                Settings(_env_file=env_file)

    def test_doctor_missing_credentials_and_invalid_settings_have_distinct_codes(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["doctor", "--env-file", "nonexistent.env", "--services", "hopsworks", "--json"]), 1)
            with patch.dict(os.environ, {"AGENTWEATHER_LATITUDE": "999"}):
                self.assertEqual(main(["doctor", "--env-file", "nonexistent.env", "--json"]), 2)


class ContractTests(unittest.TestCase):
    def forecast(self, **overrides):
        feature = datetime(2026, 11, 16, 7, tzinfo=timezone.utc)
        values = dict(run_id="run-1", city="Karachi", issued_at=feature + timedelta(minutes=5),
                      feature_timestamp=feature, valid_at=feature + timedelta(hours=24),
                      metric=Metric.TEMPERATURE, value=31.5, model_name="ridge", model_version="1")
        values.update(overrides)
        return ForecastRecord(**values)

    def test_six_groups_have_eight_numeric_outputs(self):
        self.assertEqual(len(PUBLIC_METRIC_GROUPS), 6)
        self.assertEqual(len(METRIC_SPECS), 8)

    def test_unknown_observations_remain_null_and_zero_is_preserved(self):
        observation = HourlyObservation(city="Karachi", observed_at="2026-11-16T12:00:00+05:00", precipitation_mm=0)
        self.assertEqual(observation.observed_at.hour, 7)
        self.assertEqual(observation.observed_at.tzinfo, timezone.utc)
        self.assertIsNone(observation.uv_index)
        self.assertIsNone(observation.rain_probability)
        self.assertEqual(observation.precipitation_mm, 0)

    def test_naive_and_unaligned_observation_times_are_rejected(self):
        for value in ("2026-11-16T07:00:00", "2026-11-16T07:15:00Z"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                HourlyObservation(city="Karachi", observed_at=value)

    def test_invalid_observation_units_and_aqi_scale_are_rejected(self):
        for values in ({"rain_probability": 80}, {"humidity_pct": 101}, {"wind_direction_deg": 360},
                       {"precipitation_mm": -1}, {"uv_index": float("nan")}, {"aqi_standard": "OPENWEATHER_1_TO_5"}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                HourlyObservation(city="Karachi", observed_at="2026-11-16T07:00:00Z", **values)

    def test_forecast_separates_feature_issue_and_valid_times(self):
        record = self.forecast()
        self.assertEqual(record.valid_at - record.feature_timestamp, timedelta(hours=24))
        self.assertLess(record.feature_timestamp, record.issued_at)

    def test_forecast_rejects_wrong_horizon_past_target_and_future_features(self):
        for values in ({"valid_at": "2026-11-17T08:00:00Z"}, {"issued_at": "2026-11-17T07:00:00Z"},
                       {"issued_at": "2026-11-16T06:00:00Z"}, {"feature_timestamp": "2026-11-16T07:05:00Z"}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                self.forecast(**values)

    def test_forecast_checks_metric_specific_bounds(self):
        for values in ({"metric": Metric.RAIN_PROBABILITY, "value": 2},
                       {"metric": Metric.WIND_DIRECTION, "value": 360}, {"value": float("inf")}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                self.forecast(**values)


if __name__ == "__main__":
    unittest.main()
