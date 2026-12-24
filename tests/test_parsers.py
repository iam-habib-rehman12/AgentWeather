"""Provider parsing checks prevent timestamp, scale and unit corruption."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import unittest

from agentweather.ingestion.errors import ParseError
from agentweather.ingestion.parsers import (
    parse_aqicn,
    parse_openweather_air,
    parse_openweather_weather,
)
from agentweather.metrics import Metric

FIXTURES = Path(__file__).parent / "fixtures"
RECEIVED_AT = datetime(2026, 11, 16, 7, 5, tzinfo=timezone.utc)
SOURCE_AT = datetime(2026, 11, 16, 7, tzinfo=timezone.utc)


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class OpenWeatherParsingTests(unittest.TestCase):
    def weather(self, payload=None):
        return parse_openweather_weather(
            fixture("openweather_weather.json") if payload is None else payload,
            city="Karachi", received_at=RECEIVED_AT,
        )

    def air(self, payload=None):
        return parse_openweather_air(
            fixture("openweather_air.json") if payload is None else payload,
            city="Karachi", received_at=RECEIVED_AT,
        )

    def test_weather_metric_units_and_source_timestamp(self):
        result = self.weather()
        self.assertEqual(result.source, "openweather_weather")
        self.assertEqual(result.source_observed_at, SOURCE_AT)
        self.assertEqual(result.received_at, RECEIVED_AT)
        self.assertEqual(result.measurements[Metric.TEMPERATURE], 29.5)
        self.assertEqual(result.measurements[Metric.HUMIDITY], 62)
        self.assertEqual(result.measurements[Metric.WIND_SPEED], 4.2)
        self.assertEqual(result.measurements[Metric.WIND_DIRECTION], 225)
        self.assertEqual((result.latitude, result.longitude), (24.8607, 67.0011))

    def test_unaligned_provider_timestamp_is_preserved_without_rounding(self):
        payload = fixture("openweather_weather.json")
        payload["dt"] += 137
        self.assertEqual(self.weather(payload).source_observed_at.second, 17)
        self.assertEqual(self.weather(payload).source_observed_at.minute, 2)

    def test_current_rain_rate_is_not_relabelled_as_hourly_accumulation(self):
        result = self.weather()
        self.assertIsNone(result.measurements[Metric.PRECIPITATION])
        self.assertEqual(result.auxiliary["rain_rate_mm_per_hour"], 0.6)
        self.assertTrue(result.warnings)

    def test_rain_and_snow_rates_and_three_hour_fields_remain_distinct(self):
        payload = fixture("openweather_weather.json")
        payload["rain"] = {"1h": 0.0, "3h": 3.9}
        payload["snow"] = {"1h": 0.2}
        result = self.weather(payload)
        self.assertEqual(result.auxiliary["rain_rate_mm_per_hour"], 0.0)
        self.assertEqual(result.auxiliary["snow_rate_mm_per_hour"], 0.2)
        self.assertEqual(result.auxiliary["rain_3h"], 3.9)
        self.assertIsNone(result.measurements[Metric.PRECIPITATION])

    def test_missing_weather_values_and_unsupported_fields_are_not_zero(self):
        payload = fixture("openweather_weather.json")
        del payload["main"]["humidity"]
        del payload["rain"]
        payload["uvi"] = 8.2
        payload["pop"] = 0.7
        result = self.weather(payload)
        for metric in (Metric.HUMIDITY, Metric.PRECIPITATION, Metric.UV, Metric.RAIN_PROBABILITY):
            self.assertIsNone(result.measurements[metric])
        self.assertEqual(result.measurements[Metric.TEMPERATURE], 29.5)

    def test_zero_values_survive_and_full_circle_direction_becomes_north(self):
        payload = fixture("openweather_weather.json")
        payload["main"]["temp"] = 0
        payload["main"]["humidity"] = 0
        payload["wind"] = {"speed": 2, "deg": 360}
        result = self.weather(payload)
        self.assertEqual(result.measurements[Metric.TEMPERATURE], 0)
        self.assertEqual(result.measurements[Metric.HUMIDITY], 0)
        self.assertEqual(result.measurements[Metric.WIND_DIRECTION], 0)

    def test_calm_direction_is_undefined(self):
        payload = fixture("openweather_weather.json")
        payload["wind"] = {"speed": 0, "deg": 225}
        result = self.weather(payload)
        self.assertEqual(result.measurements[Metric.WIND_SPEED], 0)
        self.assertIsNone(result.measurements[Metric.WIND_DIRECTION])

    def test_invalid_optional_values_do_not_discard_valid_measurements(self):
        for value in (101, "bad-number", float("nan"), float("inf"), True):
            with self.subTest(value=value):
                payload = fixture("openweather_weather.json")
                payload["main"]["humidity"] = value
                result = self.weather(payload)
                self.assertIsNone(result.measurements[Metric.HUMIDITY])
                self.assertEqual(result.measurements[Metric.TEMPERATURE], 29.5)
                self.assertTrue(result.warnings)

    def test_missing_or_invalid_core_time_is_rejected(self):
        for value in (None, "not-unix-time", float("inf"), True):
            with self.subTest(value=value):
                payload = fixture("openweather_weather.json")
                payload["dt"] = value
                with self.assertRaises(ParseError):
                    self.weather(payload)

    def test_provider_error_message_is_safe_even_when_http_status_was_ok(self):
        with self.assertRaises(ParseError) as error:
            self.weather({"cod": "401", "message": "invalid appid=secret-key"})
        self.assertEqual(error.exception.code, "provider_error")
        self.assertNotIn("secret-key", str(error.exception))

    def test_air_concentrations_are_separate_from_ordinal_category(self):
        result = self.air()
        self.assertEqual(result.source_observed_at, SOURCE_AT)
        self.assertEqual(result.pollutant_unit, "ug/m3")
        self.assertEqual(result.pollutant_values["pm2_5"], 62.4)
        self.assertEqual(result.pollutant_values["no"], 0.0)
        self.assertEqual(result.auxiliary["openweather_aqi_category"], 4)
        self.assertIsNone(result.measurements[Metric.AQI])

    def test_air_invalid_component_is_skipped_with_warning(self):
        payload = fixture("openweather_air.json")
        payload["list"][0]["components"]["pm2_5"] = -2
        result = self.air(payload)
        self.assertNotIn("pm2_5", result.pollutant_values)
        self.assertEqual(result.pollutant_values["co"], 450.0)
        self.assertTrue(result.warnings)

    def test_air_empty_or_malformed_current_list_is_rejected(self):
        for value in ([], None, {}, [None]):
            with self.subTest(value=value), self.assertRaises(ParseError):
                self.air({"list": value})


class AqicnParsingTests(unittest.TestCase):
    def aqicn(self, payload=None, **kwargs):
        return parse_aqicn(
            fixture("aqicn.json") if payload is None else payload,
            city="Karachi", received_at=RECEIVED_AT, **kwargs,
        )

    def test_station_timestamp_metadata_and_individual_aqi_units(self):
        result = self.aqicn()
        self.assertEqual(result.source_observed_at, SOURCE_AT)
        self.assertEqual(result.station_id, "100001")
        self.assertEqual(result.station_name, "Karachi synthetic test station")
        self.assertEqual((result.latitude, result.longitude), (24.8607, 67.0011))
        self.assertEqual(result.pollutant_unit, "individual_AQI")
        self.assertEqual(result.pollutant_values["pm25"], 156)
        self.assertIn("attributions", result.auxiliary)

    def test_unverified_scale_cannot_populate_canonical_aqi(self):
        result = self.aqicn()
        self.assertEqual(result.auxiliary["reported_aqi"], 156)
        self.assertEqual(result.aqi_standard, "UNVERIFIED")
        self.assertIsNone(result.measurements[Metric.AQI])

    def test_verified_us_scale_allows_canonical_aqi(self):
        result = self.aqicn(aqi_standard="US_EPA")
        self.assertEqual(result.aqi_standard, "US_EPA")
        self.assertEqual(result.measurements[Metric.AQI], 156)

    def test_missing_numeric_sentinel_is_not_converted_to_zero(self):
        payload = fixture("aqicn.json")
        payload["data"]["aqi"] = "-"
        payload["data"]["iaqi"]["pm25"]["v"] = "-"
        result = self.aqicn(payload, aqi_standard="US_EPA")
        self.assertIsNone(result.measurements[Metric.AQI])
        self.assertNotIn("pm25", result.pollutant_values)
        self.assertEqual(result.pollutant_values["pm10"], 85)

    def test_explicit_local_time_offset_fallback(self):
        payload = fixture("aqicn.json")
        del payload["data"]["time"]["iso"]
        self.assertEqual(self.aqicn(payload).source_observed_at, SOURCE_AT)

    def test_aware_iso_timestamp_has_priority_over_local_string(self):
        payload = fixture("aqicn.json")
        payload["data"]["time"]["s"] = "2026-11-16 11:00:00"
        self.assertEqual(self.aqicn(payload).source_observed_at, SOURCE_AT)

    def test_naive_and_ambiguous_times_are_rejected(self):
        for values in ({"iso": "2026-11-16T12:00:00"},
                       {"iso": "2026-11-16T12:00:00+05:99"},
                       {"s": "2026-11-16 12:00:00"},
                       {"s": "2026-11-16 12:00:00", "tz": "+05:99"},
                       {"s": "2026-11-16 12:00:00", "tz": "bad-offset"}, {}):
            with self.subTest(values=values):
                payload = fixture("aqicn.json")
                payload["data"]["time"] = values
                with self.assertRaises(ParseError):
                    self.aqicn(payload)

    def test_bad_optional_coordinates_and_pollutant_values_remain_unknown(self):
        payload = fixture("aqicn.json")
        payload["data"]["city"]["geo"] = [999, 67.0011]
        payload["data"]["iaqi"]["pm25"]["v"] = float("nan")
        result = self.aqicn(payload)
        self.assertIsNone(result.latitude)
        self.assertNotIn("pm25", result.pollutant_values)
        self.assertTrue(result.warnings)

    def test_http_ok_provider_error_is_not_a_successful_observation(self):
        with self.assertRaises(ParseError) as error:
            self.aqicn({"status": "error", "data": "Invalid token secret-key"})
        self.assertEqual(error.exception.code, "provider_error")
        self.assertNotIn("secret-key", str(error.exception))

    def test_source_payload_is_not_mutated_by_parsing(self):
        payload = fixture("aqicn.json")
        before = deepcopy(payload)
        self.aqicn(payload)
        self.assertEqual(payload, before)


if __name__ == "__main__":
    unittest.main()
