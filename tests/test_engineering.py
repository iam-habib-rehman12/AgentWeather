"""Feature invariants that prevent leakage, missingness loss and angular errors."""

from datetime import datetime, timedelta, timezone
from math import cos, pi, sin
import unittest

from agentweather.contracts import HourlyObservation
from agentweather.features.engineering import engineer_hours
from agentweather.features.models import FusedHour, ValueQuality
from agentweather.metrics import Metric

START = datetime(2026, 11, 16, 18, tzinfo=timezone.utc)


def fused_hour(hour, *, temperature=None, direction=None, wind_speed=None, observed_temperature=None,
               carried=False, auxiliary=None, city="Karachi"):
    values = {metric: None for metric in Metric}
    values[Metric.TEMPERATURE] = temperature
    values[Metric.WIND_DIRECTION] = direction
    values[Metric.WIND_SPEED] = wind_speed if wind_speed is not None else 1 if direction is not None else None
    quality = {
        metric: ValueQuality(
            status="missing" if value is None else "carried" if carried else "observed",
            source="openweather_weather" if value is not None else None,
            measurement_at=hour - timedelta(hours=1) if carried and value is not None else hour if value is not None else None,
            received_at=hour if value is not None else None,
            age_hours=1 if carried and value is not None else 0 if value is not None else None,
        )
        for metric, value in values.items()
    }
    observation = HourlyObservation(city=city, observed_at=hour, temperature_c=observed_temperature)
    return FusedHour(city=city, hour=hour, observed=observation, feature_values=values,
                     quality=quality, observation_quality={metric: ValueQuality(status="missing") for metric in Metric},
                     auxiliary_values=auxiliary or {})


class EngineeringTests(unittest.TestCase):
    def test_future_rows_cannot_change_earlier_features(self):
        prefix = [fused_hour(START, temperature=10), fused_hour(START + timedelta(hours=1), temperature=12)]
        future = fused_hour(START + timedelta(hours=2), temperature=100,
                            auxiliary={"openweather_air__pm2_5_ug_m3": 500})
        before = engineer_hours(prefix)
        after = engineer_hours([*prefix, future])
        self.assertEqual([row.features for row in before], [row.features for row in after[:2]])

    def test_retrospective_observations_never_become_features(self):
        first = fused_hour(START, temperature=10, observed_temperature=20)
        revised_label = first.model_copy(update={
            "observed": HourlyObservation(city="Karachi", observed_at=START, temperature_c=90),
        })
        self.assertEqual(engineer_hours([first])[0].features, engineer_hours([revised_label])[0].features)
        self.assertEqual(engineer_hours([first])[0].features["temperature_c"], 10)

    def test_gaps_are_not_zero_filled_and_partial_coverage_is_counted(self):
        hours = [fused_hour(START + timedelta(hours=index), temperature=value) for index, value in enumerate((10, None, 14))]
        rows = engineer_hours(hours, rolling_windows=(3,))
        self.assertIsNone(rows[1].features["temperature_c"])
        self.assertEqual(rows[1].features["temperature_c__missing"], 1)
        self.assertEqual(rows[2].features["temperature_c__rolling_count_3h"], 2)
        self.assertEqual(rows[2].features["temperature_c__rolling_mean_3h"], 12)
        self.assertEqual(rows[2].features["temperature_c__rolling_std_3h"], 2)
        self.assertIsNone(rows[2].features["temperature_c__lag_1h"])
        self.assertIsNone(rows[2].features["temperature_c__change_1h"])

    def test_scalar_changes_use_exact_previous_hour(self):
        rows = engineer_hours([fused_hour(START, temperature=10), fused_hour(START + timedelta(hours=1), temperature=14)])
        self.assertIsNone(rows[0].features["temperature_c__lag_1h"])
        self.assertEqual(rows[1].features["temperature_c__lag_1h"], 10)
        self.assertEqual(rows[1].features["temperature_c__change_1h"], 4)

    def test_empty_window_mean_and_std_are_unknown_not_zero(self):
        row = engineer_hours([fused_hour(START)], rolling_windows=(3,))[0]
        for name in ("rain_probability", "precipitation_mm", "uv_index"):
            self.assertIsNone(row.features[name])
            self.assertEqual(row.features[f"{name}__rolling_count_3h"], 0)
            self.assertIsNone(row.features[f"{name}__rolling_mean_3h"])
            self.assertIsNone(row.features[f"{name}__rolling_std_3h"])

    def test_true_zero_and_carried_quality_are_preserved(self):
        row = engineer_hours([fused_hour(START, temperature=0, carried=True)], rolling_windows=(1,))[0]
        self.assertEqual(row.features["temperature_c"], 0)
        self.assertEqual(row.features["temperature_c__missing"], 0)
        self.assertEqual(row.features["temperature_c__carried"], 1)
        self.assertEqual(row.features["temperature_c__age_hours"], 1)
        self.assertEqual(row.features["temperature_c__rolling_count_1h"], 1)
        self.assertEqual(row.features["temperature_c__rolling_std_1h"], 0)

    def test_window_excludes_older_hours(self):
        hours = [fused_hour(START + timedelta(hours=index), temperature=value) for index, value in enumerate((100, 1, 3))]
        row = engineer_hours(hours, rolling_windows=(2,))[-1]
        self.assertEqual(row.features["temperature_c__rolling_mean_2h"], 2)
        self.assertEqual(row.features["temperature_c__rolling_count_2h"], 2)

    def test_calendar_uses_karachi_date_at_utc_evening(self):
        hour = datetime(2026, 11, 16, 19, tzinfo=timezone.utc)
        row = engineer_hours([fused_hour(hour)])[0]
        self.assertEqual(row.features["hour"], 0)
        self.assertEqual(row.features["day"], 17)
        self.assertEqual(row.features["month"], 11)
        self.assertEqual(row.features["dayofweek"], 1)
        self.assertAlmostEqual(row.features["hour_sin"], 0)
        self.assertAlmostEqual(row.features["hour_cos"], 1)

    def test_dayofyear_cycle_handles_leap_year(self):
        hour = datetime(2024, 2, 29, tzinfo=timezone.utc)
        row = engineer_hours([fused_hour(hour)])[0]
        self.assertEqual(row.features["dayofyear"], 60)
        self.assertAlmostEqual(row.features["dayofyear_sin"], sin(2 * pi * 59 / 366))
        self.assertAlmostEqual(row.features["dayofyear_cos"], cos(2 * pi * 59 / 366))

    def test_wind_wraparound_uses_circular_mean_and_shortest_change(self):
        rows = engineer_hours([fused_hour(START, direction=359), fused_hour(START + timedelta(hours=1), direction=1)], rolling_windows=(3,))
        row = rows[-1]
        self.assertNotIn("wind_direction_deg", row.features)
        self.assertNotIn("wind_direction_deg__rolling_mean_3h", row.features)
        self.assertEqual(row.features["wind_direction_deg__change_1h"], 2)
        self.assertAlmostEqual(row.features["wind_direction_deg__circular_mean_3h"], 0)
        self.assertGreater(row.features["wind_direction_deg__resultant_length_3h"], 0.99)
        self.assertAlmostEqual(row.features["wind_direction_sin__lag_1h"], sin(359 * pi / 180))

    def test_opposing_directions_have_no_mean_heading(self):
        rows = engineer_hours([fused_hour(START, direction=0), fused_hour(START + timedelta(hours=1), direction=180)], rolling_windows=(2,))
        row = rows[-1]
        self.assertIsNone(row.features["wind_direction_deg__circular_mean_2h"])
        self.assertAlmostEqual(row.features["wind_direction_deg__resultant_length_2h"], 0)
        self.assertEqual(row.features["wind_direction_deg__change_1h"], -180)
        self.assertEqual(row.features["wind_direction_deg__rolling_count_2h"], 2)

    def test_calm_missing_direction_is_not_encoded_as_north(self):
        row = engineer_hours([fused_hour(START, wind_speed=0)], rolling_windows=(3,))[0]
        self.assertEqual(row.features["wind_speed_mps"], 0)
        self.assertIsNone(row.features["wind_direction_sin"])
        self.assertIsNone(row.features["wind_direction_cos"])
        self.assertEqual(row.features["wind_direction_deg__missing"], 1)
        self.assertIsNone(row.features["wind_direction_deg__circular_mean_3h"])

    def test_source_qualified_auxiliary_values_remain_distinct(self):
        row = engineer_hours([fused_hour(START, auxiliary={
            "openweather_air__pm2_5_ug_m3": 20,
            "aqicn__pm25_individual_aqi": 75,
        })])[0]
        self.assertEqual(row.features["openweather_air__pm2_5_ug_m3"], 20)
        self.assertEqual(row.features["aqicn__pm25_individual_aqi"], 75)

    def test_auxiliary_statistics_preserve_gaps_and_quality(self):
        name = "openweather_air__pm2_5_ug_m3"
        hours = [fused_hour(START + timedelta(hours=index), auxiliary={name: value})
                 for index, value in enumerate((20, None, 40))]
        hours[-1] = hours[-1].model_copy(update={"auxiliary_quality": {name: ValueQuality(
            status="carried", measurement_at=START + timedelta(hours=1),
            received_at=START + timedelta(hours=1), age_hours=1,
        )}})
        row = engineer_hours(hours, rolling_windows=(3,))[-1]
        self.assertEqual(row.features[f"{name}__rolling_count_3h"], 2)
        self.assertEqual(row.features[f"{name}__rolling_mean_3h"], 30)
        self.assertEqual(row.features[f"{name}__rolling_std_3h"], 10)
        self.assertEqual(row.features[f"{name}__carried"], 1)
        self.assertEqual(row.features[f"{name}__age_hours"], 1)
        self.assertIsNone(row.features[f"{name}__change_1h"])

    def test_direct_calm_heading_is_cleared_without_mutating_input(self):
        original = fused_hour(START, direction=90, wind_speed=0)
        row = engineer_hours([original], rolling_windows=(3,))[0]
        self.assertEqual(original.feature_values[Metric.WIND_DIRECTION], 90)
        self.assertIsNone(row.feature_values[Metric.WIND_DIRECTION])
        self.assertEqual(row.quality[Metric.WIND_DIRECTION].status, "missing")
        self.assertIsNone(row.features["wind_direction_sin"])
        self.assertIsNone(row.features["wind_direction_cos"])
        self.assertEqual(row.features["wind_direction_deg__missing"], 1)

    def test_unordered_duplicate_gapped_and_mixed_city_rows_are_rejected(self):
        first = fused_hour(START)
        next_hour = fused_hour(START + timedelta(hours=1))
        invalid = ([next_hour, first], [first, first], [first, fused_hour(START + timedelta(hours=2))],
                   [first, fused_hour(START + timedelta(hours=1), city="Lahore")])
        for hours in invalid:
            with self.subTest(hours=hours), self.assertRaises(ValueError):
                engineer_hours(hours)

    def test_invalid_timezone_and_rolling_windows_are_rejected(self):
        with self.assertRaises(ValueError):
            engineer_hours([], timezone_name="Invalid/Timezone")
        for windows in ((), (0,), (-1,), (3, 3), (True,), (1.5,)):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                engineer_hours([], rolling_windows=windows)
        self.assertEqual(engineer_hours([]), [])

    def test_future_received_input_and_quality_mismatch_are_rejected(self):
        row = fused_hour(START, temperature=10)
        bad_quality = dict(row.quality)
        bad_quality[Metric.TEMPERATURE] = row.quality[Metric.TEMPERATURE].model_copy(update={"received_at": START + timedelta(minutes=1)})
        with self.assertRaises(ValueError):
            engineer_hours([row.model_copy(update={"quality": bad_quality})])
        bad_quality[Metric.TEMPERATURE] = ValueQuality(status="missing")
        with self.assertRaises(ValueError):
            engineer_hours([row.model_copy(update={"quality": bad_quality})])


if __name__ == "__main__":
    unittest.main()
