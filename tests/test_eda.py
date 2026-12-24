"""EDA keeps measured values, causal inputs, missing labels and circular data distinct."""

from datetime import datetime, timedelta, timezone
import json
import unittest

from agentweather.analytics.eda import analyze_eda
from agentweather.analytics.models import AnalyticsError
from agentweather.backfill.targets import build_targets
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FeatureRow, FeatureRun, ValueQuality
from agentweather.metrics import Metric

START = datetime(2026, 11, 1, tzinfo=timezone.utc)


def feature_row(hour, values=None, *, input_values=None, carried=(), observation_carried=(), columns=None):
    values = {metric: (values or {}).get(metric) for metric in Metric}
    inputs = dict(values) if input_values is None else {metric: input_values.get(metric) for metric in Metric}
    observed_quality, input_quality = {}, {}
    sources = {}
    for metric in Metric:
        value, current = values[metric], inputs[metric]
        if value is not None:
            sources[metric] = "historical_archive"
        observed_quality[metric] = ValueQuality(
            status="missing" if value is None else "carried" if metric in observation_carried else "observed",
            source="historical_archive" if value is not None else None,
            measurement_at=hour if value is not None else None,
            received_at=hour if value is not None else None,
        )
        input_quality[metric] = ValueQuality(
            status="missing" if current is None else "carried" if metric in carried else "observed",
            source="historical_archive" if current is not None else None,
            measurement_at=hour - timedelta(hours=1) if current is not None and metric in carried else hour if current is not None else None,
            received_at=hour if current is not None else None,
            age_hours=1 if current is not None and metric in carried else 0 if current is not None else None,
        )
    observation = HourlyObservation(city="Karachi", observed_at=hour, sources=sources,
                                    **{metric.value: value for metric, value in values.items()})
    return FeatureRow(city="Karachi", hour=hour, observed=observation,
                      feature_values=inputs, quality=input_quality, observation_quality=observed_quality,
                      features=columns if columns is not None else {"temperature_c": inputs[Metric.TEMPERATURE]})


def snapshot(rows, *, threshold=0, cutoff=None):
    features = FeatureRun(run_id="eda-features", city="Karachi", mode="fixtures", timezone="Asia/Karachi",
                          as_of=cutoff or rows[-1].hour if rows else START, rows=rows, input_record_count=len(rows))
    targets = build_targets(features, rain_event_threshold_mm=threshold)
    return features, targets


class EdaTests(unittest.TestCase):
    def test_empty_observations_have_null_statistics_and_finite_json(self):
        result = analyze_eda(*snapshot([]))
        self.assertEqual(result["time_grid"]["expected_hours"], 0)
        self.assertIsNone(result["metrics"]["temperature_c"]["distribution"]["mean"])
        self.assertEqual(result["metrics"]["temperature_c"]["distribution"]["status"], "no_observations")
        self.assertIsNone(result["metrics"]["temperature_c"]["observed_coverage"]["missing_rate"])
        json.dumps(result, allow_nan=False)

    def test_measured_zero_survives_and_carried_inputs_do_not_change_distribution(self):
        rows = [feature_row(START, {Metric.TEMPERATURE: 0}),
                feature_row(START + timedelta(hours=1), {Metric.TEMPERATURE: 10},
                            input_values={Metric.TEMPERATURE: 99}, carried=(Metric.TEMPERATURE,))]
        result = analyze_eda(*snapshot(rows))["metrics"]["temperature_c"]
        self.assertEqual(result["distribution"]["mean"], 5)
        self.assertEqual(result["distribution"]["min"], 0)
        self.assertEqual(result["input_coverage"]["quality_counts"], {"observed": 1, "carried": 1, "missing": 0})
        self.assertEqual(result["source_counts"], {"historical_archive": 2})

    def test_imputed_observation_cannot_enter_measured_eda(self):
        row = feature_row(START, {Metric.TEMPERATURE: 25}, observation_carried=(Metric.TEMPERATURE,))
        result = analyze_eda(*snapshot([row]))["metrics"]["temperature_c"]
        self.assertEqual(result["distribution"]["count"], 0)
        self.assertEqual(result["input_coverage"]["available_count"], 1)
        self.assertEqual(result["observed_coverage"]["excluded_reasons"]["target_not_measured"], 1)

    def test_rain_probability_observations_are_binary_events_from_accumulation(self):
        rows = [feature_row(START, {Metric.PRECIPITATION: 0, Metric.RAIN_PROBABILITY: .8}),
                feature_row(START + timedelta(hours=1), {Metric.PRECIPITATION: .2, Metric.RAIN_PROBABILITY: .2})]
        result = analyze_eda(*snapshot(rows, threshold=.1))
        self.assertEqual([row["values"]["rain_probability"] for row in result["series"]], [0.0, 1.0])
        self.assertEqual(result["metrics"]["rain_probability"]["distribution"]["mean"], .5)
        self.assertEqual(result["metrics"]["rain_probability"]["unit"], "binary event")

    def test_wind_summary_wraps_and_correlations_use_sine_cosine(self):
        rows = [feature_row(START, {Metric.WIND_DIRECTION: 359, Metric.WIND_SPEED: 2}),
                feature_row(START + timedelta(hours=1), {Metric.WIND_DIRECTION: 1, Metric.WIND_SPEED: 2})]
        result = analyze_eda(*snapshot(rows))
        distribution = result["metrics"]["wind_direction_deg"]["distribution"]
        self.assertEqual(distribution["mean"], 0)
        self.assertLess(distribution["std"], 2)
        self.assertAlmostEqual(distribution["angular_mae_deg"], 1)
        self.assertNotIn("wind_direction_deg", result["correlations"]["columns"])
        self.assertIn("wind_direction_sin", result["correlations"]["columns"])
        self.assertIn("wind_direction_cos", result["correlations"]["columns"])

    def test_opposing_wind_headings_have_undefined_circular_mean(self):
        rows = [feature_row(START, {Metric.WIND_DIRECTION: 0, Metric.WIND_SPEED: 1}),
                feature_row(START + timedelta(hours=1), {Metric.WIND_DIRECTION: 180, Metric.WIND_SPEED: 1})]
        distribution = analyze_eda(*snapshot(rows))["metrics"]["wind_direction_deg"]["distribution"]
        self.assertIsNone(distribution["mean_direction_deg"])
        self.assertIsNone(distribution["std"])
        self.assertEqual(distribution["status"], "undefined_mean_direction")

    def test_calm_or_unknown_wind_speed_makes_direction_unavailable(self):
        rows = [feature_row(START, {Metric.WIND_DIRECTION: 100, Metric.WIND_SPEED: 0}),
                feature_row(START + timedelta(hours=1), {Metric.WIND_DIRECTION: 200})]
        coverage = analyze_eda(*snapshot(rows))["metrics"]["wind_direction_deg"]["observed_coverage"]
        self.assertEqual(coverage["available_count"], 0)
        self.assertEqual(coverage["excluded_reasons"]["direction_undefined_without_nonzero_speed"], 2)

    def test_hour_grid_and_missing_runs_include_implicit_and_explicit_gaps(self):
        rows = [feature_row(START, {Metric.TEMPERATURE: 1}), feature_row(START + timedelta(hours=2)),
                feature_row(START + timedelta(hours=3), {Metric.TEMPERATURE: 2})]
        result = analyze_eda(*snapshot(rows))
        self.assertEqual(result["time_grid"]["expected_hours"], 4)
        self.assertEqual(result["time_grid"]["gap_hours"], 1)
        self.assertEqual(result["time_grid"]["max_gap_hours"], 1)
        coverage = result["metrics"]["temperature_c"]["observed_coverage"]
        self.assertEqual(coverage["missing_count"], 1)
        self.assertEqual(coverage["grid_missing_count"], 2)
        self.assertEqual(coverage["max_missing_run_hours"], 2)

    def test_autocorrelation_joins_exact_hours_instead_of_row_positions(self):
        rows = [feature_row(START + timedelta(hours=hour), {Metric.TEMPERATURE: value})
                for hour, value in ((0, 1), (1, 3), (24, 5), (25, 9))]
        result = analyze_eda(*snapshot(rows))["seasonality"]["temperature_c"]["autocorrelation"]
        self.assertEqual(result["24"]["value"]["n_pairs"], 2)
        self.assertAlmostEqual(result["24"]["value"]["value"], 1)
        self.assertEqual(result["168"]["value"]["n_pairs"], 0)
        self.assertIsNone(result["168"]["value"]["value"])

    def test_pairwise_correlation_reports_coverage_and_constant_series(self):
        rows = [feature_row(START + timedelta(hours=index),
                            {Metric.TEMPERATURE: index + 1, Metric.HUMIDITY: humidity, Metric.UV: 2})
                for index, humidity in enumerate((10, None, 30))]
        result = analyze_eda(*snapshot(rows))["correlations"]
        self.assertEqual(result["pair_counts"]["temperature_c"]["humidity_pct"], 2)
        self.assertAlmostEqual(result["matrix"]["temperature_c"]["humidity_pct"], 1)
        self.assertIsNone(result["matrix"]["temperature_c"]["uv_index"])
        self.assertEqual(result["statuses"]["temperature_c"]["uv_index"], "constant_series")

    def test_calendar_groups_use_karachi_timezone_and_warn_about_short_coverage(self):
        hour = datetime(2026, 11, 16, 20, tzinfo=timezone.utc)
        result = analyze_eda(*snapshot([feature_row(hour, {Metric.TEMPERATURE: 30})]))
        seasonality = result["seasonality"]["temperature_c"]
        self.assertEqual(seasonality["local_hour"][0]["bucket"], 1)
        self.assertEqual(seasonality["dayofweek"][0]["bucket"], 1)
        self.assertEqual(seasonality["month"][0]["bucket"], 11)
        self.assertTrue(any("14 days" in warning for warning in result["warnings"]))
        self.assertTrue(any("annual seasonality" in warning for warning in result["warnings"]))

    def test_forecasting_only_labels_are_not_reported_as_missing_matured_truth(self):
        rows = [feature_row(START + timedelta(hours=index), {Metric.TEMPERATURE: index}) for index in range(72)]
        metrics = analyze_eda(*snapshot(rows))["metrics"]
        self.assertEqual(metrics["temperature_c"]["label_coverage"]["available_count"], 48)
        self.assertEqual(metrics["temperature_c"]["label_coverage"]["missing_count"], 0)
        self.assertEqual(metrics["temperature_c"]["label_coverage"]["not_matured_count"], 24)
        self.assertEqual(metrics["aqi"]["label_coverage"]["missing_count"], 48)

    def test_sparse_long_span_does_not_establish_daily_weekly_support(self):
        rows = [feature_row(START, {Metric.TEMPERATURE: 1}),
                feature_row(START + timedelta(days=30), {Metric.TEMPERATURE: 2})]
        result = analyze_eda(*snapshot(rows))
        self.assertGreater(result["time_grid"]["expected_hours"], 24 * 14)
        self.assertTrue(any("14 days" in warning for warning in result["warnings"]))
        self.assertEqual(result["seasonality"]["temperature_c"]["support"]["daily_weekly_status"], "limited")

    def test_twelve_january_samples_across_years_do_not_establish_annual_coverage(self):
        rows = [feature_row(datetime(year, 1, 1, tzinfo=timezone.utc), {Metric.TEMPERATURE: year - 2000})
                for year in range(2000, 2012)]
        result = analyze_eda(*snapshot(rows))
        self.assertTrue(any("annual seasonality" in warning for warning in result["warnings"]))
        support = result["seasonality"]["temperature_c"]["support"]
        self.assertEqual(support["observed_months_of_year"], [1])
        self.assertEqual(support["annual_status"], "limited")

    def test_numeric_feature_missingness_keeps_constant_and_all_missing_separate(self):
        rows = [feature_row(START + timedelta(hours=index), {Metric.TEMPERATURE: index},
                            columns={"temperature_c": index, "constant": 0, "absent": None}) for index in range(2)]
        result = analyze_eda(*snapshot(rows))["feature_missingness"]
        self.assertEqual(result["column_count"], 3)
        self.assertEqual(result["all_missing_columns"], ["absent"])
        self.assertEqual(result["constant_columns"], ["constant"])
        self.assertEqual(result["columns"]["absent"]["missing_rate"], 1)

    def test_mismatched_or_invalid_copied_snapshots_fail_clearly(self):
        features, dataset = snapshot([feature_row(START, {Metric.TEMPERATURE: 1})])
        with self.assertRaises(AnalyticsError):
            analyze_eda(features, dataset.model_copy(update={"feature_run_id": "other"}))
        bad_row = features.rows[0].model_copy(update={"feature_values": {**features.rows[0].feature_values, Metric.TEMPERATURE: float("nan")}})
        with self.assertRaises(AnalyticsError):
            analyze_eda(features.model_copy(update={"rows": [bad_row]}), dataset)

    def test_large_finite_measurements_do_not_overflow_eda_json(self):
        rows = [feature_row(START, {Metric.TEMPERATURE: -1e308, Metric.AQI: 1e308}),
                feature_row(START + timedelta(hours=1), {Metric.TEMPERATURE: 1e308, Metric.AQI: 1.5e308})]
        result = analyze_eda(*snapshot(rows))
        self.assertEqual(result["metrics"]["temperature_c"]["distribution"]["mean"], 0)
        self.assertAlmostEqual(result["correlations"]["matrix"]["temperature_c"]["aqi"], 1)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
