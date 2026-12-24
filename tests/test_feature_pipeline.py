"""End-to-end Module 2 snapshot to Module 3 feature artifact checks."""

from contextlib import redirect_stdout
from datetime import datetime, timezone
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
from agentweather.features.models import FeatureRun
from agentweather.features.pipeline import build_feature_run, load_collection_runs, save_feature_run
from agentweather.ingestion.collector import collect
from agentweather.ingestion.storage import save_run
from agentweather.metrics import Metric

FIXTURES = Path(__file__).parent / "fixtures"
AS_OF = datetime(2026, 11, 16, 10, tzinfo=timezone.utc)


class FeaturePipelineTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = Settings(_env_file=None)
        self.collection = collect(self.settings, fixture_dir=FIXTURES)

    def build(self, **kwargs):
        return build_feature_run([self.collection], settings=self.settings, as_of=AS_OF, **kwargs)

    def test_fixture_pipeline_keeps_labels_separate_from_available_inputs(self):
        run = self.build()
        self.assertEqual(len(run.rows), 4)
        first, next_hour, two_hours, expired = run.rows
        self.assertEqual(first.observed.temperature_c, 29.5)
        self.assertIsNone(first.features["temperature_c"])
        self.assertEqual(next_hour.features["temperature_c"], 29.5)
        self.assertEqual(two_hours.quality[Metric.TEMPERATURE].age_hours, 2)
        self.assertIsNone(expired.features["temperature_c"])
        self.assertIsNone(next_hour.observed.temperature_c)
        self.assertFalse(run.summary()["all_metrics_have_some_coverage"])
        self.assertEqual(first.features.keys(), expired.features.keys())
        self.assertNotIn("observed", first.features)

    def test_saved_module_2_inputs_roundtrip_into_feature_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            save_run(self.collection, raw)
            runs = load_collection_runs(raw / "fixtures", mode="fixtures")
            output = build_feature_run(runs, settings=self.settings, as_of=AS_OF)
            target = save_feature_run(output, Path(directory) / "features")
            restored = FeatureRun.model_validate_json(target.read_text(encoding="utf-8"))
        self.assertEqual(restored.mode, "fixtures")
        self.assertEqual(len(restored.rows), 4)
        self.assertEqual(restored.rows[1].features["openweather_air__pm2_5_ug_m3"], 62.4)
        self.assertEqual(restored.rows[1].features["aqicn__pm25_individual_aqi"], 156)
        self.assertIsNone(restored.rows[1].features["aqi"])

    def test_range_export_keeps_prior_context_for_lags_and_rolling_features(self):
        full = self.build()
        start = datetime(2026, 11, 16, 9, tzinfo=timezone.utc)
        narrowed = self.build(start=start)
        self.assertEqual(len(narrowed.rows), 2)
        self.assertEqual(narrowed.rows[0].features, full.rows[2].features)
        self.assertEqual(narrowed.rows[0].features["temperature_c__lag_1h"], 29.5)
        self.assertEqual(narrowed.rows[0].features["temperature_c__rolling_count_3h"], 2)

    def test_repeated_snapshot_events_do_not_double_count_hourly_data(self):
        repeated = self.collection.model_copy(update={"run_id": "another-input-run"})
        run = build_feature_run([self.collection, repeated], settings=self.settings, as_of=AS_OF)
        self.assertEqual(run.excluded_records["duplicate_event"], 3)
        self.assertEqual(len(run.rows), 4)
        self.assertEqual(run.rows[2].features["temperature_c__rolling_count_3h"], 2)

    def test_mixed_fixture_live_snapshot_directories_are_rejected(self):
        live = self.collection.model_copy(update={"mode": "live", "records": [
            record.model_copy(update={"mode": "live"}) for record in self.collection.records
        ]})
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            save_run(self.collection, raw)
            save_run(live, raw)
            with self.assertRaises(ValueError):
                load_collection_runs(raw, mode="live")
        with self.assertRaises(ValueError):
            build_feature_run([live, self.collection], settings=self.settings)

    def test_corrupt_or_unsupported_snapshot_fails_explicitly(self):
        for content in ('not json', '{"schema_version": 999}', '{"schema_version": 1, "extra": NaN}'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "broken.json").write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_collection_runs(Path(directory), mode="fixtures")

    def test_all_failed_inputs_produce_empty_run_without_fabricated_values(self):
        failed = self.collection.model_copy(update={"records": [
            record.model_copy(update={"status": "error"}) for record in self.collection.records
        ]})
        run = build_feature_run([failed], settings=self.settings)
        self.assertEqual(run.rows, [])
        self.assertFalse(run.summary()["all_metrics_have_some_coverage"])

    def test_feature_snapshot_publish_refuses_overwrite_and_cleans_failure(self):
        run = self.build()
        with tempfile.TemporaryDirectory() as directory:
            target = save_feature_run(run, Path(directory))
            before = target.read_bytes()
            with self.assertRaises(FileExistsError):
                save_feature_run(run, Path(directory))
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(list(Path(directory).rglob("*.tmp")), [])

    def test_cli_fixture_mode_saves_expected_partial_coverage_without_network(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            with patch("agentweather.ingestion.transport.JsonTransport") as http:
                code = main(["features", "--env-file", "nonexistent.env", "--fixtures", str(FIXTURES),
                             "--as-of", AS_OF.isoformat(), "--output-dir", directory, "--json"])
            http.assert_not_called()
            summary = json.loads(output.getvalue())
            self.assertTrue(Path(summary["output_file"]).exists())
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["hour_count"], 4)
        self.assertEqual(summary["mode"], "fixtures")
        self.assertEqual(summary["carried_input_counts"]["temperature_c"], 2)

    def test_cli_snapshot_path_requires_matching_mode(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            raw = Path(directory) / "raw"
            save_run(self.collection, raw)
            code = main(["features", "--env-file", "nonexistent.env", "--input-dir", str(raw / "fixtures"),
                         "--mode", "fixtures", "--as-of", AS_OF.isoformat(), "--output-dir", str(Path(directory) / "features"), "--json"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue())["hour_count"], 4)

    def test_cli_rejects_naive_invalid_offsets_future_end_and_oversized_grid(self):
        argument_sets = (
            ["--as-of", "2026-11-16T10:00:00"],
            ["--as-of", "2026-11-16T10:00:00+05:99"],
            ["--as-of", AS_OF.isoformat(), "--end", "2026-11-16T11:00:00Z"],
            ["--as-of", AS_OF.isoformat(), "--start", "2020-01-01T00:00:00Z"],
        )
        for arguments in argument_sets:
            with self.subTest(arguments=arguments), tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
                code = main(["features", "--env-file", "nonexistent.env", "--fixtures", str(FIXTURES),
                             "--output-dir", directory, "--json", *arguments])
                self.assertEqual(code, 2)
                self.assertEqual(list(Path(directory).rglob("*.json")), [])

    def test_carry_settings_cannot_accept_negative_or_nonfinite_limits(self):
        for limit in (-1, float("nan"), float("inf")):
            with self.subTest(limit=limit), self.assertRaises(ValidationError):
                Settings(_env_file=None, feature_max_carry_hours=limit)


if __name__ == "__main__":
    unittest.main()
