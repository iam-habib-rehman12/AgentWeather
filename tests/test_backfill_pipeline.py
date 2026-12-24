"""End-to-end historical import, idempotent artifacts and target context."""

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

from agentweather.backfill.models import TargetDataset
from agentweather.backfill.pipeline import run_backfill, targets_from_snapshots
from agentweather.cli import main
from agentweather.config import Settings
from agentweather.features.models import FeatureRun
from agentweather.metrics import Metric

HISTORY = Path(__file__).parent / "fixtures" / "history"
IMPORTED_AT = datetime(2026, 11, 16, 12, tzinfo=timezone.utc)
BASE = datetime(2026, 11, 12, 7, tzinfo=timezone.utc)


class BackfillPipelineTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = Settings(_env_file=None)

    def backfill(self, root, archives=None, **kwargs):
        return run_backfill(archives or [HISTORY], settings=self.settings, output_dir=Path(root),
                            clock=lambda: IMPORTED_AT, **kwargs)

    def test_full_archive_creates_48_labelled_and_24_forecast_only_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = self.backfill(directory)
            dataset = TargetDataset.model_validate_json(Path(summary["target_file"]).read_text(encoding="utf-8"))
            features = FeatureRun.model_validate_json(Path(summary["feature_file"]).read_text(encoding="utf-8"))
            self.assertEqual(len(list((Path(directory) / "raw").rglob("*.json"))), 72)
            self.assertTrue(Path(summary["provenance_file"]).exists())
            audit = json.loads(Path(summary["import_audit_file"]).read_text(encoding="utf-8"))
        self.assertEqual(summary["partition_counts"], {"labelled": 48, "partial": 0, "unlabelled": 0, "forecast_only": 24})
        self.assertTrue(all(count == 48 for count in summary["label_counts"].values()))
        self.assertEqual(dataset.mode, "fixtures")
        self.assertEqual(dataset.feature_run_id, features.run_id)
        self.assertEqual(audit["imported_at"], IMPORTED_AT.isoformat())
        self.assertEqual(len({row.row_id for row in dataset.rows}), 72)
        self.assertTrue(all(row.valid_at - row.feature_timestamp == timedelta(hours=24) for row in dataset.rows))
        self.assertTrue(all(row.targets[Metric.RAIN_PROBABILITY] in {0.0, 1.0} for row in dataset.rows[:48]))
        self.assertTrue(all(value is None for row in dataset.rows[-24:] for value in row.targets.values()))

    def test_repeat_import_reuses_events_and_semantic_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            first = self.backfill(directory)
            second = self.backfill(directory)
            self.assertEqual(first["dataset_id"], second["dataset_id"])
            self.assertEqual(second["raw_events_created"], 0)
            self.assertEqual(second["raw_events_reused"], 72)
            self.assertFalse(second["feature_created"])
            self.assertFalse(second["target_created"])
            self.assertEqual(len(list((Path(directory) / "raw").rglob("*.json"))), 72)
            self.assertEqual(len(list((Path(directory) / "targets").rglob("*.json"))), 1)
            self.assertEqual(len(list((Path(directory) / "backfills" / "fixtures" / "audit").glob("*.json"))), 2)

    def test_duplicate_archive_arguments_do_not_duplicate_training_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            first = self.backfill(directory)
            repeated = self.backfill(directory, archives=[HISTORY, HISTORY])
        self.assertEqual(first["dataset_id"], repeated["dataset_id"])
        self.assertEqual(repeated["row_count"], 72)
        self.assertEqual(repeated["raw_events_created"], 0)

    def test_extra_duplicate_record_reuses_artifacts_and_retains_import_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            first = self.backfill(output)
            preserved = {key: Path(first[key]).read_bytes()
                         for key in ("feature_file", "target_file", "provenance_file")}
            archive = Path(directory) / "copy"
            shutil.copytree(HISTORY, archive)
            records = archive / "records.jsonl"
            first_line = records.read_text(encoding="utf-8").splitlines()[0]
            with records.open("a", encoding="utf-8") as file:
                file.write(first_line + "\n")

            repeated = self.backfill(output, archives=[archive])
            audit = json.loads(Path(repeated["import_audit_file"]).read_text(encoding="utf-8"))
            self.assertEqual(first["dataset_id"], repeated["dataset_id"])
            self.assertEqual(repeated["raw_events_created"], 0)
            self.assertEqual(repeated["raw_events_reused"], 72)
            self.assertFalse(repeated["feature_created"])
            self.assertFalse(repeated["target_created"])
            for key, before in preserved.items():
                self.assertEqual(first[key], repeated[key])
                self.assertEqual(Path(repeated[key]).read_bytes(), before)
            self.assertEqual(audit["archives"][0]["input_record_count"], 74)
            self.assertEqual(audit["archives"][0]["duplicate_count"], 2)

    def test_legacy_archive_counts_are_ignored_only_for_provenance_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            first = self.backfill(directory)
            provenance_path = Path(first["provenance_file"])
            legacy = json.loads(provenance_path.read_text(encoding="utf-8"))
            legacy["archives"][0].update(input_record_count=73, duplicate_count=1)
            provenance_path.write_text(json.dumps(legacy, indent=4), encoding="utf-8")
            before = provenance_path.read_bytes()

            repeated = self.backfill(directory)
            self.assertEqual(first["dataset_id"], repeated["dataset_id"])
            self.assertEqual(repeated["raw_events_created"], 0)
            self.assertEqual(repeated["raw_events_reused"], 72)
            self.assertFalse(repeated["feature_created"])
            self.assertFalse(repeated["target_created"])
            self.assertEqual(provenance_path.read_bytes(), before)

            legacy["city"] = "Lahore"
            provenance_path.write_text(json.dumps(legacy, indent=4), encoding="utf-8")
            conflicting = provenance_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "conflicts with the requested content"):
                self.backfill(directory)
            self.assertEqual(provenance_path.read_bytes(), conflicting)

    def test_origin_range_retains_later_24_hour_target_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            full = self.backfill(directory)
            selected = self.backfill(directory, start=BASE + timedelta(hours=12), end=BASE + timedelta(hours=24))
            full_data = TargetDataset.model_validate_json(Path(full["target_file"]).read_text(encoding="utf-8"))
            narrowed = TargetDataset.model_validate_json(Path(selected["target_file"]).read_text(encoding="utf-8"))
        self.assertEqual(len(narrowed.rows), 13)
        self.assertEqual(narrowed.rows[-1].valid_at, BASE + timedelta(hours=48))
        self.assertEqual(narrowed.rows[-1].targets, full_data.rows[24].targets)
        self.assertEqual(narrowed.rows[0].features, full_data.rows[12].features)
        self.assertEqual(selected["partition_counts"]["labelled"], 13)

    def test_recorded_and_assumed_availability_are_not_silently_interchangeable(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "assumed"
            shutil.copytree(HISTORY, archive)
            manifest_path = archive / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.update(availability_policy="assumed_delay", assumed_delay_seconds=300)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            lines = []
            for line in (archive / "records.jsonl").read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                record.pop("available_at", None)
                lines.append(json.dumps(record))
            (archive / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            output = Path(directory) / "output"
            summary = self.backfill(output, archives=[archive])
            derived, target, feature = targets_from_snapshots(output / "raw" / "fixtures", settings=self.settings,
                                                              mode="fixtures", output_dir=Path(directory) / "rejoined")
            self.assertTrue(target.exists())
            self.assertTrue(feature.exists())
        self.assertEqual(len(summary["availability_assumptions"]), 1)
        self.assertIn("300s", summary["availability_assumptions"][0])
        self.assertEqual(derived.availability_assumptions, summary["availability_assumptions"])

    def test_requested_missing_origin_hours_are_not_silently_truncated(self):
        with tempfile.TemporaryDirectory() as directory:
            end = BASE + timedelta(hours=72)
            summary = self.backfill(directory, as_of=end + timedelta(hours=1), end=end)
            dataset = TargetDataset.model_validate_json(Path(summary["target_file"]).read_text(encoding="utf-8"))
        self.assertEqual(len(dataset.rows), 73)
        self.assertEqual(dataset.rows[-1].feature_timestamp, end)
        self.assertEqual(dataset.rows[-1].partition, "forecast_only")

    def test_changed_download_metadata_and_records_filename_do_not_break_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            first = self.backfill(output)
            archive = Path(directory) / "copy"
            shutil.copytree(HISTORY, archive)
            manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
            manifest.update(records_file="renamed.jsonl", downloaded_at="2026-11-16T00:00:00Z")
            (archive / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            (archive / "records.jsonl").rename(archive / "renamed.jsonl")
            repeated = self.backfill(output, archives=[archive])
            audit = json.loads(Path(repeated["import_audit_file"]).read_text(encoding="utf-8"))
        self.assertEqual(first["dataset_id"], repeated["dataset_id"])
        self.assertEqual(repeated["raw_events_reused"], 72)
        self.assertFalse(repeated["target_created"])
        self.assertEqual(audit["archives"][0]["manifest"]["records_file"], "renamed.jsonl")

    def test_targets_from_saved_snapshots_persist_their_feature_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = self.backfill(directory)
            dataset, target, feature = targets_from_snapshots(Path(directory) / "raw" / "fixtures", settings=self.settings,
                                                             mode="fixtures", output_dir=Path(directory) / "rejoined")
            restored = FeatureRun.model_validate_json(feature.read_text(encoding="utf-8"))
            self.assertTrue(target.exists())
        self.assertEqual(dataset.feature_run_id, restored.run_id)
        self.assertEqual(dataset.summary()["partition_counts"], summary["partition_counts"])

    def test_invalid_archive_fails_before_publishing_any_events(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            with self.assertRaises(ValueError):
                self.backfill(output, archives=[Path(directory)])
            self.assertFalse(output.exists())

    def test_conflicting_existing_target_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = self.backfill(directory)
            target = Path(summary["target_file"])
            modified = json.loads(target.read_text(encoding="utf-8"))
            modified["rows"][0]["targets"]["temperature_c"] = -999
            target.write_text(json.dumps(modified), encoding="utf-8")
            before = target.read_bytes()
            with self.assertRaises(ValueError):
                self.backfill(directory)
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(list(Path(directory).rglob("*.tmp")), [])

    def test_cli_backfill_demonstration_is_synthetic_and_needs_no_http(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            with patch("agentweather.ingestion.transport.JsonTransport") as http:
                code = main(["backfill", "--env-file", "nonexistent.env", "--archive", str(HISTORY),
                             "--output-dir", directory, "--json"])
            http.assert_not_called()
            summary = json.loads(output.getvalue())
            self.assertTrue(Path(summary["target_file"]).exists())
        self.assertEqual(code, 0)
        self.assertEqual(summary["mode"], "fixtures")
        self.assertEqual(summary["partition_counts"]["forecast_only"], 24)

    def test_cli_historical_download_without_key_returns_clear_failure(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            with patch("agentweather.ingestion.transport.JsonTransport") as http:
                code = main(["backfill-air", "--env-file", "nonexistent.env", "--start", "2026-11-12T00:00:00Z",
                             "--end", "2026-11-13T00:00:00Z", "--assume-delay-seconds", "300",
                             "--archive-dir", directory, "--json"])
            http.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue())["error_code"], "missing_credentials")


if __name__ == "__main__":
    unittest.main()
