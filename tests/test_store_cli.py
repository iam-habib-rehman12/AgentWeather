"""Module 5 runnable commands, local recovery and honest connection reporting."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentweather.cli import main

HISTORY = Path(__file__).parent / "fixtures" / "history"


class StoreCommandTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def command(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            code = main([*args, "--env-file", "nonexistent.env", "--json"])
        return code, json.loads(output.getvalue())

    def test_local_demo_repeats_and_reads_complete_target_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "store.sqlite")
            with patch("agentweather.storage.hopsworks.HopsworksBackend") as cloud:
                code, first = self.command("store-demo", "--archive", str(HISTORY), "--database", database)
                retry_code, retry = self.command("store-demo", "--archive", str(HISTORY), "--database", database)
                read_code, read = self.command("store-read", "--backend", "local", "--database", database,
                                              "--mode", "fixtures", "--kind", "targets", "--snapshot-id", first["dataset_id"])
                cloud.assert_not_called()
        self.assertEqual((code, retry_code, read_code), (0, 0, 0))
        self.assertFalse(first["external_connections_tested"])
        self.assertEqual(first["backend"], "local")
        self.assertEqual(first["partition_counts"]["labelled"], 48)
        self.assertEqual(first["partition_counts"]["forecast_only"], 24)
        self.assertEqual(first["feature_count"], 446)
        self.assertEqual(retry["dataset_id"], first["dataset_id"])
        self.assertEqual(retry["features"]["rows"], {"created": 0, "reused": 72})
        self.assertEqual(read["snapshot"]["row_count"], 72)

    def test_missing_hopsworks_credentials_fail_without_sdk_login(self):
        with patch("agentweather.storage.hopsworks.import_module") as imports:
            code, result = self.command("store-init")
        imports.assert_not_called()
        self.assertEqual(code, 1)
        self.assertEqual(result["error_code"], "missing_credentials")

    def test_init_validates_all_groups_without_claiming_row_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            code, result = self.command("store-init", "--backend", "local", "--database", str(Path(directory) / "store.sqlite"))
        self.assertEqual(code, 0)
        self.assertEqual(result["group_count"], 12)
        self.assertFalse(result["verified"])
        self.assertFalse(result["external_connections_tested"])
        self.assertTrue(all(group["name"].endswith("_live") for group in result["groups"]))

    def test_invalid_inputs_fail_before_creating_local_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "store.sqlite"
            code, result = self.command("store-sync", "--backend", "local", "--database", str(database), "--feature-file", str(Path(directory) / "missing.json"))
            self.assertFalse(database.exists())
            self.assertEqual(code, 2)
            self.assertEqual(result["error_code"], "invalid_input")
            code, result = self.command("store-sync", "--backend", "local", "--database", str(database))
            self.assertEqual(code, 2)
            self.assertFalse(database.exists())

    def test_non_synthetic_demo_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)
            manifest = json.loads((HISTORY / "manifest.json").read_text(encoding="utf-8"))
            manifest["kind"] = "historical_archive"
            (archive / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (archive / "records.jsonl").write_bytes((HISTORY / "records.jsonl").read_bytes())
            code, result = self.command("store-demo", "--archive", str(archive), "--database", str(archive / "database.sqlite"))
            self.assertFalse((archive / "database.sqlite").exists())
        self.assertEqual(code, 2)
        self.assertEqual(result["error_code"], "invalid_input")

    def test_export_reconstructs_and_refuses_to_overwrite_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "store.sqlite")
            self.command("store-demo", "--archive", str(HISTORY), "--database", database)
            output = Path(directory) / "features.json"
            arguments = ("store-read", "--backend", "local", "--database", database, "--mode", "fixtures", "--output-file", str(output))
            code, result = self.command(*arguments)
            preserved = output.read_bytes()
            self.assertEqual(json.loads(preserved)["run_id"], result["snapshot"]["run_id"])
            retry_code, _ = self.command(*arguments)
            self.assertEqual(output.read_bytes(), preserved)
        self.assertEqual(code, 0)
        self.assertEqual(retry_code, 2)

    def test_invalid_local_database_reports_a_safe_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "broken.sqlite"
            database.write_text("not a database", encoding="utf-8")
            code, result = self.command("store-init", "--backend", "local", "--database", str(database))
        self.assertEqual(code, 2)
        self.assertEqual(result["error_code"], "local_storage_failed")


if __name__ == "__main__":
    unittest.main()
