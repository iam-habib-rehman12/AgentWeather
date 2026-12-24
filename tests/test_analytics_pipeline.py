"""Reproducible Module 6 artifacts and complete snapshot command paths."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentweather.analytics.demo import demo_snapshots
from agentweather.analytics.models import AnalyticsError
from agentweather.analytics.pipeline import build_analysis, publish_analysis
from agentweather.cli import main
from agentweather.config import Settings
from agentweather.storage.local import LocalBackend
from agentweather.storage.pipeline import sync_snapshots
from agentweather.storage.repository import FeatureRepository
from agentweather.storage.schema import canonical_json


def quick_report(document, directory):
    """A fault-test artifact producer; real Matplotlib output is verified in CLI QA."""
    for name in ("report.html", "observations.png", "distributions.png", "hourly_profiles.png", "correlations.png", "baseline.png"):
        (directory / name).write_text(document["analysis_id"], encoding="utf-8")


class AnalyticsPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings(_env_file=None)
        cls.features, cls.targets = demo_snapshots(cls.settings)

    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def command(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            code = main([*args, "--env-file", "nonexistent.env", "--json"])
        return code, json.loads(output.getvalue())

    def document(self, **kwargs):
        return build_analysis(self.features, self.targets, settings=self.settings, mode="fixtures", **kwargs)

    def test_artifacts_reuse_and_split_is_reproducible_without_real_performance_claim(self):
        with tempfile.TemporaryDirectory() as directory, patch("agentweather.analytics.pipeline.render_report", side_effect=quick_report):
            code, first = self.command("analyze-demo", "--output-dir", directory)
            retry_code, repeated = self.command("analyze-demo", "--output-dir", directory)
            document = json.loads(Path(first["analysis_file"]).read_text(encoding="utf-8"))
            split = json.loads(Path(first["split_file"]).read_text(encoding="utf-8"))
        self.assertEqual((code, retry_code), (0, 0))
        self.assertEqual(first["status"], "demo")
        self.assertFalse(first["readiness"]["real_performance_measured"])
        self.assertFalse(first["external_connections_tested"])
        self.assertEqual(first["split_counts"], {"train": 225, "validation": 63, "purged": 24,
                                             "forecast_only": 24, "matured": 312, "matured_unlabelled": 0})
        self.assertTrue(all(item["n_pairs"] == 63 for item in first["baseline_metrics"].values()))
        self.assertEqual(split, document["split"])
        self.assertEqual(first["analysis_id"], repeated["analysis_id"])
        self.assertFalse(repeated["artifact_created"])

    def test_repository_analysis_reconstructs_one_complete_linked_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "store.sqlite"
            backend = LocalBackend(database)
            repository = FeatureRepository(backend, settings=self.settings, mode="fixtures")
            sync_snapshots(repository, features=self.features, targets=self.targets)
            backend.close()
            with patch("agentweather.analytics.pipeline.render_report", side_effect=quick_report):
                code, result = self.command("analyze", "--backend", "local", "--database", str(database),
                                            "--mode", "fixtures", "--dataset-id", self.targets.dataset_id,
                                            "--output-dir", str(Path(directory) / "analysis"))
        self.assertEqual(code, 0)
        self.assertEqual(result["backend"], "local")
        self.assertEqual(result["dataset_id"], self.targets.dataset_id)
        self.assertEqual(result["split_counts"]["purged"], 24)

    def test_paired_files_require_matching_mode_and_both_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            feature = Path(directory) / "features.json"
            target = Path(directory) / "targets.json"
            feature.write_text(canonical_json(self.features.model_dump(mode="json")), encoding="utf-8")
            target.write_text(canonical_json(self.targets.model_dump(mode="json")), encoding="utf-8")
            code, result = self.command("analyze", "--target-file", str(target))
            self.assertEqual((code, result["error_code"]), (2, "invalid_input"))
            code, result = self.command("analyze", "--target-file", str(target), "--feature-file", str(feature))
            self.assertEqual((code, result["error_code"]), (2, "invalid_dataset"))
            with patch("agentweather.analytics.pipeline.render_report", side_effect=quick_report):
                code, result = self.command("analyze", "--target-file", str(target), "--feature-file", str(feature),
                                            "--mode", "fixtures", "--output-dir", str(Path(directory) / "analysis"))
            self.assertEqual(code, 0)
            self.assertEqual(result["backend"], "snapshot_files")

    def test_bad_split_and_missing_store_credentials_fail_without_partial_report(self):
        with tempfile.TemporaryDirectory() as directory:
            code, result = self.command("analyze-demo", "--validation-fraction", "nan", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (2, "invalid_split"))
            self.assertEqual(list(Path(directory).iterdir()), [])
            code, result = self.command("analyze", "--dataset-id", "unknown", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (1, "missing_credentials"))

    def test_changed_or_rehashed_split_artifact_is_never_reused(self):
        document = self.document()
        with tempfile.TemporaryDirectory() as directory, patch("agentweather.analytics.pipeline.render_report", side_effect=quick_report):
            artifact, _ = publish_analysis(document, Path(directory))
            split = artifact / "split.json"
            split.write_text("{}", encoding="utf-8")
            manifest_path = artifact / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["split.json"] = sha256(split.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            before = split.read_bytes()
            with self.assertRaises(AnalyticsError) as failure:
                publish_analysis(document, Path(directory))
            self.assertEqual(failure.exception.code, "artifact_conflict")
            self.assertEqual(split.read_bytes(), before)

    def test_renderer_failure_publishes_no_directory_and_retry_recovers(self):
        document = self.document()
        def failing_report(analysis, directory):
            (directory / "report.html").write_text("unfinished", encoding="utf-8")
            raise OSError("simulated render failure")
        with tempfile.TemporaryDirectory() as directory:
            with patch("agentweather.analytics.pipeline.render_report", side_effect=failing_report):
                with self.assertRaises(OSError):
                    publish_analysis(document, Path(directory))
            self.assertEqual(list((Path(directory) / "fixtures").iterdir()), [])
            with patch("agentweather.analytics.pipeline.render_report", side_effect=quick_report):
                artifact, created = publish_analysis(document, Path(directory))
            self.assertTrue(created)
            self.assertTrue((artifact / "manifest.json").exists())

    def test_mutated_artifact_identity_cannot_escape_output_directory(self):
        document = self.document()
        with tempfile.TemporaryDirectory() as directory:
            for changes in ({"analysis_id": "../escape"}, {"mode": "../escape"}, {"city": "Lahore"}):
                with self.assertRaises(AnalyticsError):
                    publish_analysis({**document, **changes}, Path(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_four_service_secrets_are_redacted_from_analysis_and_pair_ledger(self):
        secrets = ["weather-secret-abc", "aqicn-secret-abc", "hops-secret-abc", "groq-secret-abc"]
        settings = Settings(_env_file=None, openweather_api_key=secrets[0], aqicn_api_token=secrets[1],
                            hopsworks_api_key=secrets[2], groq_api_key=secrets[3])
        targets = self.targets.model_copy(update={"availability_assumptions": [";".join(secrets)]})
        document = build_analysis(self.features, targets, settings=settings, mode="fixtures")
        serialized = canonical_json(document)
        for secret in secrets:
            self.assertNotIn(secret, serialized)
        self.assertIn("[REDACTED]", serialized)


if __name__ == "__main__":
    unittest.main()
