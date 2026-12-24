"""Causal training integration, verified model artifacts and command inputs."""

from contextlib import redirect_stdout
from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentweather.analytics.demo import demo_snapshots
from agentweather.backfill.targets import build_targets
from agentweather.cli import main
from agentweather.config import Settings
from agentweather.features.models import ValueQuality
from agentweather.metrics import Metric
from agentweather.storage.local import LocalBackend
from agentweather.storage.pipeline import sync_snapshots
from agentweather.storage.repository import FeatureRepository
from agentweather.storage.schema import canonical_json
from agentweather.training.artifacts import load_classical, publish_classical
from agentweather.training.models import ClassicalConfig, TrainingError
from agentweather.training.pipeline import build_classical_training
from agentweather.training.validation import training_snapshots


FAST_CONFIG = ClassicalConfig(n_estimators=4, max_depth=3, min_training_rows=2)


def quick_report(document, directory):
    """Leave rendering to report QA while exercising immutable artifact commits."""
    for name in ("report.html", "model_vs_baseline.png"):
        (directory / name).write_text(document["training_id"], encoding="utf-8")


class ClassicalPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings(_env_file=None)
        cls.features, cls.targets = demo_snapshots(cls.settings)
        cls.document, cls.bundle = build_classical_training(
            cls.features, cls.targets, settings=cls.settings, mode="fixtures", config=FAST_CONFIG)

    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def command(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            code = main([*args, "--n-estimators", "4", "--max-depth", "3", "--min-training-rows", "2",
                         "--env-file", "nonexistent.env", "--json"])
        return code, json.loads(output.getvalue())

    def publish(self, directory):
        with patch("agentweather.training.report.render_classical_report", side_effect=quick_report):
            return publish_classical(self.document, self.bundle, Path(directory))

    def reject_snapshots(self, features, targets, code):
        with self.assertRaises(TrainingError) as failure:
            training_snapshots(features, targets, settings=self.settings, mode="fixtures")
        self.assertEqual(failure.exception.code, code)

    def test_all_fitted_rows_belong_only_to_the_purged_training_window(self):
        split = self.document["split"]
        self.assertEqual(split["counts"], {"train": 225, "validation": 63, "purged": 24,
                                          "forecast_only": 24, "matured": 312, "matured_unlabelled": 0})
        excluded = set(split["purged_row_ids"] + split["validation_row_ids"] + split["forecast_only_row_ids"])
        for item in self.document["training"].values():
            self.assertEqual(item["training_row_ids"], split["train_row_ids"])
            self.assertEqual(item["training_count"], 225)
            self.assertFalse(excluded.intersection(item["training_row_ids"]))
            self.assertEqual(item["preprocessing"]["fitted_on"], "training_rows_only")
        self.assertFalse(self.document["readiness"]["real_performance_measured"])
        self.assertFalse(self.document["readiness"]["promotion_performed"])
        self.assertTrue(self.document["synthetic"])
        for metric in Metric:
            item = self.document["evaluation"]["metrics"][metric.value]
            self.assertEqual((item["n_pairs"], item["matched_baseline"]["n_pairs"]), (63, 63))

    def test_mirrored_future_feature_injection_is_rejected_even_with_matching_targets(self):
        features = self.features.model_copy(deep=True)
        for row in features.rows:
            row.features["future_temperature_target"] = 99.0
        targets = build_targets(features)
        self.reject_snapshots(features, targets, "invalid_feature_lineage")

    def test_mirrored_corruption_of_existing_rolling_feature_is_rejected(self):
        features = self.features.model_copy(deep=True)
        features.rows[100].features["temperature_c__rolling_mean_24h"] += 99
        targets = build_targets(features)
        self.reject_snapshots(features, targets, "invalid_feature_lineage")

    def test_late_input_receipt_is_rejected_before_model_fitting(self):
        features = self.features.model_copy(deep=True)
        row = features.rows[100]
        row.quality[Metric.TEMPERATURE] = row.quality[Metric.TEMPERATURE].model_copy(
            update={"received_at": row.hour + timedelta(minutes=1)})
        self.reject_snapshots(features, self.targets, "invalid_dataset")

    def test_missing_input_receipt_age_or_source_is_rejected(self):
        for changes in ({"received_at": None}, {"age_hours": 10.0}, {"source": "future_provider"}):
            with self.subTest(changes=changes):
                features = self.features.model_copy(deep=True)
                row = features.rows[100]
                row.quality[Metric.TEMPERATURE] = row.quality[Metric.TEMPERATURE].model_copy(update=changes)
                if changes == {"received_at": None}:
                    self.reject_snapshots(features, self.targets, "invalid_dataset")
                else:
                    self.reject_snapshots(features, self.targets, "invalid_feature_lineage")

    def test_trimmed_feature_warmup_is_rejected_but_target_range_keeps_full_context(self):
        features = self.features.model_copy(update={"rows": self.features.rows[24:]})
        targets = build_targets(features)
        self.reject_snapshots(features, targets, "invalid_feature_lineage")
        ranged = build_targets(self.features, start=self.features.rows[24].hour, end=self.features.rows[300].hour)
        validated, selected = training_snapshots(self.features, ranged, settings=self.settings, mode="fixtures")
        self.assertEqual(len(validated.rows), 336)
        self.assertEqual(len(selected.rows), 277)

    def test_feature_timezone_and_rolling_policy_must_match_training_contract(self):
        for changes in ({"timezone": "UTC"}, {"policy": {**self.features.policy, "rolling_windows_hours": [3, 12, 24]}}):
            with self.subTest(changes=changes):
                features = self.features.model_copy(update=changes)
                self.reject_snapshots(features, self.targets, "invalid_feature_lineage")

    def test_missing_output_labels_skip_only_that_model_and_prediction_stays_missing(self):
        features = self.features.model_copy(deep=True)
        for index, row in enumerate(features.rows):
            observed = row.observed.model_copy(update={"uv_index": None,
                "sources": {metric: source for metric, source in row.observed.sources.items() if metric != Metric.UV}})
            row.observation_quality[Metric.UV] = ValueQuality(status="missing", reason="sensor_unavailable")
            features.rows[index] = row.model_copy(update={"observed": observed})
        targets = build_targets(features)
        document, bundle = build_classical_training(features, targets, settings=self.settings,
                                                     mode="fixtures", config=FAST_CONFIG)
        self.assertEqual(document["training"][Metric.UV.value]["status"], "insufficient_training_labels")
        self.assertEqual(document["training"][Metric.UV.value]["training_count"], 0)
        self.assertEqual(len(bundle.models), 7)
        predictions = bundle.predict(features.rows[-24:])
        self.assertEqual(predictions[Metric.UV.value], [None] * 24)
        self.assertTrue(all(value is not None for value in predictions[Metric.TEMPERATURE.value]))

    def test_insufficient_history_creates_diagnostics_without_fitting_any_model(self):
        features = self.features.model_copy(update={"rows": self.features.rows[:48], "as_of": self.features.rows[47].hour})
        targets = build_targets(features)
        document, bundle = build_classical_training(features, targets, settings=self.settings,
                                                     mode="fixtures", config=FAST_CONFIG)
        self.assertEqual(bundle.models, {})
        self.assertFalse(document["readiness"]["all_outputs_trained"])
        self.assertFalse(document["readiness"]["all_outputs_scored"])
        self.assertTrue(all(values == [None] for values in bundle.predict(features.rows[-1:]).values()))

    def test_rain_bundle_is_classifier_with_only_observed_binary_training_labels(self):
        estimator = self.bundle.models[Metric.RAIN_PROBABILITY]
        self.assertEqual(estimator.preprocessing["estimator"]["class"], "RandomForestClassifier")
        self.assertEqual(estimator.preprocessing["estimator"]["classes"], [0.0, 1.0])
        ids = set(self.document["training"][Metric.RAIN_PROBABILITY.value]["training_row_ids"])
        self.assertEqual({row.targets[Metric.RAIN_PROBABILITY] for row in self.targets.rows if row.row_id in ids}, {0.0, 1.0})
        self.assertTrue(all(0 <= value <= 1 for value in estimator.predict(self.features.rows[-24:])))

    def test_bundle_suppresses_heading_without_speed_and_preserves_schema(self):
        other_city = self.features.rows[-1].model_copy(update={"city": "Lahore"})
        with self.assertRaises(TrainingError) as failure:
            self.bundle.predict([other_city])
        self.assertEqual(failure.exception.code, "model_city_mismatch")
        bundle = deepcopy(self.bundle)
        del bundle.models[Metric.WIND_SPEED]
        output = bundle.predict(self.features.rows[-2:])
        self.assertEqual(output[Metric.WIND_DIRECTION.value], [None, None])
        self.assertEqual(output[Metric.WIND_SPEED.value], [None, None])
        row = self.features.rows[-1].model_copy(deep=True)
        row.features["extra"] = 0
        with self.assertRaises(TrainingError) as failure:
            bundle.predict([row])
        self.assertEqual(failure.exception.code, "invalid_feature_schema")

    def test_artifacts_round_trip_preserves_predictions_and_reuses_identical_content(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact, created = self.publish(directory)
            repeated, created_again = self.publish(directory)
            loaded = load_classical(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
            self.assertEqual(self.bundle.predict(self.features.rows[-24:]), loaded.predict(self.features.rows[-24:]))
            self.assertEqual(repeated, artifact)
            self.assertTrue(created)
            self.assertFalse(created_again)
            self.assertEqual(json.loads((artifact / "split.json").read_text(encoding="utf-8")), self.document["split"])
            manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["files"]["model.joblib"], self.document["model_sha256"])

    def test_changed_and_rehashed_evaluation_copy_is_never_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact, _ = self.publish(directory)
            output = artifact / "evaluation.json"
            output.write_text("{}", encoding="utf-8")
            manifest_path = artifact / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["evaluation.json"] = sha256(output.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            before = output.read_bytes()
            with self.assertRaises(TrainingError) as failure:
                self.publish(directory)
            self.assertEqual(failure.exception.code, "artifact_conflict")
            self.assertEqual(output.read_bytes(), before)

    def test_changed_model_is_rejected_before_deserialization_even_if_manifest_is_rehashed(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact, _ = self.publish(directory)
            model = artifact / "model.joblib"
            model.write_bytes(b"untrusted model bytes")
            manifest_path = artifact / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["model.joblib"] = sha256(model.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch("joblib.load") as loader:
                with self.assertRaises(TrainingError) as failure:
                    load_classical(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
                loader.assert_not_called()
            self.assertEqual(failure.exception.code, "artifact_conflict")

    def test_loader_checks_city_mode_and_runtime_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact, _ = self.publish(directory)
            with patch("joblib.load") as loader:
                for city, mode in (("Lahore", "fixtures"), ("Karachi", "live")):
                    with self.assertRaises(TrainingError) as failure:
                        load_classical(artifact, expected_city=city, expected_mode=mode, trusted=True)
                    self.assertEqual(failure.exception.code, "artifact_context_mismatch")
                changed_versions = {**self.document["dependencies"], "scikit-learn": "0.0.0"}
                with patch("agentweather.training.pipeline.dependency_versions", return_value=changed_versions):
                    with self.assertRaises(TrainingError) as failure:
                        load_classical(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
                self.assertEqual(failure.exception.code, "dependency_version_mismatch")
                loader.assert_not_called()

    def test_untrusted_artifact_is_refused_before_reading_or_deserializing(self):
        with patch("agentweather.training.artifacts._read_verified") as reader, patch("joblib.load") as loader:
            with self.assertRaises(TrainingError) as failure:
                load_classical(Path("nonexistent"), expected_city="Karachi", expected_mode="fixtures")
            self.assertEqual(failure.exception.code, "untrusted_model")
            reader.assert_not_called()
            loader.assert_not_called()

    def test_artifact_identity_or_model_mutation_cannot_overwrite_or_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            for changes in ({"training_id": "../escape"}, {"mode": "../escape"}, {"city": "Lahore"}):
                with self.assertRaises(TrainingError) as failure:
                    publish_classical({**self.document, **changes}, self.bundle, Path(directory))
                self.assertEqual(failure.exception.code, "invalid_artifact")
            bundle = deepcopy(self.bundle)
            bundle.models[Metric.TEMPERATURE].pipeline.named_steps["model"].estimators_[0].tree_.value[0] += 1
            with self.assertRaises(TrainingError) as failure:
                publish_classical(self.document, bundle, Path(directory))
            self.assertEqual(failure.exception.code, "invalid_artifact")
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_renderer_failure_commits_nothing_and_retry_recovers(self):
        def failing_report(document, directory):
            (directory / "report.html").write_text("incomplete", encoding="utf-8")
            raise OSError("simulated renderer failure")
        with tempfile.TemporaryDirectory() as directory:
            with patch("agentweather.training.report.render_classical_report", side_effect=failing_report):
                with self.assertRaises(OSError):
                    publish_classical(self.document, self.bundle, Path(directory))
            self.assertEqual(list((Path(directory) / "fixtures").iterdir()), [])
            artifact, created = self.publish(directory)
            self.assertTrue(created)
            self.assertTrue((artifact / "manifest.json").is_file())

    def test_file_command_requires_both_snapshots_and_matching_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            feature, target = Path(directory) / "features.json", Path(directory) / "targets.json"
            feature.write_text(canonical_json(self.features.model_dump(mode="json")), encoding="utf-8")
            target.write_text(canonical_json(self.targets.model_dump(mode="json")), encoding="utf-8")
            code, result = self.command("train-classical", "--target-file", str(target))
            self.assertEqual((code, result["error_code"]), (2, "invalid_input"))
            code, result = self.command("train-classical", "--target-file", str(target), "--feature-file", str(feature))
            self.assertEqual((code, result["error_code"]), (2, "invalid_dataset"))
            with patch("agentweather.training.report.render_classical_report", side_effect=quick_report):
                code, result = self.command("train-classical", "--mode", "fixtures", "--target-file", str(target),
                                             "--feature-file", str(feature), "--output-dir", str(Path(directory) / "models"))
            self.assertEqual((code, result["status"], result["backend"]), (0, "demo", "snapshot_files"))
            self.assertFalse(result["external_connections_tested"])

    def test_local_feature_store_command_reads_one_complete_linked_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "store.sqlite"
            backend = LocalBackend(database)
            try:
                repository = FeatureRepository(backend, settings=self.settings, mode="fixtures")
                sync_snapshots(repository, features=self.features, targets=self.targets)
            finally:
                backend.close()
            with patch("agentweather.training.report.render_classical_report", side_effect=quick_report):
                code, result = self.command("train-classical", "--mode", "fixtures", "--backend", "local",
                                             "--database", str(database), "--dataset-id", self.targets.dataset_id,
                                             "--output-dir", str(Path(directory) / "models"))
            self.assertEqual((code, result["backend"], result["dataset_id"]), (0, "local", self.targets.dataset_id))
            self.assertEqual(result["training_id"], self.document["training_id"])

    def test_cli_bad_split_or_missing_service_credentials_leaves_no_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            code, result = self.command("train-classical-demo", "--validation-fraction", "nan", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (2, "invalid_split"))
            self.assertEqual(list(Path(directory).iterdir()), [])
            code, result = self.command("train-classical", "--dataset-id", "unknown", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (1, "missing_credentials"))
            code, result = self.command("train-classical", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (2, "invalid_input"))

    def test_four_service_secrets_are_redacted_from_training_and_persisted_ledger(self):
        secrets = ["weather-secret-abc", "aqicn-secret-abc", "hops-secret-abc", "groq-secret-abc"]
        settings = Settings(_env_file=None, openweather_api_key=secrets[0], aqicn_api_token=secrets[1],
                            hopsworks_api_key=secrets[2], groq_api_key=secrets[3])
        targets = self.targets.model_copy(update={"availability_assumptions": [";".join(secrets)]})
        document, bundle = build_classical_training(self.features, targets, settings=settings,
                                                     mode="fixtures", config=FAST_CONFIG)
        serialized = canonical_json(document)
        for secret in secrets:
            self.assertTrue(secret not in serialized, "A configured service secret leaked into training metadata")
        self.assertTrue("[REDACTED]" in serialized, "Training assumptions should record explicit secret redaction")
        with tempfile.TemporaryDirectory() as directory, patch("agentweather.training.report.render_classical_report", side_effect=quick_report):
            artifact, _ = publish_classical(document, bundle, Path(directory))
            for name in ("training.json", "evaluation.json", "baseline.json"):
                content = (artifact / name).read_text(encoding="utf-8")
                for secret in secrets:
                    self.assertTrue(secret not in content, f"A configured service secret leaked into {name}")


if __name__ == "__main__":
    unittest.main()
