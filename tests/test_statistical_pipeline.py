"""SARIMAX common protocol, causal replay and trusted artifact integration."""

from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentweather.analytics.demo import demo_snapshots
from agentweather.analytics.evaluation import chronological_split
from agentweather.backfill.targets import build_targets
from agentweather.cli import main
from agentweather.config import Settings
from agentweather.features.models import ValueQuality
from agentweather.metrics import Metric
from agentweather.storage.local import LocalBackend
from agentweather.storage.pipeline import sync_snapshots
from agentweather.storage.repository import FeatureRepository
from agentweather.storage.schema import canonical_json
from agentweather.training.models import TrainingError
from agentweather.training.statistical_artifacts import load_statistical, publish_statistical
from agentweather.training.statistical_bundle import StatisticalEvaluationAdapter
from agentweather.training.statistical_models import StatisticalConfig
from agentweather.training.statistical_pipeline import build_statistical_training


FAST_CONFIG = StatisticalConfig(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), trend="c",
                                maxiter=100, min_training_rows=2)


def quick_report(document, directory):
    for name in ("report.html", "model_vs_baseline.png"):
        (directory / name).write_text(document["training_id"], encoding="utf-8")


class StatisticalPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings(_env_file=None)
        cls.features, cls.targets = demo_snapshots(cls.settings)
        cls.document, cls.bundle = build_statistical_training(
            cls.features, cls.targets, settings=cls.settings, mode="fixtures", config=FAST_CONFIG)

    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def cached_fit(self, metric, training, **kwargs):
        metric = Metric(metric)
        if metric not in self.bundle.models:
            reason = self.document["training"][metric.value]["unavailable_reason"]
            raise TrainingError(reason, "Cached unavailable FAST optimizer result")
        return self.bundle.models[metric]

    def build(self, features=None, targets=None, settings=None, fit=None):
        with patch("agentweather.training.statistical_pipeline.fit_sarimax", side_effect=fit or self.cached_fit):
            return build_statistical_training(features or self.features, targets or self.targets,
                                               settings=settings or self.settings, mode="fixtures", config=FAST_CONFIG)

    def publish(self, directory, document=None, bundle=None):
        with patch("agentweather.training.statistical_report.render_statistical_report", side_effect=quick_report):
            return publish_statistical(document or self.document, bundle or self.bundle, Path(directory))

    def command(self, *args):
        output = StringIO()
        with redirect_stdout(output), patch("agentweather.training.statistical_pipeline.fit_sarimax", side_effect=self.cached_fit):
            code = main([*args, "--order", "1", "0", "0", "--seasonal-order", "0", "0", "0", "0",
                         "--trend", "c", "--maxiter", "100", "--min-training-rows", "2",
                         "--env-file", "nonexistent.env", "--json"])
        return code, json.loads(output.getvalue())

    def test_fitted_measurements_and_receipts_precede_the_same_common_boundary(self):
        split = chronological_split(self.targets)
        self.assertEqual(self.document["split"], split)
        self.assertEqual(split["counts"], {"train": 225, "validation": 63, "purged": 24,
                                          "forecast_only": 24, "matured": 312, "matured_unlabelled": 0})
        boundary = datetime.fromisoformat(split["validation_start"])
        excluded = set(split["validation_row_ids"] + split["purged_row_ids"] + split["forecast_only_row_ids"])
        self.assertGreater(len(self.bundle.models), 0)
        self.assertEqual(set(self.document["training"]), {metric.value for metric in Metric})
        for metric, model in self.bundle.models.items():
            training = self.document["training"][metric.value]
            self.assertEqual(training["training_row_ids"], split["train_row_ids"])
            self.assertEqual(training["series_origin_row_ids"], split["train_row_ids"])
            self.assertFalse(excluded.intersection(training["training_row_ids"]))
            self.assertLess(model.training_end, boundary)
            self.assertLess(model.state_available_at, boundary)
            self.assertEqual(model.training_count, 225)
            self.assertEqual(model.preprocessing["forecast_steps"], 24)
            for row in self.targets.rows:
                if row.row_id in set(training["training_row_ids"]):
                    self.assertLess(row.valid_at, boundary)
                    self.assertLess(row.target_quality[metric].provenance.received_at, boundary)

    def test_evaluation_identity_and_full_common_pairs_are_statistical(self):
        evaluation = self.document["evaluation"]
        self.assertEqual((self.document["family"], evaluation["model"]),
                         ("statistical_sarimax", "statistical_sarimax"))
        self.assertFalse(self.document["readiness"]["promotion_performed"])
        self.assertFalse(self.document["readiness"]["real_performance_measured"])
        self.assertTrue(self.document["synthetic"])
        self.assertIn("parameters", evaluation["policy"])
        for name, item in evaluation["metrics"].items():
            metric = Metric(name)
            available = metric in self.bundle.models and (metric != Metric.WIND_DIRECTION or Metric.WIND_SPEED in self.bundle.models)
            count = 63 if available else 0
            self.assertEqual((item["n_pairs"], item["matched_baseline"]["n_pairs"]), (count, count))
            self.assertEqual(item["full_validation"]["pair_row_ids"], item["matched_baseline"]["pair_row_ids"])

    def test_pipeline_passes_only_common_training_rows_and_strict_boundary_to_fit(self):
        calls = []
        def capture(metric, rows, **kwargs):
            calls.append((metric, [row.row_id for row in rows], kwargs["training_cutoff"]))
            return self.cached_fit(metric, rows, **kwargs)
        self.build(fit=capture)
        self.assertEqual(len(calls), 8)
        for _, ids, boundary in calls:
            self.assertEqual(ids, self.document["split"]["train_row_ids"])
            self.assertEqual(boundary.isoformat(), self.document["split"]["validation_start"])

    def test_future_measurements_cannot_change_an_earlier_bundle_prediction(self):
        origin = self.features.rows[270]
        self.assertIn(Metric.TEMPERATURE, self.bundle.models)
        original = self.bundle.predict([origin], history=self.features.rows)
        self.assertIsNotNone(original[Metric.TEMPERATURE.value][0])
        history = deepcopy(self.features.rows)
        for row in history:
            if row.hour > origin.hour:
                row.feature_values[Metric.TEMPERATURE] = 99.0
                row.feature_values[Metric.PRECIPITATION] = 100.0
                row.feature_values[Metric.WIND_DIRECTION] = 123.0
        self.assertEqual(original, self.bundle.predict([history[270]], history=history))

    def test_replay_never_uses_retrospective_observed_values(self):
        origin = self.features.rows[270]
        history = deepcopy(self.features.rows)
        for index, row in enumerate(history):
            if row.hour <= origin.hour:
                observed = row.observed.model_copy(update={"temperature_c": 99.0, "precipitation_mm": 100.0})
                history[index] = row.model_copy(update={"observed": observed})
        model = self.bundle.models[Metric.TEMPERATURE]
        self.assertEqual(model.predict([origin], history=self.features.rows),
                         model.predict([history[270]], history=history))

    def test_bundle_schema_city_and_missing_speed_direction_are_enforced(self):
        row = self.features.rows[-1]
        with self.assertRaises(TrainingError) as failure:
            self.bundle.predict([{}], history=self.features.rows)
        self.assertEqual(failure.exception.code, "invalid_statistical_context")
        for changed in (row.model_copy(update={"city": "Lahore"}),
                        row.model_copy(update={"features": {**row.features, "future_label": 0.0}})):
            with self.assertRaises(TrainingError) as failure:
                self.bundle.predict([changed], history=[changed])
            self.assertEqual(failure.exception.code, "invalid_statistical_context")
        bundle = deepcopy(self.bundle)
        bundle.models.pop(Metric.WIND_SPEED, None)
        predicted = bundle.predict(self.features.rows[-2:], history=self.features.rows)
        self.assertEqual(predicted[Metric.WIND_SPEED.value], [None, None])
        self.assertEqual(predicted[Metric.WIND_DIRECTION.value], [None, None])

    def test_validation_adapter_uses_exact_feature_origins_and_rejects_unknown_ones(self):
        selected = set(self.document["split"]["validation_row_ids"])
        rows = [row for row in self.targets.rows if row.row_id in selected][:2]
        model = self.bundle.models[Metric.TEMPERATURE]
        adapter = StatisticalEvaluationAdapter(model, self.features.rows)
        lookup = {row.hour: row for row in self.features.rows}
        self.assertEqual(adapter.training_count, model.training_count)
        self.assertEqual(adapter.predict(rows), model.predict([lookup[row.feature_timestamp] for row in rows],
                                                              history=self.features.rows))
        unknown = rows[0].model_copy(update={"feature_timestamp": rows[0].feature_timestamp + timedelta(days=100)})
        with self.assertRaises(TrainingError) as failure:
            adapter.predict([unknown])
        self.assertEqual(failure.exception.code, "invalid_statistical_context")

    def test_nonconvergence_leaves_output_unavailable_with_no_fallback(self):
        def fail_temperature(metric, rows, **kwargs):
            if metric == Metric.TEMPERATURE:
                raise TrainingError("statistical_nonconvergence", "simulated optimizer failure")
            return self.cached_fit(metric, rows, **kwargs)
        document, bundle = self.build(fit=fail_temperature)
        item = document["training"][Metric.TEMPERATURE.value]
        self.assertEqual((item["status"], item["training_count"], item["unavailable_reason"]),
                         ("unavailable", 0, "statistical_nonconvergence"))
        self.assertEqual(len(bundle.models), len(self.bundle.models) - 1)
        self.assertEqual(bundle.predict(self.features.rows[-1:], history=self.features.rows)[Metric.TEMPERATURE.value], [None])
        self.assertEqual(document["evaluation"]["metrics"][Metric.TEMPERATURE.value]["model_status"], "unavailable")

    def test_missing_labels_skip_only_that_output_without_imputing_truth(self):
        features = self.features.model_copy(deep=True)
        for index, row in enumerate(features.rows):
            observed = row.observed.model_copy(update={"uv_index": None,
                "sources": {metric: source for metric, source in row.observed.sources.items() if metric != Metric.UV}})
            row.observation_quality[Metric.UV] = ValueQuality(status="missing", reason="sensor_unavailable")
            features.rows[index] = row.model_copy(update={"observed": observed})
        document, bundle = self.build(features=features, targets=build_targets(features))
        self.assertNotIn(Metric.UV, bundle.models)
        self.assertEqual(document["training"][Metric.UV.value]["eligible_label_count"], 0)
        self.assertEqual(bundle.predict(features.rows[-1:], history=features.rows)[Metric.UV.value], [None])
        self.assertEqual(document["training"][Metric.TEMPERATURE.value]["training_count"], 225)

    def test_short_history_records_diagnostics_without_fitting_models(self):
        features = self.features.model_copy(update={"rows": self.features.rows[:48], "as_of": self.features.rows[47].hour})
        document, bundle = self.build(features=features, targets=build_targets(features))
        self.assertEqual(bundle.models, {})
        self.assertFalse(document["readiness"]["all_outputs_trained"])
        self.assertTrue(all(value == [None] for value in bundle.predict(features.rows[-1:], history=features.rows).values()))

    def test_mirrored_future_feature_injection_is_rejected_before_fitting(self):
        features = self.features.model_copy(deep=True)
        for row in features.rows:
            row.features["future_temperature_target"] = 99.0
        with patch("agentweather.training.statistical_pipeline.fit_sarimax") as fitter:
            with self.assertRaises(TrainingError) as failure:
                build_statistical_training(features, build_targets(features), settings=self.settings,
                                             mode="fixtures", config=FAST_CONFIG)
            fitter.assert_not_called()
        self.assertEqual(failure.exception.code, "invalid_feature_lineage")

    def test_artifact_roundtrip_reuses_content_and_preserves_causal_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact, created = self.publish(directory)
            repeated, created_again = self.publish(directory)
            loaded = load_statistical(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
            rows = self.features.rows[-2:]
            self.assertEqual(loaded.predict(rows, history=self.features.rows), self.bundle.predict(rows, history=self.features.rows))
            self.assertEqual(artifact, repeated)
            self.assertTrue(created)
            self.assertFalse(created_again)
            manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["files"]["model.joblib"], self.document["model_sha256"])

    def test_rehashed_evaluation_copy_and_model_tampering_cannot_be_reused(self):
        for filename, payload in (("evaluation.json", b"{}"), ("model.joblib", b"tampered model")):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                artifact, _ = self.publish(directory)
                target = artifact / filename
                target.write_bytes(payload)
                manifest_path = artifact / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["files"][filename] = sha256(payload).hexdigest()
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with patch("joblib.load") as loader:
                    with self.assertRaises(TrainingError) as failure:
                        load_statistical(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
                    loader.assert_not_called()
                self.assertEqual(failure.exception.code, "artifact_conflict")
                with self.assertRaises(TrainingError) as failure:
                    self.publish(directory)
                self.assertEqual(failure.exception.code, "artifact_conflict")
                self.assertEqual(target.read_bytes(), payload)

    def test_loader_trust_context_and_exact_statistical_runtime_are_checked_first(self):
        with patch("agentweather.training.artifacts._read_verified") as reader:
            with self.assertRaises(TrainingError) as failure:
                load_statistical(Path("missing"), expected_city="Karachi", expected_mode="fixtures")
            reader.assert_not_called()
            self.assertEqual(failure.exception.code, "untrusted_model")
        with tempfile.TemporaryDirectory() as directory:
            artifact, _ = self.publish(directory)
            with patch("joblib.load") as loader:
                for city, mode in (("Lahore", "fixtures"), ("Karachi", "live")):
                    with self.assertRaises(TrainingError) as failure:
                        load_statistical(artifact, expected_city=city, expected_mode=mode, trusted=True)
                    self.assertEqual(failure.exception.code, "artifact_context_mismatch")
                changed = {**self.document["dependencies"], "statsmodels": "0.0.0"}
                with patch("agentweather.training.statistical_pipeline.statistical_versions", return_value=changed):
                    with self.assertRaises(TrainingError) as failure:
                        load_statistical(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
                self.assertEqual(failure.exception.code, "dependency_version_mismatch")
                changed_family = {**self.document, "family": "classical_random_forest"}
                with patch("agentweather.training.artifacts._read_verified", return_value=(changed_family, b"ignored")):
                    with self.assertRaises(TrainingError) as failure:
                        load_statistical(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
                self.assertEqual(failure.exception.code, "artifact_family_mismatch")
                loader.assert_not_called()

    def test_renderer_failure_publishes_nothing_and_model_mutation_is_refused(self):
        def fail_report(document, directory):
            (directory / "report.html").write_text("unfinished", encoding="utf-8")
            raise OSError("simulated renderer failure")
        with tempfile.TemporaryDirectory() as directory:
            with patch("agentweather.training.statistical_report.render_statistical_report", side_effect=fail_report):
                with self.assertRaises(OSError):
                    publish_statistical(self.document, self.bundle, Path(directory))
            self.assertEqual(list((Path(directory) / "fixtures").iterdir()), [])
            _, created = self.publish(directory)
            self.assertTrue(created)
        bundle = deepcopy(self.bundle)
        bundle.models[Metric.TEMPERATURE].results["value"].params[0] += 1
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TrainingError) as failure:
                publish_statistical(self.document, bundle, Path(directory))
            self.assertEqual(failure.exception.code, "invalid_artifact")
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_file_cli_requires_linked_snapshots_and_correct_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            feature, target = Path(directory) / "features.json", Path(directory) / "targets.json"
            feature.write_text(canonical_json(self.features.model_dump(mode="json")), encoding="utf-8")
            target.write_text(canonical_json(self.targets.model_dump(mode="json")), encoding="utf-8")
            code, result = self.command("train-statistical", "--target-file", str(target))
            self.assertEqual((code, result["error_code"]), (2, "invalid_input"))
            code, result = self.command("train-statistical", "--target-file", str(target), "--feature-file", str(feature))
            self.assertEqual((code, result["error_code"]), (2, "invalid_dataset"))
            with patch("agentweather.training.statistical_report.render_statistical_report", side_effect=quick_report):
                code, result = self.command("train-statistical", "--mode", "fixtures", "--target-file", str(target),
                                             "--feature-file", str(feature), "--output-dir", str(Path(directory) / "models"))
            ready = self.document["readiness"]["all_outputs_trained"] and self.document["readiness"]["all_outputs_scored"]
            self.assertEqual((code, result["status"], result["backend"]),
                             (0 if ready else 1, "demo" if ready else "partial", "snapshot_files"))
            self.assertEqual(result["training_id"], self.document["training_id"])
            written = json.loads(Path(result["training_file"]).read_text(encoding="utf-8"))
            self.assertEqual(written["source_feature_hash"], self.document["source_feature_hash"])
            self.assertEqual(written["source_target_hash"], self.document["source_target_hash"])
            self.assertEqual(written["evaluation"], self.document["evaluation"])

    def test_local_store_cli_reconstructs_one_complete_linked_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "features.sqlite"
            backend = LocalBackend(database)
            try:
                repository = FeatureRepository(backend, settings=self.settings, mode="fixtures")
                sync_snapshots(repository, features=self.features, targets=self.targets)
            finally:
                backend.close()
            with patch("agentweather.training.statistical_report.render_statistical_report", side_effect=quick_report):
                code, result = self.command("train-statistical", "--mode", "fixtures", "--backend", "local",
                                             "--database", str(database), "--dataset-id", self.targets.dataset_id,
                                             "--output-dir", str(Path(directory) / "models"))
            ready = self.document["readiness"]["all_outputs_trained"] and self.document["readiness"]["all_outputs_scored"]
            self.assertEqual((code, result["backend"], result["dataset_id"]), (0 if ready else 1, "local", self.targets.dataset_id))
            self.assertFalse(result["external_connections_tested"])

    def test_invalid_split_config_or_service_leaves_no_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            code, result = self.command("train-statistical-demo", "--validation-fraction", "nan", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (2, "invalid_split"))
            self.assertEqual(list(Path(directory).iterdir()), [])
            code, result = self.command("train-statistical", "--dataset-id", "unknown", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (1, "missing_credentials"))
            code, result = self.command("train-statistical", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (2, "invalid_input"))
        for changes in ({"order": (True, 0, 0)}, {"seasonal_order": (1, 0, 0, 0)}, {"trend": "unsafe"}, {"maxiter": 0}):
            with self.subTest(changes=changes), self.assertRaises(TrainingError) as failure:
                StatisticalConfig(**changes)
            self.assertEqual(failure.exception.code, "invalid_config")

    def test_four_service_secrets_are_removed_from_statistical_metadata_and_saved_ledgers(self):
        secrets = ["weather-secret-abc", "aqicn-secret-abc", "hops-secret-abc", "groq-secret-abc"]
        settings = Settings(_env_file=None, openweather_api_key=secrets[0], aqicn_api_token=secrets[1],
                            hopsworks_api_key=secrets[2], groq_api_key=secrets[3])
        targets = self.targets.model_copy(update={"availability_assumptions": [";".join(secrets)]})
        document, bundle = self.build(targets=targets, settings=settings)
        serialized = canonical_json(document)
        for secret in secrets:
            self.assertNotIn(secret, serialized)
        self.assertIn("[REDACTED]", serialized)
        with tempfile.TemporaryDirectory() as directory:
            artifact, _ = self.publish(directory, document=document, bundle=bundle)
            for filename in ("training.json", "baseline.json", "evaluation.json"):
                content = (artifact / filename).read_text(encoding="utf-8")
                for secret in secrets:
                    self.assertNotIn(secret, content)


if __name__ == "__main__":
    unittest.main()
