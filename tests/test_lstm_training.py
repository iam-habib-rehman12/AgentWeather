"""LSTM common split, causal replay, immutable artifacts and report integration."""

from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timedelta
from hashlib import sha256
import importlib.util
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
from agentweather.training.lstm_artifacts import load_lstm, publish_lstm
from agentweather.training.lstm_bundle import LSTMEvaluationAdapter
from agentweather.training.lstm_models import LSTMConfig
from agentweather.training.lstm_pipeline import build_lstm_training
from agentweather.training.lstm_report import render_lstm_report
from agentweather.training.models import TrainingError


HAS_TORCH = importlib.util.find_spec("torch") is not None
FAST_CONFIG = LSTMConfig(lookback_hours=4, hidden_size=4, epochs=2, batch_size=32, min_training_rows=2)


def quick_report(document, directory):
    for name in ("report.html", "model_vs_baseline.png"):
        (directory / name).write_text(document["training_id"], encoding="utf-8")


@unittest.skipUnless(HAS_TORCH, "Optional PyTorch dependencies are unavailable")
class LSTMTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings(_env_file=None)
        cls.features, cls.targets = demo_snapshots(cls.settings)
        cls.document, cls.bundle = build_lstm_training(
            cls.features, cls.targets, settings=cls.settings, mode="fixtures", config=FAST_CONFIG)

    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def cached_fit(self, metric, training, **kwargs):
        return self.bundle.models[Metric(metric)]

    def build(self, features=None, targets=None, settings=None, fit=None):
        with patch("agentweather.training.lstm_pipeline.fit_lstm", side_effect=fit or self.cached_fit):
            return build_lstm_training(features or self.features, targets or self.targets,
                                       settings=settings or self.settings, mode="fixtures", config=FAST_CONFIG)

    def publish(self, directory, document=None, bundle=None):
        with patch("agentweather.training.lstm_report.render_lstm_report", side_effect=quick_report):
            return publish_lstm(document or self.document, bundle or self.bundle, Path(directory))

    def command(self, *args):
        output = StringIO()
        with redirect_stdout(output), patch("agentweather.training.lstm_pipeline.fit_lstm", side_effect=self.cached_fit):
            code = main([*args, "--lookback-hours", "4", "--hidden-size", "4", "--epochs", "2",
                         "--batch-size", "32", "--min-training-rows", "2",
                         "--env-file", "nonexistent.env", "--json"])
        return code, json.loads(output.getvalue())

    def test_fitted_origins_and_context_use_only_the_common_purged_training_window(self):
        split = chronological_split(self.targets)
        self.assertEqual(self.document["split"], split)
        self.assertEqual(split["counts"], {"train": 225, "validation": 63, "purged": 24,
                                          "forecast_only": 24, "matured": 312, "matured_unlabelled": 0})
        boundary = datetime.fromisoformat(split["validation_start"])
        excluded = set(split["validation_row_ids"] + split["purged_row_ids"] + split["forecast_only_row_ids"])
        train_ids = split["train_row_ids"]
        self.assertEqual(set(self.bundle.models), set(Metric))
        for metric, model in self.bundle.models.items():
            recorded = self.document["training"][metric.value]
            self.assertEqual(recorded["eligible_label_count"], 225)
            self.assertEqual(model.training_count, 222)
            self.assertEqual(recorded["training_row_ids"], train_ids[3:])
            self.assertFalse(excluded.intersection(model.training_row_ids))
            self.assertEqual(model.preprocessing["excluded_training_row_ids"]["sequence_history_unavailable"], train_ids[:3])
            self.assertEqual(model.preprocessing["training_context_hour_count"], 225)
            self.assertEqual(model.preprocessing["training_context_hours"], [row.hour.isoformat() for row in self.features.rows[:225]])
            self.assertLess(datetime.fromisoformat(model.preprocessing["model_available_at"]), boundary)
            self.assertEqual(len(model.preprocessing["training_loss_trace"]), FAST_CONFIG.epochs)
            self.assertIn("no validation", model.preprocessing["validation_tuning"])
            for row in self.targets.rows:
                if row.row_id in set(model.training_row_ids):
                    self.assertLess(row.valid_at, boundary)
                    self.assertLess(row.target_quality[metric].provenance.received_at, boundary)

    def test_all_eight_outputs_have_deep_identity_and_identical_baseline_pair_ids(self):
        evaluation = self.document["evaluation"]
        self.assertEqual((self.document["family"], evaluation["model"]), ("deep_lstm", "deep_lstm"))
        self.assertTrue(self.document["synthetic"])
        self.assertTrue(self.document["readiness"]["all_outputs_trained"])
        self.assertTrue(self.document["readiness"]["all_outputs_scored"])
        self.assertFalse(self.document["readiness"]["promotion_performed"])
        self.assertFalse(self.document["readiness"]["real_performance_measured"])
        self.assertIn("uncalibrated", evaluation["policy"]["rain_probability"])
        for item in evaluation["metrics"].values():
            self.assertEqual((item["n_pairs"], item["matched_baseline"]["n_pairs"]), (63, 63))
            self.assertEqual(item["full_validation"]["pair_row_ids"], item["matched_baseline"]["pair_row_ids"])

    def test_pipeline_passes_unchanged_common_rows_and_strict_label_cutoff_to_fit(self):
        calls = []
        def capture(metric, rows, **kwargs):
            calls.append((metric, list(rows), kwargs["history"], kwargs["training_cutoff"]))
            return self.cached_fit(metric, rows, **kwargs)
        self.build(fit=capture)
        self.assertEqual(len(calls), len(Metric))
        selected = set(self.document["split"]["train_row_ids"])
        expected = [row for row in self.targets.rows if row.row_id in selected]
        for _, rows, history, boundary in calls:
            self.assertEqual(rows, expected)
            self.assertEqual(history, self.features.rows)
            self.assertEqual(boundary.isoformat(), self.document["split"]["validation_start"])

    def test_future_feature_and_retrospective_observation_changes_cannot_affect_replay(self):
        origin = self.features.rows[270]
        original = self.bundle.predict([origin], history=self.features.rows)
        self.assertTrue(all(value[0] is not None for value in original.values()))
        history = deepcopy(self.features.rows)
        for index, row in enumerate(history):
            history[index] = row.model_copy(update={"observed": row.observed.model_copy(
                update={"temperature_c": 99.0, "precipitation_mm": 100.0})})
            if row.hour > origin.hour:
                for name in history[index].features:
                    history[index].features[name] = 1e6
        self.assertEqual(original, self.bundle.predict([history[270]], history=history))

    def test_missing_sequence_hour_leaves_each_output_unavailable(self):
        origin = self.features.rows[270]
        history = [row for row in self.features.rows if row.hour != origin.hour - timedelta(hours=2)]
        predicted = self.bundle.predict([origin], history=history)
        self.assertTrue(all(value == [None] for value in predicted.values()))

    def test_bundle_schema_city_and_missing_speed_direction_are_enforced(self):
        row = self.features.rows[-1]
        for changed in ({}, row.model_copy(update={"city": "Lahore"}),
                        row.model_copy(update={"features": {**row.features, "future_label": 0.0}})):
            with self.assertRaises(TrainingError) as failure:
                self.bundle.predict([changed], history=self.features.rows)
            self.assertEqual(failure.exception.code, "invalid_lstm_history")
        bundle = deepcopy(self.bundle)
        bundle.models.pop(Metric.WIND_SPEED)
        predicted = bundle.predict(self.features.rows[-2:], history=self.features.rows)
        self.assertEqual(predicted[Metric.WIND_SPEED.value], [None, None])
        self.assertEqual(predicted[Metric.WIND_DIRECTION.value], [None, None])

    def test_validation_adapter_uses_exact_feature_origins_and_rejects_unknown_ones(self):
        selected = set(self.document["split"]["validation_row_ids"])
        rows = [row for row in self.targets.rows if row.row_id in selected][:2]
        model = self.bundle.models[Metric.TEMPERATURE]
        adapter = LSTMEvaluationAdapter(model, self.features.rows)
        lookup = {row.hour: row for row in self.features.rows}
        self.assertEqual(adapter.training_count, model.training_count)
        self.assertEqual(adapter.predict(rows), model.predict([lookup[row.feature_timestamp] for row in rows], history=self.features.rows))
        unknown = rows[0].model_copy(update={"feature_timestamp": rows[0].feature_timestamp + timedelta(days=100)})
        with self.assertRaises(TrainingError) as failure:
            adapter.predict([unknown])
        self.assertEqual(failure.exception.code, "invalid_lstm_history")

    def test_fit_failure_leaves_output_unavailable_with_no_fallback(self):
        def fail_temperature(metric, rows, **kwargs):
            if metric == Metric.TEMPERATURE:
                raise TrainingError("lstm_fit_failed", "simulated optimizer failure")
            return self.cached_fit(metric, rows, **kwargs)
        document, bundle = self.build(fit=fail_temperature)
        item = document["training"][Metric.TEMPERATURE.value]
        self.assertEqual((item["status"], item["training_count"], item["unavailable_reason"]),
                         ("unavailable", 0, "lstm_fit_failed"))
        self.assertNotIn(Metric.TEMPERATURE, bundle.models)
        self.assertEqual(bundle.predict(self.features.rows[-1:], history=self.features.rows)[Metric.TEMPERATURE.value], [None])
        self.assertEqual(document["evaluation"]["metrics"][Metric.TEMPERATURE.value]["model_status"], "unavailable")

    def test_missing_output_labels_are_not_imputed_and_other_outputs_remain_trainable(self):
        features = self.features.model_copy(deep=True)
        for index, row in enumerate(features.rows):
            observed = row.observed.model_copy(update={"uv_index": None,
                "sources": {metric: source for metric, source in row.observed.sources.items() if metric != Metric.UV}})
            row.observation_quality[Metric.UV] = ValueQuality(status="missing", reason="sensor_unavailable")
            features.rows[index] = row.model_copy(update={"observed": observed})
        document, bundle = self.build(features=features, targets=build_targets(features))
        self.assertNotIn(Metric.UV, bundle.models)
        self.assertEqual(document["training"][Metric.UV.value]["eligible_label_count"], 0)
        self.assertEqual(document["training"][Metric.TEMPERATURE.value]["training_count"], 222)
        self.assertEqual(bundle.predict(features.rows[-1:], history=features.rows)[Metric.UV.value], [None])

    def test_short_history_records_diagnostics_without_fitting_models(self):
        features = self.features.model_copy(update={"rows": self.features.rows[:48], "as_of": self.features.rows[47].hour})
        with patch("agentweather.training.lstm_pipeline.fit_lstm") as fitter:
            document, bundle = build_lstm_training(features, build_targets(features), settings=self.settings,
                                                   mode="fixtures", config=FAST_CONFIG)
            fitter.assert_not_called()
        self.assertEqual(bundle.models, {})
        self.assertFalse(document["readiness"]["all_outputs_trained"])
        self.assertTrue(all(value == [None] for value in bundle.predict(features.rows[-1:], history=features.rows).values()))

    def test_mirrored_future_feature_injection_is_rejected_before_fitting(self):
        features = self.features.model_copy(deep=True)
        for row in features.rows:
            row.features["future_temperature_target"] = 99.0
        with patch("agentweather.training.lstm_pipeline.fit_lstm") as fitter:
            with self.assertRaises(TrainingError) as failure:
                build_lstm_training(features, build_targets(features), settings=self.settings, mode="fixtures", config=FAST_CONFIG)
            fitter.assert_not_called()
        self.assertEqual(failure.exception.code, "invalid_feature_lineage")

    def test_artifact_roundtrip_reuses_content_and_reconstructs_identical_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact, created = self.publish(directory)
            repeated, created_again = self.publish(directory)
            loaded = load_lstm(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
            rows = self.features.rows[-2:]
            self.assertEqual(loaded.predict(rows, history=self.features.rows), self.bundle.predict(rows, history=self.features.rows))
            self.assertEqual(artifact, repeated)
            self.assertTrue(created)
            self.assertFalse(created_again)
            manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["files"]["model.joblib"], self.document["model_sha256"])

    def test_rehashed_evaluation_copy_and_model_tampering_cannot_be_loaded_or_reused(self):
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
                        load_lstm(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
                    loader.assert_not_called()
                self.assertEqual(failure.exception.code, "artifact_conflict")
                with self.assertRaises(TrainingError) as failure:
                    self.publish(directory)
                self.assertEqual(failure.exception.code, "artifact_conflict")
                self.assertEqual(target.read_bytes(), payload)

    def test_loader_requires_explicit_trust_matching_context_family_and_runtime_first(self):
        with patch("agentweather.training.artifacts._read_verified") as reader:
            with self.assertRaises(TrainingError) as failure:
                load_lstm(Path("missing"), expected_city="Karachi", expected_mode="fixtures")
            reader.assert_not_called()
            self.assertEqual(failure.exception.code, "untrusted_model")
        with tempfile.TemporaryDirectory() as directory:
            artifact, _ = self.publish(directory)
            with patch("joblib.load") as loader:
                for city, mode in (("Lahore", "fixtures"), ("Karachi", "live")):
                    with self.assertRaises(TrainingError) as failure:
                        load_lstm(artifact, expected_city=city, expected_mode=mode, trusted=True)
                    self.assertEqual(failure.exception.code, "artifact_context_mismatch")
                changed = {**self.document["dependencies"], "torch": "0.0.0"}
                with patch("agentweather.training.lstm_pipeline.lstm_versions", return_value=changed):
                    with self.assertRaises(TrainingError) as failure:
                        load_lstm(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
                self.assertEqual(failure.exception.code, "dependency_version_mismatch")
                changed_family = {**self.document, "family": "classical_random_forest"}
                with patch("agentweather.training.artifacts._read_verified", return_value=(changed_family, b"ignored")):
                    with self.assertRaises(TrainingError) as failure:
                        load_lstm(artifact, expected_city="Karachi", expected_mode="fixtures", trusted=True)
                self.assertEqual(failure.exception.code, "artifact_family_mismatch")
                loader.assert_not_called()

    def test_renderer_failure_publishes_nothing_and_changed_weights_are_refused(self):
        def fail_report(document, directory):
            (directory / "report.html").write_text("unfinished", encoding="utf-8")
            raise OSError("simulated renderer failure")
        with tempfile.TemporaryDirectory() as directory:
            with patch("agentweather.training.lstm_report.render_lstm_report", side_effect=fail_report):
                with self.assertRaises(OSError):
                    publish_lstm(self.document, self.bundle, Path(directory))
            self.assertEqual(list((Path(directory) / "fixtures").iterdir()), [])
            _, created = self.publish(directory)
            self.assertTrue(created)
        bundle = deepcopy(self.bundle)
        bundle.models[Metric.TEMPERATURE].weights["head.bias"][0] += 1
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TrainingError) as failure:
                publish_lstm(self.document, bundle, Path(directory))
            self.assertEqual(failure.exception.code, "invalid_artifact")
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_saved_estimator_training_metadata_must_match_evaluated_document(self):
        bundle = deepcopy(self.bundle)
        bundle.models[Metric.TEMPERATURE].training_row_ids = ["wrong-training-origin"]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TrainingError) as failure:
                publish_lstm(self.document, bundle, Path(directory))
            self.assertEqual(failure.exception.code, "invalid_artifact")
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_file_cli_requires_linked_snapshots_and_explicit_fixture_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            feature, target = Path(directory) / "features.json", Path(directory) / "targets.json"
            feature.write_text(canonical_json(self.features.model_dump(mode="json")), encoding="utf-8")
            target.write_text(canonical_json(self.targets.model_dump(mode="json")), encoding="utf-8")
            code, result = self.command("train-lstm", "--target-file", str(target))
            self.assertEqual((code, result["error_code"]), (2, "invalid_input"))
            code, result = self.command("train-lstm", "--target-file", str(target), "--feature-file", str(feature))
            self.assertEqual((code, result["error_code"]), (2, "invalid_dataset"))
            with patch("agentweather.training.lstm_report.render_lstm_report", side_effect=quick_report):
                code, result = self.command("train-lstm", "--mode", "fixtures", "--target-file", str(target),
                                            "--feature-file", str(feature), "--output-dir", str(Path(directory) / "models"))
            self.assertEqual((code, result["status"], result["backend"]), (0, "demo", "snapshot_files"))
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
            with patch("agentweather.training.lstm_report.render_lstm_report", side_effect=quick_report):
                code, result = self.command("train-lstm", "--mode", "fixtures", "--backend", "local",
                                            "--database", str(database), "--dataset-id", self.targets.dataset_id,
                                            "--output-dir", str(Path(directory) / "models"))
            self.assertEqual((code, result["backend"], result["training_id"]), (0, "local", self.document["training_id"]))
            self.assertFalse(result["external_connections_tested"])
            self.assertEqual(set(result["training_counts"].values()), {222})

    def test_demo_cli_forces_synthetic_mode_and_reuses_immutable_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("agentweather.training.lstm_report.render_lstm_report", side_effect=quick_report):
                code, first = self.command("train-lstm-demo", "--output-dir", directory)
                second_code, second = self.command("train-lstm-demo", "--output-dir", directory)
            self.assertEqual((code, first["status"], first["mode"], first["backend"]),
                             (0, "demo", "fixtures", "synthetic_generator"))
            self.assertTrue(first["synthetic"])
            self.assertFalse(first["external_connections_tested"])
            self.assertTrue(first["artifact_created"])
            self.assertEqual(second_code, 0)
            self.assertFalse(second["artifact_created"])
            self.assertEqual(first["training_id"], second["training_id"])

    def test_invalid_split_config_or_service_leaves_no_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            code, result = self.command("train-lstm-demo", "--validation-fraction", "nan", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (2, "invalid_split"))
            self.assertEqual(list(Path(directory).iterdir()), [])
            code, result = self.command("train-lstm", "--dataset-id", "unknown", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (1, "missing_credentials"))
            code, result = self.command("train-lstm", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (2, "invalid_input"))
            self.assertEqual(list(Path(directory).iterdir()), [])
        for changes in ({"lookback_hours": True}, {"lookback_hours": 169}, {"num_layers": 4}, {"epochs": 0},
                        {"learning_rate": float("nan")}, {"gradient_clip": float("inf")}):
            with self.subTest(changes=changes), self.assertRaises(TrainingError) as failure:
                LSTMConfig(**changes)
            self.assertEqual(failure.exception.code, "invalid_config")

    def test_missing_torch_cli_returns_actionable_failure_without_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("agentweather.training.lstm_pipeline.lstm_versions",
                       side_effect=TrainingError("missing_lstm_dependency", "Install CPU PyTorch and the training extra.")):
                code, result = self.command("train-lstm-demo", "--output-dir", directory)
            self.assertEqual((code, result["error_code"]), (1, "missing_lstm_dependency"))
            self.assertIn("CPU PyTorch", result["error"])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_four_service_secrets_are_removed_from_metadata_and_saved_ledgers(self):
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

    def test_real_report_escapes_metadata_embeds_figure_and_is_deterministic(self):
        document = deepcopy(self.document)
        document["city"] = "Karachi <script>city</script>"
        document["warnings"].append("<script>unsafe warning</script>")
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertEqual(render_lstm_report(document, folder), ["report.html", "model_vs_baseline.png"])
            html, png = (folder / "report.html").read_bytes(), (folder / "model_vs_baseline.png").read_bytes()
            content = html.decode("utf-8")
            self.assertIn("Module 9", content)
            self.assertIn("Synthetic observations and scores", content)
            self.assertIn("&lt;script&gt;city&lt;/script&gt;", content)
            self.assertIn("&lt;script&gt;unsafe warning&lt;/script&gt;", content)
            self.assertNotIn("<script>", content)
            self.assertIn("data:image/png;base64,", content)
            self.assertIn("uncalibrated sigmoid probability", content)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            render_lstm_report(document, folder)
            self.assertEqual((folder / "report.html").read_bytes(), html)
            self.assertEqual((folder / "model_vs_baseline.png").read_bytes(), png)


if __name__ == "__main__":
    unittest.main()
