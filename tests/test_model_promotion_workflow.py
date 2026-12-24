"""Three-family orchestration and conservative incumbent replay safety."""

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from agentweather.analytics.demo import demo_snapshots
from agentweather.analytics.evaluation import chronological_split, evaluate_baseline
from agentweather.cli import main
from agentweather.config import Settings
from agentweather.metrics import Metric
from agentweather.registry.backend import RegistryError
from agentweather.registry.local import LocalRegistry
from agentweather.registry.pipeline import build_model_promotion, incumbent_compatibility, rescore_incumbents
from agentweather.registry.report import selection_report
from agentweather.storage.schema import digest
from agentweather.training.artifacts import publish_classical
from agentweather.training.lstm_artifacts import publish_lstm
from agentweather.training.lstm_models import LSTMConfig
from agentweather.training.lstm_pipeline import build_lstm_training
from agentweather.training.models import ClassicalConfig, TrainingError
from agentweather.training.pipeline import build_classical_training
from agentweather.training.statistical_artifacts import publish_statistical
from agentweather.training.statistical_models import StatisticalConfig
from agentweather.training.statistical_pipeline import build_statistical_training


CLASSICAL = ClassicalConfig(n_estimators=4, max_depth=3, min_training_rows=2)
STATISTICAL = StatisticalConfig(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), trend="c", maxiter=100, min_training_rows=2)
LSTM = LSTMConfig(lookback_hours=4, hidden_size=4, epochs=2, batch_size=32, min_training_rows=2)
FAMILIES = ("classical_random_forest", "statistical_sarimax", "deep_lstm")


def quick_report(document, directory):
    for filename in ("report.html", "model_vs_baseline.png"):
        (directory / filename).write_text(document["training_id"], encoding="utf-8")


def incumbent_snapshot(reference):
    return {"manifest": {"city": "Karachi", "mode": "fixtures", "outputs": {
        metric.value: {"reference": reference if metric == Metric.TEMPERATURE else None,
                       "decision": "selected", "promoted": False, "comparison": {}}
        for metric in Metric}}}


class ModelPromotionWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings(_env_file=None)
        cls.features, cls.dataset = demo_snapshots(cls.settings)
        cls.trained = {
            "classical_random_forest": build_classical_training(cls.features, cls.dataset,
                settings=cls.settings, mode="fixtures", config=CLASSICAL),
            "statistical_sarimax": build_statistical_training(cls.features, cls.dataset,
                settings=cls.settings, mode="fixtures", config=STATISTICAL),
            "deep_lstm": build_lstm_training(cls.features, cls.dataset,
                settings=cls.settings, mode="fixtures", config=LSTM),
        }
        cls.split = chronological_split(cls.dataset)
        cls.baseline = evaluate_baseline(cls.features, cls.dataset, cls.split)

    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.registry = LocalRegistry(self.root / "registry.sqlite")
        self.addCleanup(self.registry.close)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for module in ("report.render_classical_report", "statistical_report.render_statistical_report", "lstm_report.render_lstm_report"):
            self.stack.enter_context(patch(f"agentweather.training.{module}", side_effect=quick_report))
        self.fit_mocks = {}
        for family, function in zip(FAMILIES, ("build_classical_training", "build_statistical_training", "build_lstm_training")):
            self.fit_mocks[family] = self.stack.enter_context(patch(
                f"agentweather.registry.pipeline.{function}", return_value=self.trained[family]))

    def build(self, **changes):
        arguments = {"settings": self.settings, "mode": "fixtures", "registry": self.registry,
                     "output_dir": self.root, "classical_config": CLASSICAL, "statistical_config": STATISTICAL,
                     "lstm_config": LSTM, "min_pairs": 24}
        arguments.update(changes)
        return build_model_promotion(self.features, self.dataset, **arguments)

    def expect_error(self, code, callable, *args, **kwargs):
        with self.assertRaises((RegistryError, TrainingError)) as failure:
            callable(*args, **kwargs)
        self.assertEqual(failure.exception.code, code)
        return failure.exception

    def register_family(self, family):
        document, bundle = self.trained[family]
        publish = {"classical_random_forest": publish_classical, "statistical_sarimax": publish_statistical, "deep_lstm": publish_lstm}[family]
        directory, _ = publish(document, bundle, self.root / family)
        reference = self.registry.register(document, directory)
        return reference, directory

    def test_three_real_fitted_families_publish_register_and_audit_same_cohort(self):
        result = self.build()
        self.assertEqual(set(item["family"] for item in result["candidates"]), set(FAMILIES))
        self.assertEqual(len(result["candidates"]), 3)
        self.assertTrue(result["synthetic"])
        self.assertEqual((result["city"], result["mode"]), ("Karachi", "fixtures"))
        self.assertEqual(result["registry_backend"], "local")
        self.assertTrue(result["atomic_cas"])
        self.assertEqual(result["coordination_mode"], "sqlite_transaction")
        self.assertEqual(set(result["selected_families"]), {metric.value for metric in Metric})
        for item in result["candidates"]:
            expected, _ = self.trained[item["family"]]
            self.assertEqual(item["training_id"], expected["training_id"])
            exported = self.registry.get_artifact(item["reference"], self.root / "export")
            self.assertEqual(sha256((exported / "model.joblib").read_bytes()).hexdigest(), expected["model_sha256"])
            self.assertEqual(json.loads((exported / "training.json").read_text(encoding="utf-8")), expected)
            fit = self.fit_mocks[item["family"]]
            self.assertEqual(fit.call_count, 1)
            self.assertEqual(fit.call_args.kwargs["mode"], "fixtures")
            self.assertEqual(fit.call_args.kwargs["validation_fraction"], .2)
        audit_path = Path(result["selection_file"])
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["promotion_id"], digest({key: value for key, value in audit.items() if key != "promotion_id"}))
        self.assertEqual(audit["champion_revision"], result["champion_revision"])
        self.assertEqual(audit["champion_changed"], result["champion_changed"])
        self.assertEqual(audit["split"], self.split)
        self.assertEqual(audit["baseline"], self.baseline)
        self.assertEqual(set(audit["candidate_evaluations"]), {item["training_id"] for item in result["candidates"]})
        stored = self.registry.get_champion("Karachi", "fixtures")
        self.assertEqual(audit["champion"], stored)
        checksums = json.loads((audit_path.parent / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in checksums["files"].items():
            self.assertEqual(sha256((audit_path.parent / name).read_bytes()).hexdigest(), expected)
        report = Path(result["report_file"]).read_text(encoding="utf-8")
        self.assertIn("Synthetic demonstration", report)
        self.assertIn("promotion.json", report)
        links = re.findall('href="([^"]+)"', report)
        self.assertEqual({(audit_path.parent / href).resolve() for href in links},
                         {audit_path, *(Path(candidate["artifact_dir"]) / "report.html" for candidate in result["candidates"])})
        self.assertTrue(all((audit_path.parent / href).is_file() for href in links))
        self.assertNotIn(str(self.root), report)
        self.assertIn("Circular RMSE", report)
        self.assertIn("Brier score", report)
        audit["city"] = "Karachi <script>unsafe</script>"
        self.assertNotIn("<script>", selection_report(audit))

    def test_demo_cli_selects_only_fixture_models_and_redacts_output_paths(self):
        secret = "demo-path-weather-key"
        output = StringIO()
        with patch.dict(os.environ, {"OPENWEATHER_API_KEY": secret}), redirect_stdout(output):
            code = main(["train-demo", "--json", "--env-file", str(self.root / "empty.env"),
                         "--registry-database", str(self.root / "registry.sqlite"),
                         "--output-dir", str(self.root / secret)])
        self.assertNotIn(secret, output.getvalue())
        summary = json.loads(output.getvalue())
        # The fast nonseasonal SARIMAX fit can leave an output unconverged.
        # Check the exit status against the actual fitted and scored outputs.
        complete = all(len(bundle.models) == len(Metric)
                       and all(row["n_pairs"] > 0 for row in doc["evaluation"]["metrics"].values())
                       for doc, bundle in self.trained.values())
        self.assertEqual((code, summary["status"]), (0, "demo") if complete else (1, "partial"))
        self.assertEqual(summary["source_backend"], "synthetic_generator")
        self.assertEqual(len(summary["candidates"]), 3)
        self.assertEqual((summary["mode"], summary["registry_backend"]), ("fixtures", "local"))
        self.assertFalse(summary["external_connections_tested"])
        self.assertIsNone(self.registry.get_champion("Karachi", "live"))
        self.assertIn("[REDACTED]", summary["report_file"])
        audit = next((self.root / secret / "promotion" / "fixtures").glob("*/promotion.json"))
        self.assertNotIn(secret, audit.read_text(encoding="utf-8"))

    def test_stale_champion_revision_returns_a_retryable_failure_without_an_audit(self):
        output = StringIO()
        with patch("agentweather.registry.pipeline.build_model_promotion",
                   side_effect=RegistryError("stale_revision", "Reread and compare again.")), redirect_stdout(output):
            code = main(["train-demo", "--json", "--env-file", str(self.root / "empty.env"),
                         "--registry-database", str(self.root / "registry.sqlite"), "--output-dir", str(self.root)])
        self.assertEqual((code, json.loads(output.getvalue())["error_code"]), (1, "stale_revision"))
        self.assertFalse((self.root / "promotion").exists())

    def test_identical_retry_reuses_models_and_does_not_advance_champion(self):
        first = self.build()
        second = self.build()
        self.assertEqual(second["champion_revision"], first["champion_revision"])
        self.assertFalse(second["champion_changed"])
        self.assertEqual([item["training_id"] for item in first["candidates"]], [item["training_id"] for item in second["candidates"]])
        self.assertTrue(all(not item["artifact_created"] for item in second["candidates"]))
        self.assertEqual(self.registry._db.execute("SELECT COUNT(*) FROM registry_models").fetchone()[0], 3)

    def test_insufficient_fixed_pairs_falls_back_and_does_not_invent_a_champion(self):
        result = self.build(min_pairs=100)
        self.assertEqual(set(result["selected_families"].values()), {"daily_persistence"})
        self.assertFalse(result["champion_changed"])
        self.assertEqual(result["champion_revision"], 0)
        self.assertIsNone(self.registry.get_champion("Karachi", "fixtures"))
        self.assertEqual(len(result["candidates"]), 3)
        self.assertIn("insufficient pairs", Path(result["report_file"]).read_text(encoding="utf-8"))

    def test_fixture_inputs_cannot_be_trained_or_promoted_as_live(self):
        self.expect_error("dataset_mode_mismatch", self.build, mode="live")
        self.assertTrue(all(fit.call_count == 0 for fit in self.fit_mocks.values()))
        self.assertEqual(self.registry._db.execute("SELECT COUNT(*) FROM registry_models").fetchone()[0], 0)

    def test_repeated_corrupt_artifact_is_rejected_before_another_champion_commit(self):
        first = self.build()
        model_path = Path(first["candidates"][0]["artifact_dir"]) / "model.joblib"
        model_path.write_bytes(b"changed")
        self.expect_error("artifact_conflict", self.build)
        self.assertEqual(model_path.read_bytes(), b"changed")
        snapshot = self.registry.get_champion("Karachi", "fixtures")
        self.assertEqual(snapshot["revision"] if snapshot else 0, first["champion_revision"])

    def test_registry_registration_failure_propagates_without_a_false_success(self):
        with patch.object(self.registry, "register", side_effect=RegistryError("registry_write_failed", "safe failure")):
            self.expect_error("registry_write_failed", self.build)
        self.assertIsNone(self.registry.get_champion("Karachi", "fixtures"))
        self.assertFalse((self.root / "promotion").exists())

    def test_older_source_hashes_are_compatible_when_fit_receipts_remain_provable(self):
        for family in FAMILIES:
            document = deepcopy(self.trained[family][0])
            document["source_feature_hash"] = "f" * 64
            document["source_target_hash"] = "e" * 64
            document["feature_run_id"] = "older-feature-run"
            document["dataset_id"] = "older-dataset"
            self.assertIsNone(incumbent_compatibility(document, self.features, self.dataset, self.split), family)

    def test_future_fit_boundary_is_unavailable_even_with_matching_model_contract(self):
        boundary = datetime.fromisoformat(self.split["validation_start"])
        for family in FAMILIES:
            document = deepcopy(self.trained[family][0])
            document["validation_start"] = (boundary + timedelta(hours=1)).isoformat()
            document["split"]["validation_start"] = document["validation_start"]
            self.assertEqual(incumbent_compatibility(document, self.features, self.dataset, self.split), "fit_crosses_validation_boundary")

    def test_future_model_availability_or_statistical_training_end_is_unavailable(self):
        for family, key in (("statistical_sarimax", "state_available_at"),
                            ("statistical_sarimax", "training_end"), ("deep_lstm", "model_available_at")):
            document = deepcopy(self.trained[family][0])
            metric = document["fitted_outputs"][0]
            document["training"][metric]["preprocessing"][key] = self.split["validation_start"]
            self.assertEqual(incumbent_compatibility(document, self.features, self.dataset, self.split), "fit_crosses_validation_boundary")

    def test_classical_missing_training_ids_cannot_prove_original_receipts(self):
        document = self.trained["classical_random_forest"][0]
        missing = document["training"][document["fitted_outputs"][0]]["training_row_ids"][0]
        shortened = self.dataset.model_copy(update={"rows": [row for row in self.dataset.rows if row.row_id != missing]})
        self.assertEqual(incumbent_compatibility(document, self.features, shortened, self.split), "fit_label_receipts_unavailable")

    def test_classical_future_label_receipt_cannot_enter_an_incumbent_comparison(self):
        document = self.trained["classical_random_forest"][0]
        metric = Metric(document["fitted_outputs"][0])
        row_id = document["training"][metric.value]["training_row_ids"][0]
        dataset = self.dataset.model_copy(deep=True)
        row = next(row for row in dataset.rows if row.row_id == row_id)
        provenance = row.target_quality[metric].provenance.model_copy(update={"received_at": datetime.fromisoformat(self.split["validation_start"])})
        row.target_quality[metric] = row.target_quality[metric].model_copy(update={"provenance": provenance})
        self.assertEqual(incumbent_compatibility(document, self.features, dataset, self.split), "fit_crosses_validation_boundary")

    def test_incumbent_fit_evidence_requires_unique_nonempty_permitted_ids(self):
        for change in ("duplicate", "outside", "empty"):
            document = deepcopy(self.trained["deep_lstm"][0])
            name = document["fitted_outputs"][0]
            training = document["training"][name]
            if change == "duplicate":
                training["training_row_ids"][1] = training["training_row_ids"][0]
            elif change == "outside":
                training["training_row_ids"][0] = "not-a-training-row"
            else:
                training["training_row_ids"] = []
                training["training_count"] = 0
            self.assertEqual(incumbent_compatibility(document, self.features, self.dataset, self.split), "invalid_fit_evidence")

    def test_each_registered_family_is_replayed_on_current_history_and_fixed_pairs(self):
        for family in FAMILIES:
            reference, _ = self.register_family(family)
            snapshot = incumbent_snapshot(reference)
            rescored = rescore_incumbents(snapshot, self.registry, self.features, self.dataset, self.split, self.baseline)
            self.assertEqual(rescored["unavailable"], {}, family)
            self.assertEqual(rescored["manifest"], snapshot["manifest"])
            self.assertEqual(set(rescored["evaluations"]), {reference["training_id"]})
            evaluation = rescored["evaluations"][reference["training_id"]]
            self.assertEqual(evaluation["model"], family)
            self.assertEqual(evaluation["metrics"], self.trained[family][0]["evaluation"]["metrics"])

    def test_version_or_model_load_failure_retains_unavailable_incumbent_reference(self):
        for code in ("dependency_version_mismatch", "model_load_failed"):
            reference, _ = self.register_family("classical_random_forest")
            snapshot = incumbent_snapshot(reference)
            with patch("agentweather.registry.pipeline.load_classical", side_effect=TrainingError(code, "safe unavailable")):
                rescored = rescore_incumbents(snapshot, self.registry, self.features, self.dataset, self.split, self.baseline)
            self.assertEqual(rescored["evaluations"], {})
            self.assertEqual(rescored["unavailable"], {reference["training_id"]: code})
            self.assertEqual(rescored["manifest"], snapshot["manifest"])

    def test_unprovable_incumbent_is_retained_and_not_deserialized(self):
        reference, _ = self.register_family("classical_random_forest")
        snapshot = incumbent_snapshot(reference)
        document = deepcopy(self.trained["classical_random_forest"][0])
        future = (datetime.fromisoformat(self.split["validation_start"]) + timedelta(hours=1)).isoformat()
        document["validation_start"] = future
        document["split"]["validation_start"] = future
        with patch("agentweather.registry.pipeline._read_verified", return_value=(document, b"opaque")), \
             patch("agentweather.registry.pipeline.load_classical") as loader:
            rescored = rescore_incumbents(snapshot, self.registry, self.features, self.dataset, self.split, self.baseline)
        loader.assert_not_called()
        self.assertEqual(rescored["evaluations"], {})
        self.assertEqual(rescored["unavailable"], {reference["training_id"]: "fit_crosses_validation_boundary"})
        self.assertEqual(rescored["manifest"], snapshot["manifest"])

    def test_registry_download_failure_retains_unavailable_incumbent_reference(self):
        reference, _ = self.register_family("deep_lstm")
        snapshot = incumbent_snapshot(reference)
        with patch.object(self.registry, "get_artifact", side_effect=RegistryError("registry_download_failed", "safe failure")):
            rescored = rescore_incumbents(snapshot, self.registry, self.features, self.dataset, self.split, self.baseline)
        self.assertEqual(rescored["evaluations"], {})
        self.assertEqual(rescored["unavailable"], {reference["training_id"]: "registry_download_failed"})
        self.assertEqual(rescored["manifest"], snapshot["manifest"])

    def test_no_champion_does_not_download_or_deserialize_any_model(self):
        with patch.object(self.registry, "get_artifact") as getter:
            self.assertIsNone(rescore_incumbents(None, self.registry, self.features, self.dataset, self.split, self.baseline))
        getter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
