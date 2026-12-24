"""Model-registry integrity and SDK contracts without model loading or network."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from threading import Barrier, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agentweather.config import Settings
from agentweather.metrics import Metric
from agentweather.registry.backend import (ARTIFACT_FILES, RegistryError, champion_name, champion_snapshot,
                                          scope, validate_reference, validate_snapshot, verified_artifact)
from agentweather.registry.hopsworks import HopsworksRegistry
from agentweather.registry.local import LocalRegistry
from agentweather.storage.schema import canonical_json, digest
from agentweather.training.artifacts import FILES


def artifact(root, *, city="Karachi", mode="fixtures", family="classical_random_forest", variant=0, evaluation=None):
    """Opaque model bytes prove registry verification never deserializes them."""
    model = f"opaque model {variant}".encode("utf-8")
    document = {"schema_version": 1, "city": city, "mode": mode, "synthetic": mode == "fixtures",
                "family": family, "horizon_hours": 24, "fitted_outputs": [Metric.TEMPERATURE.value],
                "model_sha256": sha256(model).hexdigest(), "split": {"train": 12, "validation": 3},
                "baseline": {"kind": "persistence"}, "evaluation": evaluation or {"score": variant}, "config": {"variant": variant}}
    document["training_id"] = digest(document)
    directory = Path(root) / document["training_id"]
    directory.mkdir()
    for name in ("training", "baseline", "split", "evaluation"):
        (directory / f"{name}.json").write_text(canonical_json(document if name == "training" else document[name]) + "\n", encoding="utf-8")
    (directory / "model.joblib").write_bytes(model)
    (directory / "report.html").write_bytes(b"<html>verified report</html>")
    (directory / "model_vs_baseline.png").write_bytes(b"verified report image")
    manifest = {"schema_version": 1, "training_id": document["training_id"],
                "files": {name: sha256((directory / name).read_bytes()).hexdigest() for name in sorted(FILES)}}
    (directory / "manifest.json").write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return document, directory


def manifest(reference=None, *, city="Karachi", mode="fixtures", variant=0):
    return {"city": city, "mode": mode, "comparison_id": f"comparison-{variant}",
            "outputs": {Metric.TEMPERATURE.value: {"reference": reference, "decision": "selected",
                        "promoted": reference is not None, "comparison": {"n_pairs": 3}}}}


class RegistryAssertions:
    def expect_code(self, code, callable, *args, **kwargs):
        with self.assertRaises(RegistryError) as failure:
            callable(*args, **kwargs)
        self.assertEqual(failure.exception.code, code)
        self.assertNotIn("private-test-key", str(failure.exception))
        return failure.exception


class LocalRegistryTests(RegistryAssertions, unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.document, self.artifact = artifact(self.root)
        self.database = self.root / "registry.sqlite"
        self.registry = LocalRegistry(self.database)
        self.addCleanup(self.registry.close)

    def register(self):
        return self.registry.register(self.document, self.artifact)

    def test_verified_bytes_round_trip_repeat_and_survive_connection_restart(self):
        reference = self.register()
        self.assertEqual(reference, self.register())
        exported = self.registry.get_artifact(reference, self.root / "export")
        self.assertEqual(self.registry.get_artifact(reference, self.root / "export"), exported)
        self.assertEqual(set(path.name for path in exported.iterdir()), ARTIFACT_FILES)
        for filename in ARTIFACT_FILES:
            self.assertEqual((exported / filename).read_bytes(), (self.artifact / filename).read_bytes())
        self.registry.close()
        reopened = LocalRegistry(self.database)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.get_artifact(reference, self.root / "export2").name, self.document["training_id"])
        self.assertTrue(reopened.atomic_cas)
        self.assertEqual(reopened.coordination_mode, "sqlite_transaction")

    def test_register_and_export_exclude_unverified_extra_files(self):
        (self.artifact / ".env").write_text("private-test-key", encoding="utf-8")
        reference = self.register()
        exported = self.registry.get_artifact(reference, self.root / "export")
        self.assertFalse((exported / ".env").exists())
        self.assertEqual(set(name for (name,) in self.registry._db.execute("SELECT filename FROM registry_files")), ARTIFACT_FILES)

    def test_registered_family_city_and_fixture_live_names_are_isolated(self):
        references = [self.register()]
        for context in ({"city": "Lahore"}, {"mode": "live"}, {"family": "statistical_sarimax"}, {"family": "deep_lstm"}):
            document, directory = artifact(self.root, **context)
            references.append(self.registry.register(document, directory))
        self.assertEqual(len({reference["model_name"] for reference in references}), len(references))
        self.assertNotEqual(champion_name("Karachi", "fixtures"), champion_name("Karachi", "live"))
        self.assertNotEqual(champion_name("Karachi", "fixtures"), champion_name("Lahore", "fixtures"))

    def test_registration_rejects_changed_model_and_does_not_load_it(self):
        (self.artifact / "model.joblib").write_bytes(b"changed")
        self.expect_code("invalid_artifact", self.register)
        self.assertEqual(self.registry._db.execute("SELECT COUNT(*) FROM registry_models").fetchone()[0], 0)

    def test_registration_rejects_rehashed_but_inconsistent_evaluation(self):
        (self.artifact / "evaluation.json").write_bytes(b"{}")
        path = self.artifact / "manifest.json"
        content = json.loads(path.read_text(encoding="utf-8"))
        content["files"]["evaluation.json"] = sha256(b"{}").hexdigest()
        path.write_text(canonical_json(content), encoding="utf-8")
        self.expect_code("invalid_artifact", self.register)

    def test_corrupt_registry_blob_is_not_exported_or_replaced_on_register(self):
        reference = self.register()
        self.registry._db.execute("UPDATE registry_files SET contents=? WHERE filename='model.joblib'", (b"changed",))
        self.expect_code("registry_corrupt", self.registry.get_artifact, reference, self.root / "export")
        self.expect_code("registry_corrupt", self.register)
        self.assertFalse((self.root / "export").exists())
        self.assertEqual(self.registry._db.execute("SELECT contents FROM registry_files WHERE filename='model.joblib'").fetchone()[0], b"changed")

    def test_corrupt_or_incomplete_metadata_is_rejected(self):
        reference = self.register()
        self.registry._db.execute("UPDATE registry_models SET document_json='{}'")
        self.expect_code("registry_corrupt", self.registry.get_artifact, reference, self.root / "export")

    def test_stored_reference_rejects_float_and_boolean_versions(self):
        reference = self.register()
        for value in (True, 1.0):
            altered = {**reference, "version": value}
            self.registry._db.execute("UPDATE registry_models SET reference_json=?", (canonical_json(altered),))
            self.expect_code("registry_corrupt", self.registry.get_artifact, reference, self.root / "export")

    def test_deleted_file_is_detected_and_not_reconstructed_from_other_files(self):
        reference = self.register()
        self.registry._db.execute("DELETE FROM registry_files WHERE filename='report.html'")
        self.expect_code("registry_corrupt", self.registry.get_artifact, reference, self.root / "export")

    def test_existing_export_is_verified_and_never_overwritten_after_corruption(self):
        reference = self.register()
        exported = self.registry.get_artifact(reference, self.root / "export")
        (exported / "model.joblib").write_bytes(b"user content")
        self.expect_code("invalid_artifact", self.registry.get_artifact, reference, self.root / "export")
        self.assertEqual((exported / "model.joblib").read_bytes(), b"user content")

    def test_export_filesystem_failure_is_safe(self):
        reference = self.register()
        target = self.root / "not-a-directory"
        target.write_text("private-test-key", encoding="utf-8")
        self.expect_code("registry_export_failed", self.registry.get_artifact, reference, target)

    def test_wrong_backend_invalid_version_and_unregistered_reference_are_rejected(self):
        reference = self.register()
        for changes in ({"backend": "hopsworks"}, {"version": True}, {"version": 1.0}, {"model_name": "other"}, {"extra": "field"}):
            self.expect_code("invalid_reference", self.registry.get_artifact, {**reference, **changes}, self.root / "export")
        document, directory = artifact(self.root, variant=1)
        _, _, missing = verified_artifact(document, directory, backend="local")
        self.expect_code("model_not_registered", self.registry.get_artifact, missing, self.root / "export")

    def test_champion_initial_commit_repeat_stale_rejection_and_revision_chain(self):
        self.assertIsNone(self.registry.get_champion("Karachi", "fixtures"))
        reference = self.register()
        first = self.registry.commit_champion("Karachi", "fixtures", manifest(reference), 0)
        self.assertEqual(first["revision"], 1)
        self.assertIsNone(first["previous_hash"])
        self.assertEqual(self.registry.commit_champion("Karachi", "fixtures", manifest(reference), 0), first)
        self.expect_code("stale_revision", self.registry.commit_champion, "Karachi", "fixtures", manifest(reference, variant=1), 0)
        second = self.registry.commit_champion("Karachi", "fixtures", manifest(reference, variant=1), 1)
        self.assertEqual((second["revision"], second["previous_hash"]), (2, first["snapshot_hash"]))
        self.assertEqual(self.registry.get_champion("Karachi", "fixtures"), second)
        self.assertIsNone(self.registry.get_champion("Karachi", "live"))

    def test_champion_can_record_baseline_fallback_without_a_model_reference(self):
        snapshot = self.registry.commit_champion("Karachi", "fixtures", manifest(), 0)
        self.assertIsNone(snapshot["manifest"]["outputs"][Metric.TEMPERATURE.value]["reference"])

    def test_champion_rejects_unregistered_foreign_scope_and_nonfinite_metadata(self):
        _, _, missing = verified_artifact(self.document, self.artifact, backend="local")
        self.expect_code("model_not_registered", self.registry.commit_champion, "Karachi", "fixtures", manifest(missing), 0)
        reference = self.register()
        self.expect_code("invalid_reference", self.registry.commit_champion, "Karachi", "live", manifest(reference, mode="live"), 0)
        self.expect_code("invalid_reference", self.registry.commit_champion, "Lahore", "fixtures", manifest(reference, city="Lahore"), 0)
        malformed = manifest(reference)
        malformed["outputs"][Metric.TEMPERATURE.value]["comparison"]["mae"] = float("nan")
        self.expect_code("invalid_champion", self.registry.commit_champion, "Karachi", "fixtures", malformed, 0)

    def test_champion_references_are_reverified_during_reads(self):
        reference = self.register()
        self.registry.commit_champion("Karachi", "fixtures", manifest(reference), 0)
        self.registry._db.execute("UPDATE registry_files SET contents=? WHERE filename='model.joblib'", (b"changed",))
        self.expect_code("registry_corrupt", self.registry.get_champion, "Karachi", "fixtures")

    def test_missing_parent_and_rehashed_broken_chain_fail_closed(self):
        first = self.registry.commit_champion("Karachi", "fixtures", manifest(), 0)
        second = self.registry.commit_champion("Karachi", "fixtures", manifest(variant=1), 1)
        changed = deepcopy(second)
        changed["previous_hash"] = "f" * 64
        changed["snapshot_hash"] = digest({key: value for key, value in changed.items() if key != "snapshot_hash"})
        self.registry._db.execute("UPDATE registry_champions SET snapshot_json=? WHERE revision=2", (canonical_json(changed),))
        self.expect_code("registry_corrupt", self.registry.get_champion, "Karachi", "fixtures")
        self.registry._db.execute("UPDATE registry_champions SET snapshot_json=? WHERE revision=2", (canonical_json(second),))
        self.registry._db.execute("DELETE FROM registry_champions WHERE revision=?", (first["revision"],))
        self.expect_code("registry_corrupt", self.registry.get_champion, "Karachi", "fixtures")

    def test_two_writers_cannot_commit_different_manifests_at_the_same_revision(self):
        barrier = Barrier(2)
        outcomes = []
        def writer(variant):
            registry = LocalRegistry(self.database)
            try:
                barrier.wait(timeout=10)
                snapshot = registry.commit_champion("Karachi", "fixtures", manifest(variant=variant), 0)
                outcomes.append(("committed", snapshot["revision"]))
            except RegistryError as error:
                outcomes.append((error.code, None))
            finally:
                registry.close()
        threads = [Thread(target=writer, args=(variant,)) for variant in (1, 2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
            self.assertFalse(thread.is_alive())
        self.assertEqual(sorted(code for code, _ in outcomes), ["committed", "stale_revision"])
        self.assertEqual(self.registry.get_champion("Karachi", "fixtures")["revision"], 1)

    def test_legitimate_later_commit_does_not_invalidate_prior_revision_readback(self):
        database = self.database
        class InterleavingConnection:
            def __init__(self, connection):
                self.connection = connection
            def execute(self, statement, *args):
                result = self.connection.execute(statement, *args)
                if statement == "COMMIT":
                    challenger = LocalRegistry(database)
                    try:
                        challenger.commit_champion("Karachi", "fixtures", manifest(variant=2), 1)
                    finally:
                        challenger.close()
                return result
            def __getattr__(self, name):
                return getattr(self.connection, name)
        self.registry._db = InterleavingConnection(self.registry._db)
        committed = self.registry.commit_champion("Karachi", "fixtures", manifest(variant=1), 0)
        self.assertEqual(committed["revision"], 1)
        self.assertEqual(self.registry.get_champion("Karachi", "fixtures")["revision"], 2)

    def test_constructor_filesystem_errors_do_not_leak_paths_or_os_messages(self):
        invalid_parent = self.root / "private-test-key"
        invalid_parent.write_text("file", encoding="utf-8")
        self.expect_code("registry_connection_failed", LocalRegistry, invalid_parent / "registry.sqlite")

    def test_invalid_scope_and_revision_values_are_safe(self):
        for city, mode in ((None, "fixtures"), ("", "live"), ("Karachi", []), ("Karachi", "unknown")):
            self.expect_code("invalid_context", scope, city, mode)
        for revision in (-1, True, 1.0, "1"):
            self.expect_code("invalid_revision", self.registry.commit_champion, "Karachi", "fixtures", manifest(), revision)

    def test_snapshot_rejects_float_revision_schema_and_extra_keys_even_when_rehashed(self):
        original = champion_snapshot("Karachi", "fixtures", manifest(), revision=1, previous_hash=None)
        for changes in ({"revision": 1.0}, {"schema_version": True}, {"schema_version": 1.0}, {"extra": "field"}):
            changed = {**original, **changes}
            changed["snapshot_hash"] = digest({key: value for key, value in changed.items() if key != "snapshot_hash"})
            self.expect_code("registry_corrupt", validate_snapshot, changed, city="Karachi", mode="fixtures")

    def test_closed_registry_does_not_reopen_implicitly(self):
        self.registry.close()
        self.registry.close()
        self.expect_code("registry_closed", self.register)
        self.expect_code("registry_closed", self.registry.get_champion, "Karachi", "fixtures")


class FakeModel:
    def __init__(self, registry, *, name, version, metrics=None, description=None):
        self.registry, self.name, self.version = registry, name, version
        self.metrics, self.description = metrics, description
        self.payload = {}

    def save(self, *, model_path, await_registration, keep_original_files, upload_configuration):
        self.registry.save_calls.append({"name": self.name, "version": self.version, "model_path": model_path,
            "await_registration": await_registration, "keep_original_files": keep_original_files,
            "upload_configuration": upload_configuration})
        if self.registry.save_error:
            print("private-test-key SDK output")
            raise RuntimeError("private-test-key save error")
        self.payload = {path.name: path.read_bytes() for path in Path(model_path).iterdir()}
        self.registry.models[(self.name, self.version)] = self
        if self.registry.after_save:
            self.registry.after_save(self)
        return self

    def download(self, *, local_path):
        self.registry.download_calls.append((self.name, self.version, local_path))
        if self.registry.download_error:
            print("private-test-key SDK output")
            raise RuntimeError("private-test-key download error")
        directory = self.registry.root / f"{self.name}-{self.version}"
        directory.mkdir(exist_ok=True)
        for name, content in self.payload.items():
            (directory / name).write_bytes(content)
        return str(directory)


class FakeRegistry:
    def __init__(self, root):
        self.root = root
        self.models = {}
        self.save_calls, self.create_calls, self.download_calls = [], [], []
        self.get_calls, self.list_calls = [], []
        self.save_error = self.download_error = self.read_error = False
        self.list_override = None
        self.after_save = None
        self.python = SimpleNamespace(create_model=self.create_model)

    def create_model(self, *, name, version, metrics, description):
        self.create_calls.append({"name": name, "version": version, "metrics": metrics, "description": description})
        return FakeModel(self, name=name, version=version, metrics=metrics, description=description)

    def get_model(self, *, name, version):
        self.get_calls.append((name, version))
        if self.read_error:
            print("private-test-key SDK output")
            raise RuntimeError("private-test-key read error")
        return self.models.get((name, version))

    def get_models(self, *, name):
        self.list_calls.append(name)
        if self.read_error:
            print("private-test-key SDK output")
            raise RuntimeError("private-test-key list error")
        if self.list_override is not None:
            return self.list_override
        return [model for (model_name, _), model in self.models.items() if model_name == name]


class HopsworksRegistryTests(RegistryAssertions, unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.document, self.artifact = artifact(self.root)
        self.remote = FakeRegistry(self.root)
        self.sdk = SimpleNamespace(login=Mock(return_value=SimpleNamespace(get_model_registry=lambda: self.remote)), logout=Mock())
        importer = patch("agentweather.registry.hopsworks.import_module", return_value=self.sdk)
        self.import_mock = importer.start()
        self.addCleanup(importer.stop)
        self.settings = Settings(_env_file=None, hopsworks_api_key="private-test-key", hopsworks_project="karachi")
        self.registry = HopsworksRegistry(self.settings, serialized_writes=True)
        self.addCleanup(self.registry.close)

    def register(self):
        return self.registry.register(self.document, self.artifact)

    def test_supported_sdk_login_save_download_signatures_and_clean_staging(self):
        (self.artifact / ".env").write_text("private-test-key", encoding="utf-8")
        reference = self.register()
        self.sdk.login.assert_called_once_with(host=self.settings.hopsworks_host, project="karachi",
            api_key_value="private-test-key", engine="python", hostname_verification=True)
        self.assertEqual(len(self.remote.save_calls), 1)
        call = self.remote.save_calls[0]
        self.assertEqual(call["version"], 1)
        self.assertEqual(call["await_registration"], 60)
        self.assertIs(call["keep_original_files"], True)
        self.assertEqual(call["upload_configuration"], {"simultaneous_uploads": 1, "max_chunk_retries": 1})
        self.assertFalse(Path(call["model_path"]).exists())
        self.assertNotEqual(Path(call["model_path"]), self.artifact)
        self.assertEqual(set(self.remote.models[(reference["model_name"], 1)].payload), ARTIFACT_FILES)
        self.assertTrue(all(version == 1 for _, version in self.remote.get_calls))
        self.assertTrue(all(local_path is None for _, _, local_path in self.remote.download_calls))
        exported = self.registry.get_artifact(reference, self.root / "export")
        self.assertFalse((exported / ".env").exists())
        self.assertFalse(self.registry.atomic_cas)
        self.assertEqual(self.registry.coordination_mode, "external_single_writer")

    def test_cloud_model_metadata_exposes_full_scores_and_skips_undefined_values(self):
        evaluation = {"metrics": {"temperature_c": {"n_pairs": 3, "rmse": 0.0, "mae": 0.0, "r2": None,
                                                   "matched_baseline": {"model": {"rmse": 2.0}}}}}
        document, directory = artifact(self.root, evaluation=evaluation)
        self.registry.register(document, directory)
        self.assertEqual(self.remote.create_calls[0]["metrics"], {
            "validation_temperature_c_n_pairs": 3, "validation_temperature_c_rmse": 0.0,
            "validation_temperature_c_mae": 0.0})

    def test_registration_is_idempotent_with_verified_remote_readback(self):
        reference = self.register()
        self.assertEqual(reference, self.register())
        self.assertEqual(len(self.remote.save_calls), 1)
        exported = self.registry.get_artifact(reference, self.root / "export")
        for filename in ARTIFACT_FILES:
            self.assertEqual((exported / filename).read_bytes(), (self.artifact / filename).read_bytes())

    def test_all_cloud_writes_refuse_without_explicit_external_serialization(self):
        for value in (False, None, "true", 1):
            registry = HopsworksRegistry(self.settings, serialized_writes=value)
            self.addCleanup(registry.close)
            self.expect_code("single_writer_required", registry.register, self.document, self.artifact)
            self.expect_code("single_writer_required", registry.commit_champion, "Karachi", "fixtures", manifest(), 0)
            self.assertIsNone(registry.get_champion("Karachi", "fixtures"))
        self.assertEqual(self.remote.save_calls, [])
        self.assertEqual(self.remote.create_calls, [])

    def test_default_connection_can_read_registered_models_and_champions(self):
        reference = self.register()
        champion = self.registry.commit_champion("Karachi", "fixtures", manifest(reference), 0)
        reader = HopsworksRegistry(self.settings)
        self.addCleanup(reader.close)
        self.assertEqual(reader.get_champion("Karachi", "fixtures"), champion)
        self.assertEqual(reader.get_artifact(reference, self.root / "export").name, self.document["training_id"])

    def test_missing_credentials_fail_before_optional_import_or_login(self):
        self.import_mock.reset_mock()
        self.sdk.login.reset_mock()
        self.expect_code("missing_credentials", HopsworksRegistry, Settings(_env_file=None))
        self.import_mock.assert_not_called()
        self.sdk.login.assert_not_called()

    def test_dependency_and_login_failures_do_not_expose_sdk_messages(self):
        for error, code in ((ModuleNotFoundError("private-test-key"), "missing_dependency"),
                            (OSError("private-test-key"), "dependency_failure")):
            with patch("agentweather.registry.hopsworks.import_module", side_effect=error):
                self.expect_code(code, HopsworksRegistry, self.settings)
        def failure(**kwargs):
            print("private-test-key SDK output")
            raise RuntimeError("private-test-key login error")
        self.sdk.login.side_effect = failure
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            self.expect_code("registry_connection_failed", HopsworksRegistry, self.settings)
        self.assertEqual(output.getvalue() + errors.getvalue(), "")

    def test_save_read_and_download_errors_are_safe_and_sdk_output_is_suppressed(self):
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            self.remote.save_error = True
            self.expect_code("registry_write_failed", self.register)
            self.remote.save_error = False
            reference = self.register()
            self.remote.read_error = True
            self.expect_code("registry_read_failed", self.registry.get_artifact, reference, self.root / "export")
            self.remote.read_error = False
            self.remote.download_error = True
            self.expect_code("registry_download_failed", self.registry.get_artifact, reference, self.root / "export")
        self.assertEqual(output.getvalue() + errors.getvalue(), "")

    def test_corrupt_remote_model_and_readback_are_never_silently_accepted(self):
        self.remote.after_save = lambda model: model.payload.update({"model.joblib": b"changed"})
        self.expect_code("invalid_artifact", self.register)
        self.assertEqual(len(self.remote.save_calls), 1)
        self.expect_code("invalid_artifact", self.register)
        self.assertEqual(len(self.remote.save_calls), 1)

    def test_duplicate_versions_unexpected_versions_and_names_fail_closed(self):
        reference = self.register()
        remote_model = self.remote.models[(reference["model_name"], 1)]
        self.remote.list_override = [remote_model, remote_model]
        self.expect_code("registry_corrupt", self.registry.get_artifact, reference, self.root / "export")
        for version in (2, True, 1.0):
            self.remote.list_override = [SimpleNamespace(name=reference["model_name"], version=version)]
            self.expect_code("registry_corrupt", self.registry.get_artifact, reference, self.root / "export")
        self.remote.list_override = [SimpleNamespace(name="wrong", version=1)]
        self.expect_code("registry_corrupt", self.registry.get_artifact, reference, self.root / "export")

    def test_champion_versions_repeat_stale_and_parent_chain_use_explicit_revisions(self):
        reference = self.register()
        first = self.registry.commit_champion("Karachi", "fixtures", manifest(reference), 0)
        self.assertEqual(self.registry.commit_champion("Karachi", "fixtures", manifest(reference), 0), first)
        self.assertEqual(len(self.remote.save_calls), 2)
        self.expect_code("stale_revision", self.registry.commit_champion, "Karachi", "fixtures", manifest(reference, variant=1), 0)
        second = self.registry.commit_champion("Karachi", "fixtures", manifest(reference, variant=1), 1)
        self.assertEqual(second["revision"], 2)
        self.assertEqual(second["previous_hash"], first["snapshot_hash"])
        self.assertEqual(self.registry.get_champion("Karachi", "fixtures"), second)
        self.assertIsNone(self.registry.get_champion("Karachi", "live"))
        name = champion_name("Karachi", "fixtures")
        self.assertEqual([call["version"] for call in self.remote.save_calls if call["name"] == name], [1, 2])
        self.assertEqual(set(self.remote.models[(name, 2)].payload), {"champion.json"})

    def test_champion_rejects_unregistered_model_before_remote_save(self):
        _, _, missing = verified_artifact(self.document, self.artifact, backend="hopsworks")
        self.expect_code("model_not_registered", self.registry.commit_champion, "Karachi", "fixtures", manifest(missing), 0)
        self.assertEqual(self.remote.save_calls, [])

    def test_missing_champion_parent_rejects_history_instead_of_selecting_latest(self):
        self.registry.commit_champion("Karachi", "fixtures", manifest(), 0)
        self.registry.commit_champion("Karachi", "fixtures", manifest(variant=1), 1)
        del self.remote.models[(champion_name("Karachi", "fixtures"), 1)]
        self.expect_code("registry_corrupt", self.registry.get_champion, "Karachi", "fixtures")
        self.expect_code("registry_corrupt", self.registry.commit_champion, "Karachi", "fixtures", manifest(variant=2), 2)

    def test_duplicate_and_incomplete_champion_history_fail_closed(self):
        self.registry.commit_champion("Karachi", "fixtures", manifest(), 0)
        name = champion_name("Karachi", "fixtures")
        model = self.remote.models[(name, 1)]
        self.remote.list_override = [model, model]
        self.expect_code("registry_corrupt", self.registry.get_champion, "Karachi", "fixtures")
        self.remote.list_override = None
        model.payload["champion.json"] = b"{}"
        self.expect_code("registry_corrupt", self.registry.get_champion, "Karachi", "fixtures")

    def test_remote_champion_readback_mismatch_is_reported(self):
        def change(model):
            if "champion.json" in model.payload:
                original = json.loads(model.payload["champion.json"])
                changed = champion_snapshot("Karachi", "fixtures", manifest(variant=1), revision=1, previous_hash=None)
                self.assertNotEqual(original, changed)
                model.payload["champion.json"] = canonical_json(changed).encode("utf-8")
        self.remote.after_save = change
        self.expect_code("registry_readback_mismatch", self.registry.commit_champion, "Karachi", "fixtures", manifest(), 0)

    def test_close_is_idempotent_and_suppresses_logout_failure_details(self):
        self.registry.close()
        self.registry.close()
        self.sdk.logout.assert_called_once()
        self.expect_code("registry_closed", self.register)
        registry = HopsworksRegistry(self.settings)
        self.sdk.logout.side_effect = RuntimeError("private-test-key logout error")
        self.expect_code("registry_close_failed", registry.close)
        registry.close()


if __name__ == "__main__":
    unittest.main()
