"""Hopsworks 5.2.3 model registry with immutable versions and verified readback.

The SDK has no atomic compare-and-swap API. Cloud writes require the caller
to assert external single-writer coordination, such as workflow concurrency.
An expected revision and readback detect stale/incomplete updates; they do
not turn the SDK's client-side version check into an atomic remote lock.
"""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from importlib import import_module
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

from agentweather.config import Settings
from agentweather.metrics import Metric
from agentweather.registry.backend import (RegistryError, champion_name, champion_snapshot, manifest_references,
                                          materialize, revision_number, scope, validate_reference,
                                          validate_snapshot, verified_artifact)
from agentweather.storage.schema import StorageError, canonical_json, digest


def _validation_metrics(document):
    """Expose full validation scores in the registry UI, separate from selection."""
    scores = {}
    metrics = document["evaluation"].get("metrics", {})
    for metric in Metric:
        row = metrics.get(metric.value, {})
        for key in ("n_pairs", "rmse", "mae", "r2", "brier_score", "circular_rmse", "circular_mae"):
            value = row.get(key)
            if type(value) in (int, float) and isfinite(value):
                scores[f"validation_{metric.value}_{key}"] = value
    return scores


@contextmanager
def _staging(payload):
    """Upload only declared verified bytes, never arbitrary artifact extras."""
    directory = Path(mkdtemp(prefix="agentweather-registry-")).resolve()
    try:
        for filename, content in payload.items():
            (directory / filename).write_bytes(content)
        yield directory
    finally:
        # Remove only our fixed uploaded files inside this explicitly named
        # temporary directory. Unexpected SDK files are never recursively deleted.
        for filename in payload:
            target = directory / filename
            if target.resolve().is_relative_to(directory):
                target.unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()


class HopsworksRegistry:
    backend = "hopsworks"
    atomic_cas = False
    coordination_mode = "external_single_writer"

    def __init__(self, settings: Settings, *, serialized_writes=False):
        if settings.missing_credentials("hopsworks"):
            raise RegistryError("missing_credentials", "Configure HOPSWORKS_API_KEY and HOPSWORKS_PROJECT before using the model registry.")
        self._closed = False
        self._serialized_writes = serialized_writes is True
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self._sdk = import_module("hopsworks")
        except ModuleNotFoundError:
            raise RegistryError("missing_dependency", "Install the optional registry dependencies with pip install -e '.[hopsworks]'.") from None
        except Exception:
            raise RegistryError("dependency_failure", "The Hopsworks SDK could not be loaded. Check compatible native dependencies and host application control.") from None
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                project = self._sdk.login(
                    host=settings.hopsworks_host, project=settings.hopsworks_project,
                    api_key_value=settings.hopsworks_api_key.get_secret_value(),
                    engine="python", hostname_verification=True,
                )
                self._registry = project.get_model_registry()
        except Exception:
            raise RegistryError("registry_connection_failed", "Hopsworks model-registry login failed. Check the project, host, API key and account access.") from None

    def _check_open(self):
        if self._closed:
            raise RegistryError("registry_closed", "The model registry is closed.")

    def _require_writer(self):
        self._check_open()
        if not self._serialized_writes:
            raise RegistryError("single_writer_required", "Hopsworks writes require serialized_writes=True after configuring external single-writer coordination.")

    @staticmethod
    def _validate_model(model, name, version=None):
        if (model is None or getattr(model, "name", None) != name
                or type(getattr(model, "version", None)) is not int or model.version < 1
                or version is not None and model.version != version):
            raise RegistryError("registry_corrupt", "Remote registry metadata does not match its explicit model name and version.")
        return model

    def _models(self, name):
        self._check_open()
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                models = self._registry.get_models(name=name)
            if not isinstance(models, list):
                raise RegistryError("registry_corrupt", "Remote registry version history must be a complete model list.")
            for model in models:
                self._validate_model(model, name)
            if len({model.version for model in models}) != len(models):
                raise RegistryError("registry_corrupt", "Remote registry version history contains duplicate versions.")
            return sorted(models, key=lambda model: model.version)
        except RegistryError:
            raise
        except Exception:
            raise RegistryError("registry_read_failed", "Remote model-registry versions could not be read.") from None

    def _model(self, name, version):
        self._check_open()
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                model = self._registry.get_model(name=name, version=version)
            if model is None:
                raise RegistryError("model_not_registered", "The explicit model version is not registered.")
            return self._validate_model(model, name, version)
        except RegistryError:
            raise
        except Exception:
            raise RegistryError("registry_read_failed", "The explicit remote model version could not be read.") from None

    @staticmethod
    def _download(model):
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                path = model.download(local_path=None)
            if not isinstance(path, (str, Path)) or not Path(path).is_dir():
                raise ValueError
            return Path(path)
        except Exception:
            raise RegistryError("registry_download_failed", "The remote model artifact could not be downloaded to a verified local directory.") from None

    def _get(self, reference):
        reference = validate_reference(reference, backend=self.backend)
        models = self._models(reference["model_name"])
        if not models:
            raise RegistryError("model_not_registered", "The model reference is not registered in Hopsworks.")
        if len(models) != 1 or models[0].version != 1:
            raise RegistryError("registry_corrupt", "A content-addressed model must have exactly its immutable version 1.")
        model = self._model(reference["model_name"], reference["version"])
        document, payload, actual = verified_artifact(None, self._download(model), backend=self.backend)
        if actual != reference:
            raise RegistryError("registry_corrupt", "Remote model content differs from its immutable registered reference.")
        return document, payload

    def _save(self, name, version, payload, *, description, metrics=None):
        self._require_writer()
        try:
            with _staging(payload) as directory:
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    model = self._registry.python.create_model(
                        name=name, version=version, metrics=metrics or {}, description=description,
                    )
                    self._validate_model(model, name, version)
                    model.save(
                        model_path=str(directory), await_registration=60, keep_original_files=True,
                        upload_configuration={"simultaneous_uploads": 1, "max_chunk_retries": 1},
                    )
        except RegistryError:
            raise
        except Exception:
            raise RegistryError("registry_write_failed", "Remote model registration failed; reread registry state before retrying the serialized operation.") from None

    def register(self, document, artifact_dir):
        self._require_writer()
        document, payload, reference = verified_artifact(document, artifact_dir, backend=self.backend)
        models = self._models(reference["model_name"])
        if models:
            actual_document, actual_payload = self._get(reference)
            if actual_document != document or actual_payload != payload:
                raise RegistryError("artifact_conflict", "An existing registered artifact differs and was not overwritten.")
            return reference
        self._save(reference["model_name"], 1, payload, metrics=_validation_metrics(document),
                   description=f"AgentWeather {reference['family']} immutable {reference['mode']} artifact")
        actual_document, actual_payload = self._get(reference)
        if actual_document != document or actual_payload != payload:
            raise RegistryError("registry_readback_mismatch", "Registered model readback differs from the requested verified artifact.")
        return reference

    def get_artifact(self, reference, dest_dir):
        document, payload = self._get(reference)
        return materialize(document, payload, reference, dest_dir)

    def get_champion(self, city, mode):
        self._check_open()
        name = champion_name(city, mode)
        previous = None
        for listed in self._models(name):
            model = self._model(name, listed.version)
            try:
                snapshot = json.loads((self._download(model) / "champion.json").read_bytes())
                if not isinstance(snapshot, dict) or snapshot.get("revision") != model.version:
                    raise ValueError
                validate_snapshot(snapshot, city=city, mode=mode, previous=previous)
                for reference in manifest_references(snapshot["manifest"], city=city, mode=mode, backend=self.backend):
                    self._get(reference)
            except RegistryError:
                raise
            except (OSError, ValueError, TypeError, KeyError, StorageError):
                raise RegistryError("registry_corrupt", "Remote champion history is incomplete or inconsistent; no champion was selected.") from None
            previous = snapshot
        return previous

    def commit_champion(self, city, mode, manifest, expected_revision):
        self._require_writer()
        scope(city, mode)
        expected_revision = revision_number(expected_revision)
        references = manifest_references(manifest, city=city, mode=mode, backend=self.backend)
        current = self.get_champion(city, mode)
        if current and current["manifest_hash"] == digest(manifest):
            return current
        if (current["revision"] if current else 0) != expected_revision:
            raise RegistryError("stale_revision", "Champion state changed; reread and recompute the comparison before committing.")
        for reference in references:
            self._get(reference)
        snapshot = champion_snapshot(city, mode, manifest, revision=expected_revision + 1,
                                     previous_hash=current["snapshot_hash"] if current else None)
        self._save(champion_name(city, mode), snapshot["revision"],
                   {"champion.json": (canonical_json(snapshot) + "\n").encode("utf-8")},
                   description=f"AgentWeather {mode} immutable champion manifest revision {snapshot['revision']}")
        # This verification relies on the asserted external single writer; it
        # cannot establish a remote CAS guarantee against uncoordinated writers.
        if self.get_champion(city, mode) != snapshot:
            raise RegistryError("registry_readback_mismatch", "Committed remote champion readback differs from the requested snapshot.")
        return snapshot

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self._sdk.logout()
        except Exception:
            raise RegistryError("registry_close_failed", "The Hopsworks model-registry connection could not be closed cleanly.") from None
