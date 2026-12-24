"""Shared artifact integrity, references and champion snapshot contracts."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import mkdtemp
from typing import Protocol

from agentweather.metrics import Metric
from agentweather.storage.schema import StorageError, canonical_json, digest
from agentweather.training.artifacts import FILES, _read_verified
from agentweather.training.models import TrainingError

FAMILIES = {"classical_random_forest": "classical", "statistical_sarimax": "sarimax", "deep_lstm": "lstm"}
REFERENCE_FIELDS = {"backend", "model_name", "version", "training_id", "family", "city", "mode", "model_sha256", "artifact_manifest_hash"}
ARTIFACT_FILES = FILES | {"manifest.json"}


class RegistryError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class RegistryBackend(Protocol):
    def register(self, document: dict, artifact_dir: Path) -> dict: ...
    def get_artifact(self, reference: dict, dest_dir: Path) -> Path: ...
    def get_champion(self, city: str, mode: str) -> dict | None: ...
    def commit_champion(self, city: str, mode: str, manifest: dict, expected_revision: int) -> dict: ...
    def close(self) -> None: ...


def scope(city, mode):
    if not isinstance(city, str) or not city.strip() or not isinstance(mode, str) or mode not in {"live", "fixtures"}:
        raise RegistryError("invalid_context", "Registry operations require a city and explicit fixture/live mode.")
    return digest({"city": city, "mode": mode})


def model_name(city, mode, family, training_id):
    if not isinstance(family, str) or family not in FAMILIES or not isinstance(training_id, str) or not re.fullmatch(r"[0-9a-f]{64}", training_id):
        raise RegistryError("invalid_reference", "Registry models require a known family and content identity.")
    return f"aw_{scope(city, mode)[:10]}_{FAMILIES[family]}_{training_id[:24]}"


def champion_name(city, mode):
    return f"aw_{scope(city, mode)[:24]}_champion"


def validate_reference(reference, *, backend=None, city=None, mode=None):
    try:
        if not isinstance(reference, dict) or set(reference) != REFERENCE_FIELDS:
            raise ValueError
        if reference["backend"] not in {"local", "hopsworks"} or backend is not None and reference["backend"] != backend:
            raise ValueError
        if city is not None and reference["city"] != city or mode is not None and reference["mode"] != mode:
            raise ValueError
        if type(reference["version"]) is not int or reference["version"] != 1:
            raise ValueError
        if reference["model_name"] != model_name(reference["city"], reference["mode"], reference["family"], reference["training_id"]):
            raise ValueError
        if any(not isinstance(reference[key], str) or not re.fullmatch(r"[0-9a-f]{64}", reference[key])
               for key in ("model_sha256", "artifact_manifest_hash")):
            raise ValueError
        return json.loads(canonical_json(reference))
    except (KeyError, ValueError, TypeError, StorageError):
        raise RegistryError("invalid_reference", "Model references must match their backend, city/mode, family and exact content identity.") from None


def verified_artifact(document, artifact_dir, *, backend):
    """Read only declared files and recheck bytes without model deserialization."""
    try:
        directory = Path(artifact_dir)
        actual, _ = _read_verified(directory, expected_document=document)
        if (actual["schema_version"] != 1 or actual["horizon_hours"] != 24 or actual["family"] not in FAMILIES
                or actual["synthetic"] is not (actual["mode"] == "fixtures")
                or not isinstance(actual["fitted_outputs"], list)
                or len(set(actual["fitted_outputs"])) != len(actual["fitted_outputs"])
                or set(actual["fitted_outputs"]) - {metric.value for metric in Metric}):
            raise ValueError
        payload = {name: (directory / name).read_bytes() for name in ARTIFACT_FILES}
        manifest = json.loads(payload["manifest.json"])
        if set(manifest["files"]) != FILES or any(sha256(payload[name]).hexdigest() != expected for name, expected in manifest["files"].items()):
            raise ValueError
        reference = {"backend": backend, "model_name": model_name(actual["city"], actual["mode"], actual["family"], actual["training_id"]),
                     "version": 1, **{key: actual[key] for key in ("training_id", "family", "city", "mode", "model_sha256")},
                     "artifact_manifest_hash": digest(manifest)}
        return actual, payload, validate_reference(reference, backend=backend)
    except (OSError, ValueError, TypeError, KeyError, StorageError, TrainingError):
        raise RegistryError("invalid_artifact", "Register only a complete verified training artifact with matching metadata and checksums.") from None


def verify_payload(document, payload, reference):
    try:
        if set(payload) != ARTIFACT_FILES:
            raise ValueError
        manifest = json.loads(payload["manifest.json"])
        if (manifest["training_id"] != reference["training_id"] or digest(manifest) != reference["artifact_manifest_hash"]
                or set(manifest["files"]) != FILES
                or json.loads(payload["training.json"]) != document
                or any(sha256(payload[name]).hexdigest() != expected for name, expected in manifest["files"].items())
                or sha256(payload["model.joblib"]).hexdigest() != reference["model_sha256"]):
            raise ValueError
        for name in ("split", "baseline", "evaluation"):
            if json.loads(payload[f"{name}.json"]) != document[name]:
                raise ValueError
        if (document["training_id"] != digest({key: value for key, value in document.items() if key != "training_id"})
                or any(document[key] != reference[key] for key in ("training_id", "family", "city", "mode", "model_sha256"))):
            raise ValueError
    except (ValueError, TypeError, KeyError, StorageError):
        raise RegistryError("registry_corrupt", "Registered artifact bytes or metadata differ from their immutable reference.") from None


def _materialize(document, payload, reference, dest_dir):
    verify_payload(document, payload, reference)
    root = Path(dest_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / reference["training_id"]
    if not target.resolve().is_relative_to(root):
        raise RegistryError("invalid_artifact_path", "Registry export must remain inside its declared destination.")
    if target.exists():
        _, existing, expected = verified_artifact(document, target, backend=reference["backend"])
        if expected != reference or existing != payload:
            raise RegistryError("artifact_conflict", "An existing artifact export differs and was not overwritten.")
        return target
    staging = Path(mkdtemp(prefix=".registry-", dir=root))
    try:
        for name, content in payload.items():
            with (staging / name).open("xb") as output:
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
        verified_artifact(document, staging, backend=reference["backend"])
        if not staging.resolve().is_relative_to(root) or not target.resolve().is_relative_to(root):
            raise RegistryError("invalid_artifact_path", "Registry export must remain inside its declared destination.")
        try:
            os.rename(staging, target)
        except OSError:
            if not target.exists():
                raise
            _, existing, expected = verified_artifact(document, target, backend=reference["backend"])
            if expected != reference or existing != payload:
                raise RegistryError("artifact_conflict", "A concurrent export differs and was not overwritten.")
        return target
    finally:
        if staging.exists() and staging.resolve().is_relative_to(root) and staging.name.startswith(".registry-"):
            for name in ARTIFACT_FILES:
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()


def materialize(document, payload, reference, dest_dir):
    try:
        return _materialize(document, payload, reference, dest_dir)
    except (OSError, ValueError, TypeError):
        raise RegistryError("registry_export_failed", "The verified model could not be exported to its declared destination.") from None


def manifest_references(manifest, *, city, mode, backend):
    try:
        if (not isinstance(manifest, dict) or manifest.get("city") != city or manifest.get("mode") != mode
                or not isinstance(manifest.get("outputs"), dict)
                or set(manifest["outputs"]) - {metric.value for metric in Metric}):
            raise ValueError
        canonical_json(manifest)
        references = []
        for item in manifest["outputs"].values():
            if not isinstance(item, dict) or "reference" not in item:
                raise ValueError
            if item["reference"] is not None:
                references.append(validate_reference(item["reference"], city=city, mode=mode, backend=backend))
        return references
    except (ValueError, TypeError, KeyError, StorageError):
        raise RegistryError("invalid_champion", "Champion outputs require finite metadata and registered references in the same city/mode.") from None


def champion_snapshot(city, mode, manifest, *, revision, previous_hash):
    scope(city, mode)
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise RegistryError("invalid_revision", "Champion revisions are positive integers.")
    snapshot = {"schema_version": 1, "city": city, "mode": mode, "revision": revision,
                "previous_hash": previous_hash, "manifest": json.loads(canonical_json(manifest)), "manifest_hash": digest(manifest)}
    return {**snapshot, "snapshot_hash": digest(snapshot)}


def validate_snapshot(snapshot, *, city, mode, previous=None):
    try:
        if (not isinstance(snapshot, dict)
                or set(snapshot) != {"schema_version", "city", "mode", "revision", "previous_hash", "manifest", "manifest_hash", "snapshot_hash"}
                or type(snapshot["schema_version"]) is not int or snapshot["schema_version"] != 1
                or snapshot["city"] != city or snapshot["mode"] != mode
                or type(snapshot["revision"]) is not int
                or snapshot["revision"] != (previous["revision"] + 1 if previous else 1)
                or snapshot["previous_hash"] != (previous["snapshot_hash"] if previous else None)
                or snapshot["manifest_hash"] != digest(snapshot["manifest"])
                or snapshot["snapshot_hash"] != digest({key: value for key, value in snapshot.items() if key != "snapshot_hash"})):
            raise ValueError
        return snapshot
    except (ValueError, TypeError, KeyError, StorageError):
        raise RegistryError("registry_corrupt", "Champion revision history has invalid content or a broken parent chain.") from None


def revision_number(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RegistryError("invalid_revision", "Expected champion revision must be a nonnegative integer.")
    return value
