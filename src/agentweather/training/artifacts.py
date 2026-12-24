"""Immutable, checksummed classical artifacts and explicit trusted loading."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import mkdtemp

from agentweather.metrics import Metric
from agentweather.storage.schema import StorageError, canonical_json, digest
from agentweather.training.bundle import ClassicalBundle
from agentweather.training.models import TrainingError

FILES = {"training.json", "split.json", "baseline.json", "evaluation.json", "model.joblib",
         "report.html", "model_vs_baseline.png"}
METADATA_KEYS = ("schema_version", "family", "city", "mode", "synthetic", "timezone", "dataset_id",
                 "feature_run_id", "source_feature_hash", "source_target_hash", "horizon_hours", "as_of",
                 "dependencies", "config", "input_columns", "fitted_outputs", "validation_start", "rain_event_threshold_mm")


def bundle_bytes(bundle):
    try:
        import joblib
    except ImportError:
        raise TrainingError("missing_dependency", "Install classical dependencies with pip install -e '.[analytics]'.") from None
    output = BytesIO()
    joblib.dump(bundle, output, compress=3, protocol=5)
    return output.getvalue()


def _check_document(document):
    try:
        valid = (isinstance(document, dict) and document.get("mode") in {"fixtures", "live"}
                 and re.fullmatch(r"[0-9a-f]{64}", str(document.get("training_id", "")))
                 and document["training_id"] == digest({key: value for key, value in document.items() if key != "training_id"}))
    except (StorageError, ValueError, TypeError):
        valid = False
    if not valid:
        raise TrainingError("invalid_artifact", "Model artifact content must match its identity and explicit mode.")


def _check_bundle(bundle, document):
    try:
        if (not isinstance(bundle, ClassicalBundle) or document["family"] != "classical_random_forest"
                or bundle.metadata != {key: document[key] for key in METADATA_KEYS}):
            raise ValueError
        if list(bundle.input_columns) != document["input_columns"]:
            raise ValueError
        if [metric.value for metric in Metric if metric in bundle.models] != document["fitted_outputs"]:
            raise ValueError
        if set(bundle.models) - set(Metric):
            raise ValueError
        for metric, estimator in bundle.models.items():
            training = document["training"][metric.value]
            if (estimator.metric != metric or estimator.input_columns != bundle.input_columns
                    or estimator.training_count != training["training_count"]
                    or estimator.preprocessing != training["preprocessing"]):
                raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        raise TrainingError("invalid_artifact", "Fitted models, input schema and training metadata must agree.") from None


def _read_verified(directory, *, expected_document=None):
    try:
        document = json.loads((directory / "training.json").read_text(encoding="utf-8"))
        _check_document(document)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1
                or manifest.get("training_id") != document["training_id"]
                or not isinstance(manifest.get("files"), dict) or set(manifest["files"]) != FILES
                or expected_document is not None and document != expected_document):
            raise ValueError
        for name, expected_hash in manifest["files"].items():
            if sha256((directory / name).read_bytes()).hexdigest() != expected_hash:
                raise ValueError
        for name in ("split", "baseline", "evaluation"):
            if json.loads((directory / f"{name}.json").read_text(encoding="utf-8")) != document[name]:
                raise ValueError
        model = (directory / "model.joblib").read_bytes()
        if sha256(model).hexdigest() != document["model_sha256"]:
            raise ValueError
        return document, model
    except (OSError, ValueError, TypeError, KeyError, TrainingError, StorageError):
        raise TrainingError("artifact_conflict", "Model artifact is incomplete, changed or inconsistent; it was not overwritten or loaded.") from None


def _write(path, content):
    with path.open("xb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())


def _publish_model(document, bundle, output_dir, *, check_bundle, renderer):
    """Commit a complete directory and reuse only verified identical artifacts."""
    _check_document(document)
    check_bundle(bundle, document)
    model = bundle_bytes(bundle)
    if sha256(model).hexdigest() != document["model_sha256"]:
        raise TrainingError("invalid_artifact", "Fitted model content changed after evaluation.")
    root = (Path(output_dir) / document["mode"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / document["training_id"]
    if target.exists():
        _read_verified(target, expected_document=document)
        return target, False
    staging = Path(mkdtemp(prefix=".classical-", dir=root))
    try:
        for name, content in {"training": document, "split": document["split"], "baseline": document["baseline"],
                              "evaluation": document["evaluation"]}.items():
            _write(staging / f"{name}.json", (canonical_json(content) + "\n").encode("utf-8"))
        _write(staging / "model.joblib", model)
        renderer(document, staging)
        hashes = {name: sha256((staging / name).read_bytes()).hexdigest() for name in sorted(FILES)}
        _write(staging / "manifest.json", (canonical_json({"schema_version": 1, "training_id": document["training_id"], "files": hashes}) + "\n").encode("utf-8"))
        _read_verified(staging, expected_document=document)
        try:
            os.rename(staging, target)
        except OSError:
            if target.exists():
                _read_verified(target, expected_document=document)
                return target, False
            raise
        return target, True
    finally:
        # Clean up only this operation's declared staging files, never user data.
        if staging.exists() and staging.resolve().is_relative_to(root) and staging.name.startswith(".classical-"):
            for name in FILES | {"manifest.json"}:
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()


def publish_classical(document, bundle, output_dir):
    """Publish the evaluated classical bundle with its own report renderer."""
    from agentweather.training.report import render_classical_report
    return _publish_model(document, bundle, output_dir, check_bundle=_check_bundle, renderer=render_classical_report)


def _load_model(directory, *, expected_city, expected_mode, expected_family, trusted, check_bundle, dependency_versions):
    """Load only a caller-trusted local artifact after integrity/version checks.

    Joblib contains executable Python objects. A checksum detects corruption;
    it cannot establish trust in an artifact obtained from an unknown source.
    """
    if trusted is not True:
        raise TrainingError("untrusted_model", "Joblib loading requires trusted=True for a model artifact from a caller-trusted source.")
    document, model = _read_verified(Path(directory))
    if document["city"] != expected_city or document["mode"] != expected_mode:
        raise TrainingError("artifact_context_mismatch", "Model city and fixture/live mode must match the intended inference context.")
    if document.get("family") != expected_family:
        raise TrainingError("artifact_family_mismatch", "Load the model using the matching statistical or classical family interface.")
    if document["dependencies"] != dependency_versions():
        raise TrainingError("dependency_version_mismatch", "Load the model in its recorded Python and dependency versions, or retrain it in this runtime.")
    try:
        import joblib
        bundle = joblib.load(BytesIO(model))
    except Exception:
        raise TrainingError("model_load_failed", "The trusted model could not be deserialized.") from None
    check_bundle(bundle, document)
    return bundle


def load_classical(directory, *, expected_city, expected_mode, trusted=False):
    """Load a caller-trusted classical model after integrity and context checks."""
    from agentweather.training.pipeline import dependency_versions
    return _load_model(directory, expected_city=expected_city, expected_mode=expected_mode,
                       expected_family="classical_random_forest", trusted=trusted,
                       check_bundle=_check_bundle, dependency_versions=dependency_versions)
