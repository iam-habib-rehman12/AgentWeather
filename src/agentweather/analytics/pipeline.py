"""Verified input selection, descriptive analysis and reproducible artifacts."""

from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
from tempfile import mkdtemp

from agentweather.analytics.eda import analyze_eda
from agentweather.analytics.evaluation import chronological_split, evaluate_baseline
from agentweather.analytics.models import AnalyticsError, validated_snapshots
from agentweather.analytics.report import render_report
from agentweather.backfill.models import TargetDataset
from agentweather.config import Settings
from agentweather.features.models import FeatureRun
from agentweather.ingestion.redaction import redact
from agentweather.storage.pipeline import backend_for, load_snapshot
from agentweather.storage.repository import FeatureRepository
from agentweather.storage.schema import canonical_json, digest


def build_analysis(features: FeatureRun, dataset: TargetDataset, *, settings: Settings,
                   mode: str, validation_fraction: float = .2, validation_start=None) -> dict:
    features, dataset = validated_snapshots(features, dataset, city=settings.city, mode=mode)
    split = chronological_split(dataset, validation_fraction=validation_fraction, validation_start=validation_start)
    eda = analyze_eda(features, dataset)
    baseline = evaluate_baseline(features, dataset, split)
    warnings = list(eda["warnings"])
    if split["status"] != "ready":
        warnings.append("The purged split has insufficient history for training and validation. Inspect the split counts before fitting a model.")
    missing_baselines = [name for name, item in baseline["metrics"].items() if item["status"] != "scored"]
    if missing_baselines:
        warnings.append("No usable baseline score for: " + ", ".join(missing_baselines) + ". Missing labels or same-hour available measurements are not filled for scoring.")
    warnings.append("EDA describes the supplied period. Fit feature selection, imputation and scaling only on purged training rows in later modules.")
    versions = {"python": platform.python_version()}
    for package in ("scikit-learn", "matplotlib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            raise AnalyticsError("missing_dependency", "Install Module 6 dependencies with pip install -e '.[analytics]'.") from None
    document = {"schema_version": 1, "protocol_version": 1, "report_version": 2, "city": dataset.city, "mode": dataset.mode,
                "synthetic": dataset.mode == "fixtures", "as_of": dataset.as_of.isoformat(),
                "dataset_id": dataset.dataset_id, "feature_run_id": features.run_id,
                "source_feature_hash": digest(features.model_dump(mode="json")),
                "source_target_hash": digest(dataset.model_dump(mode="json")),
                "dependencies": versions, "split": split, "eda": eda, "baseline": baseline,
                "warnings": list(dict.fromkeys(warnings)),
                "readiness": {"split_status": split["status"], "baseline_status": baseline["status"],
                              "all_outputs_scored": not missing_baselines,
                              "real_performance_measured": dataset.mode == "live" and baseline["status"] == "scored"}}
    secrets = tuple(value.get_secret_value() for value in (settings.openweather_api_key, settings.aqicn_api_token,
                                                          settings.hopsworks_api_key, settings.groq_api_key) if value is not None)
    document = redact(document, secrets)
    return {"analysis_id": digest(document), **document}


def _write_json(path: Path, document):
    with path.open("x", encoding="utf-8") as output:
        output.write(canonical_json(document) + "\n")
        output.flush()
        os.fsync(output.fileno())


def _valid_existing(directory: Path, document: dict) -> bool:
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["analysis_id"] != document["analysis_id"] or json.loads((directory / "analysis.json").read_text(encoding="utf-8")) != document:
            return False
        if json.loads((directory / "split.json").read_text(encoding="utf-8")) != document["split"] or json.loads((directory / "baseline.json").read_text(encoding="utf-8")) != document["baseline"]:
            return False
        if set(manifest["files"]) != {"analysis.json", "split.json", "baseline.json", "report.html", "observations.png", "distributions.png", "hourly_profiles.png", "correlations.png", "baseline.png"}:
            return False
        from hashlib import sha256
        return all(Path(name).name == name and sha256((directory / name).read_bytes()).hexdigest() == expected
                   for name, expected in manifest["files"].items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def publish_analysis(document: dict, output_dir: Path) -> tuple[Path, bool]:
    """Publish a complete directory once; never replace a conflicting report."""
    from hashlib import sha256
    if document.get("mode") not in {"live", "fixtures"} or not re.fullmatch(r"[0-9a-f]{64}", document.get("analysis_id", "")):
        raise AnalyticsError("invalid_artifact", "Analysis artifact requires an explicit mode and a valid content identity.")
    if document["analysis_id"] != digest({key: value for key, value in document.items() if key != "analysis_id"}):
        raise AnalyticsError("invalid_artifact", "Analysis content differs from its artifact identity.")
    root = (Path(output_dir) / document["mode"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / document["analysis_id"]
    if target.exists():
        if not _valid_existing(target, document):
            raise AnalyticsError("artifact_conflict", "Existing analysis is incomplete or has different content. It was not overwritten.")
        return target, False
    staging = Path(mkdtemp(prefix=".analysis-", dir=root))
    files = ["analysis.json", "split.json", "baseline.json", "report.html", "observations.png", "distributions.png",
             "hourly_profiles.png", "correlations.png", "baseline.png", "manifest.json"]
    try:
        _write_json(staging / "analysis.json", document)
        _write_json(staging / "split.json", document["split"])
        _write_json(staging / "baseline.json", document["baseline"])
        render_report(document, staging)
        hashes = {name: sha256((staging / name).read_bytes()).hexdigest() for name in files if name != "manifest.json"}
        _write_json(staging / "manifest.json", {"schema_version": 1, "analysis_id": document["analysis_id"], "files": hashes})
        try:
            os.rename(staging, target)
        except OSError:
            if target.exists() and _valid_existing(target, document):
                return target, False
            raise
        return target, True
    finally:
        # Remove only this operation's declared files; never recurse over user data.
        if staging.exists() and staging.resolve().is_relative_to(root) and staging.name.startswith(".analysis-"):
            for name in files:
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()


def run_analysis_command(args, settings: Settings) -> dict:
    backend_name, external = "synthetic_generator", False
    mode = args.mode
    if args.command == "analyze-demo":
        from agentweather.analytics.demo import demo_snapshots
        features, dataset = demo_snapshots(settings)
        mode = "fixtures"
    elif args.target_file:
        if not args.feature_file:
            raise AnalyticsError("invalid_input", "File analysis requires both --feature-file and --target-file for lineage verification.")
        features = load_snapshot(args.feature_file, FeatureRun)
        dataset = load_snapshot(args.target_file, TargetDataset)
        backend_name = "snapshot_files"
    elif args.dataset_id:
        if args.feature_file:
            raise AnalyticsError("invalid_input", "Select a stored dataset or paired snapshot files.")
        backend = backend_for(args.backend, settings=settings, database=args.database)
        try:
            repository = FeatureRepository(backend, settings=settings, mode=mode)
            dataset = repository.get_target_dataset(args.dataset_id)
            features = repository.get_feature_run(dataset.feature_run_id)
            backend_name, external = args.backend, args.backend == "hopsworks"
        finally:
            backend.close()
    else:
        raise AnalyticsError("invalid_input", "Select --dataset-id from the feature store or paired --feature-file and --target-file.")
    document = build_analysis(features, dataset, settings=settings, mode=mode,
                              validation_fraction=args.validation_fraction, validation_start=args.validation_start)
    directory, created = publish_analysis(document, args.output_dir or settings.data_dir / "analysis")
    readiness = document["readiness"]
    status = "demo" if document["synthetic"] else "ok" if readiness["split_status"] == "ready" and readiness["all_outputs_scored"] else "partial"
    result = {"status": status, "city": document["city"], "mode": mode, "synthetic": document["synthetic"],
            "backend": backend_name, "external_connections_tested": external,
            "analysis_id": document["analysis_id"], "dataset_id": dataset.dataset_id,
            "artifact_created": created, "row_count": len(features.rows),
            "split_counts": document["split"]["counts"], "readiness": readiness,
            "baseline_metrics": document["baseline"]["metrics"],
            "report_file": str((directory / "report.html").resolve()),
            "analysis_file": str((directory / "analysis.json").resolve()),
            "split_file": str((directory / "split.json").resolve()),
            "baseline_file": str((directory / "baseline.json").resolve()),
            "warnings": document["warnings"]}
    secrets = tuple(value.get_secret_value() for value in (settings.openweather_api_key, settings.aqicn_api_token,
                                                          settings.hopsworks_api_key, settings.groq_api_key) if value is not None)
    return redact(result, secrets)
