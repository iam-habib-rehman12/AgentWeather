"""Train fixed random forests on the shared purged chronological window."""

from collections import Counter
from importlib.metadata import PackageNotFoundError, version
import platform

from agentweather.analytics.evaluation import chronological_split, evaluate_baseline
from agentweather.analytics.models import AnalyticsError
from agentweather.backfill.models import TargetDataset
from agentweather.features.models import FeatureRun
from agentweather.ingestion.redaction import redact
from agentweather.metrics import Metric
from agentweather.storage.pipeline import backend_for, load_snapshot
from agentweather.storage.repository import FeatureRepository
from agentweather.storage.schema import digest
from agentweather.storage.schemas import feature_names
from agentweather.training.bundle import ClassicalBundle
from agentweather.training.classical import fit_classical
from agentweather.training.evaluation import evaluate_classical
from agentweather.training.models import ClassicalConfig, TrainingError
from agentweather.training.validation import training_snapshots


def _training_secrets(settings):
    return tuple(value.get_secret_value() for value in (settings.openweather_api_key, settings.aqicn_api_token,
                                                      settings.hopsworks_api_key, settings.groq_api_key) if value is not None)


def dependency_versions():
    versions = {"python": platform.python_version()}
    for package in ("scikit-learn", "numpy", "joblib", "matplotlib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            raise TrainingError("missing_dependency", "Install classical training dependencies with pip install -e '.[analytics]'.") from None
    return versions


def build_classical_training(features, dataset, *, settings, mode, config=None,
                             validation_fraction=.2, validation_start=None):
    config = config if config is not None else ClassicalConfig()
    if not isinstance(config, ClassicalConfig):
        raise TrainingError("invalid_config", "Classical training requires ClassicalConfig.")
    features, dataset = training_snapshots(features, dataset, settings=settings, mode=mode)
    versions = dependency_versions()
    try:
        split = chronological_split(dataset, validation_fraction=validation_fraction, validation_start=validation_start)
        baseline = evaluate_baseline(features, dataset, split)
    except AnalyticsError as exc:
        raise TrainingError(exc.code, exc.message) from None
    training_ids = set(split["train_row_ids"])
    training = [row for row in dataset.rows if row.row_id in training_ids]
    models, output_training, warnings = {}, {}, list(dataset.availability_assumptions)
    columns = feature_names()
    for metric in Metric:
        eligible, excluded = [], Counter()
        for row in training:
            if row.targets[metric] is None:
                excluded["target_label_missing"] += 1
            elif metric == Metric.WIND_DIRECTION and (row.targets[Metric.WIND_SPEED] is None or row.targets[Metric.WIND_SPEED] <= 0):
                excluded["target_direction_undefined_without_nonzero_speed"] += 1
            else:
                eligible.append(row)
        status = "trained" if split["status"] == "ready" and len(eligible) >= config.min_training_rows else "insufficient_training_labels"
        if status == "trained":
            models[metric] = fit_classical(metric, eligible, columns, n_estimators=config.n_estimators,
                                           max_depth=config.max_depth, min_samples_leaf=config.min_samples_leaf,
                                           random_state=config.random_state)
        else:
            warnings.append(f"{metric.value}: model unavailable; {len(eligible)} eligible training labels, minimum {config.min_training_rows}, split {split['status']}.")
        output_training[metric.value] = {
            "status": status, "eligible_label_count": len(eligible),
            "training_count": len(eligible) if status == "trained" else 0,
            "training_row_ids": [row.row_id for row in eligible] if status == "trained" else [],
            "excluded_label_reasons": dict(sorted(excluded.items())),
            "preprocessing": models[metric].preprocessing if status == "trained" else None,
        }
    evaluation = evaluate_classical(models, features, dataset, split, baseline)
    compared = [name for name, item in evaluation["metrics"].items() if item["matched_baseline"]["status"] == "compared"]
    better = [name for name in compared if evaluation["metrics"][name]["matched_baseline"]["beats_baseline"]]
    if len(compared) < len(Metric):
        warnings.append("Some outputs have no matched baseline comparison. Full validation scores cannot substitute for a comparison on common pairs.")
    if dataset.mode == "fixtures":
        warnings.append("Synthetic demonstration only. These models and scores must not be used as real Karachi forecasts or performance evidence.")
    warnings.extend(["Forest rain probabilities are uncalibrated; probability calibration needs a separate training-only protocol.",
                     "This fixed holdout is not used to tune forest parameters or promote models. Registry promotion is Module 9."])
    metadata = {"schema_version": 1, "family": "classical_random_forest", "city": dataset.city,
                "mode": dataset.mode, "synthetic": dataset.mode == "fixtures", "timezone": features.timezone,
                "dataset_id": dataset.dataset_id, "feature_run_id": features.run_id,
                "source_feature_hash": digest(features.model_dump(mode="json")),
                "source_target_hash": digest(dataset.model_dump(mode="json")),
                "horizon_hours": 24, "as_of": dataset.as_of.isoformat(),
                "dependencies": versions, "config": config.document(), "input_columns": list(columns),
                "fitted_outputs": [metric.value for metric in Metric if metric in models],
                "validation_start": split["validation_start"], "rain_event_threshold_mm": dataset.rain_event_threshold_mm}
    bundle = ClassicalBundle(models, columns, metadata)
    from agentweather.training.artifacts import bundle_bytes
    from hashlib import sha256
    readiness = {"split_status": split["status"], "trained_output_count": len(models),
                 "all_outputs_trained": len(models) == len(Metric),
                 "all_outputs_scored": evaluation["status"] == "scored", "compared_output_count": len(compared),
                 "outputs_beating_baseline": better, "promotion_performed": False,
                 "real_performance_measured": dataset.mode == "live" and any(item["n_pairs"] for item in evaluation["metrics"].values())}
    document = {**metadata, "protocol_version": 1, "report_version": 2,
                "model_sha256": sha256(bundle_bytes(bundle)).hexdigest(), "training": output_training,
                "split": split, "baseline": baseline, "evaluation": evaluation,
                "readiness": readiness, "warnings": list(dict.fromkeys(warnings)),
                "policy": {"features": "fixed schema; complete history recomputed with causal source and receipt timestamps",
                           "preprocessing": "per-output median and missing indicators fitted only on eligible purged training rows",
                           "targets": "measured exact t+24h labels; never imputed; wind requires positive target speed",
                           "parameters": "fixed before validation; no validation tuning or full-data refit",
                           "comparison": "same Module 6 split; both scores recomputed on identical baseline/model pairs",
                           "prediction": "unfitted outputs and undefined wind headings remain missing"}}
    document = redact(document, _training_secrets(settings))
    document = {"training_id": digest(document), **document}
    return document, bundle


def run_classical_command(args, settings):
    mode, backend_name, external = args.mode, "synthetic_generator", False
    if args.command == "train-classical-demo":
        from agentweather.analytics.demo import demo_snapshots
        features, dataset = demo_snapshots(settings)
        mode = "fixtures"
    elif args.target_file:
        if not args.feature_file:
            raise TrainingError("invalid_input", "File training requires both --feature-file and --target-file.")
        features = load_snapshot(args.feature_file, FeatureRun)
        dataset = load_snapshot(args.target_file, TargetDataset)
        backend_name = "snapshot_files"
    elif args.dataset_id:
        if args.feature_file:
            raise TrainingError("invalid_input", "Select a stored dataset or paired snapshot files.")
        backend = backend_for(args.backend, settings=settings, database=args.database)
        try:
            repository = FeatureRepository(backend, settings=settings, mode=mode)
            dataset = repository.get_target_dataset(args.dataset_id)
            features = repository.get_feature_run(dataset.feature_run_id)
            backend_name, external = args.backend, args.backend == "hopsworks"
        finally:
            backend.close()
    else:
        raise TrainingError("invalid_input", "Select --dataset-id or paired --feature-file and --target-file.")
    config = ClassicalConfig(n_estimators=args.n_estimators, max_depth=args.max_depth,
                             min_samples_leaf=args.min_samples_leaf, random_state=args.random_state,
                             min_training_rows=args.min_training_rows)
    document, bundle = build_classical_training(features, dataset, settings=settings, mode=mode, config=config,
                                               validation_fraction=args.validation_fraction,
                                               validation_start=args.validation_start)
    from agentweather.training.artifacts import publish_classical
    directory, created = publish_classical(document, bundle, args.output_dir or settings.artifact_dir / "classical")
    ready = document["readiness"]["all_outputs_trained"] and document["readiness"]["all_outputs_scored"]
    summary_metrics = {}
    for name, item in document["evaluation"]["metrics"].items():
        score_keys = ("status", "training_count", "n_pairs", "rmse", "mae", "r2", "r2_reason", "brier_score", "circular_rmse", "circular_mae")
        matched = item["matched_baseline"]
        summary_metrics[name] = {**{key: item[key] for key in score_keys if key in item},
                                 "matched_baseline": {key: matched[key] for key in
                                                      ("status", "n_pairs", "criterion", "model", "baseline", "score_delta", "beats_baseline")}}
    result = {"status": "demo" if ready and document["synthetic"] else "ok" if ready else "partial",
              "city": dataset.city, "mode": mode, "synthetic": document["synthetic"], "backend": backend_name,
              "external_connections_tested": external, "training_id": document["training_id"],
              "dataset_id": dataset.dataset_id, "artifact_created": created, "row_count": len(features.rows),
              "split_counts": document["split"]["counts"], "readiness": document["readiness"],
              "training_counts": {name: item["training_count"] for name, item in document["training"].items()},
              "metrics": summary_metrics, "warnings": document["warnings"],
              **{key: str((directory / name).resolve()) for key, name in
                 {"report_file": "report.html", "training_file": "training.json", "model_file": "model.joblib",
                  "split_file": "split.json", "evaluation_file": "evaluation.json", "baseline_file": "baseline.json"}.items()}}
    return redact(result, _training_secrets(settings))
