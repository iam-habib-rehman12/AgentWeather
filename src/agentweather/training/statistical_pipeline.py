"""Purged SARIMAX fitting and fixed-parameter rolling-origin evaluation."""

from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version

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
from agentweather.training.artifacts import bundle_bytes
from agentweather.training.evaluation import evaluate_models
from agentweather.training.models import TrainingError
from agentweather.training.pipeline import _training_secrets, dependency_versions
from agentweather.training.sarimax import fit_sarimax
from agentweather.training.statistical_bundle import StatisticalBundle, StatisticalEvaluationAdapter
from agentweather.training.statistical_models import StatisticalConfig
from agentweather.training.validation import training_snapshots


def statistical_versions():
    versions = dependency_versions()
    for package in ("statsmodels", "scipy", "pandas"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            raise TrainingError("missing_dependency", "Install SARIMAX dependencies with pip install -e '.[statistical]'.") from None
    return versions


def build_statistical_training(features, dataset, *, settings, mode, config=None,
                               validation_fraction=.2, validation_start=None):
    config = config if config is not None else StatisticalConfig()
    if not isinstance(config, StatisticalConfig):
        raise TrainingError("invalid_config", "Statistical training requires StatisticalConfig.")
    features, dataset = training_snapshots(features, dataset, settings=settings, mode=mode)
    versions = statistical_versions()
    try:
        split = chronological_split(dataset, validation_fraction=validation_fraction, validation_start=validation_start)
        baseline = evaluate_baseline(features, dataset, split)
    except AnalyticsError as exc:
        raise TrainingError(exc.code, exc.message) from None
    selected = set(split["train_row_ids"])
    training = [row for row in dataset.rows if row.row_id in selected]
    boundary = datetime.fromisoformat(split["validation_start"]) if split["validation_start"] else None
    models, output_training, warnings = {}, {}, list(dataset.availability_assumptions)
    expected_failures = {"insufficient_statistical_training_labels", "statistical_nonconvergence",
                         "statistical_fit_failed", "statistical_invalid_fit", "no_training_labels"}
    for metric in Metric:
        eligible = [row for row in training if row.targets[metric] is not None
                    and (metric != Metric.WIND_DIRECTION or row.targets[Metric.WIND_SPEED] is not None
                         and row.targets[Metric.WIND_SPEED] > 0)]
        reason = None
        if split["status"] != "ready" or len(eligible) < config.min_training_rows:
            reason = "insufficient_statistical_training_labels"
        else:
            try:
                models[metric] = fit_sarimax(metric, training, config=config, training_cutoff=boundary,
                                            rain_event_threshold_mm=dataset.rain_event_threshold_mm)
            except TrainingError as exc:
                if exc.code not in expected_failures:
                    raise
                reason = exc.code
        if reason:
            warnings.append(f"{metric.value}: SARIMAX unavailable ({reason}); {len(eligible)} measured training labels.")
        output_training[metric.value] = {
            "status": "trained" if metric in models else "unavailable", "unavailable_reason": reason,
            "eligible_label_count": len(eligible), "training_count": models[metric].training_count if metric in models else 0,
            "training_row_ids": [row.row_id for row in eligible] if metric in models else [],
            "series_origin_row_ids": [row.row_id for row in training] if metric in models else [],
            "training_start": models[metric].training_start.isoformat() if metric in models else None,
            "training_end": models[metric].training_end.isoformat() if metric in models else None,
            "preprocessing": models[metric].preprocessing if metric in models else None,
        }
    adapters = {metric: StatisticalEvaluationAdapter(model, features.rows) for metric, model in models.items()}
    evaluation = evaluate_models(adapters, features, dataset, split, baseline, family="statistical_sarimax")
    evaluation["policy"].update({
        "forecast": "regular hourly state advanced through origin t, then exactly 24 steps to valid_at t+24h",
        "parameters": "fitted only on purged training labels; frozen during rolling-origin state updates",
        "state_updates": "causal measured input value available at each replay hour; no carry or retrospective observations",
        "rain_probability": "clipped Gaussian SARIMAX conditional mean of observed binary rain events; uncalibrated probability proxy",
    })
    compared = [name for name, item in evaluation["metrics"].items() if item["matched_baseline"]["status"] == "compared"]
    better = [name for name in compared if evaluation["metrics"][name]["matched_baseline"]["beats_baseline"]]
    if dataset.mode == "fixtures":
        warnings.append("Synthetic demonstration only. These fitted statistical models and scores do not establish real Karachi forecast performance.")
    warnings.extend(["Missing observations remain NaN in the hourly series; Kalman filtering propagates state without inventing measured labels.",
                     "Validation state updates condition on newly available measurements; model parameters are not refitted.",
                     "Rain probabilities are clipped Gaussian conditional means, an uncalibrated statistical proxy scored with Brier score.",
                     "Orders are fixed before validation. Registry promotion and three-family selection belong to Module 9."])
    columns = feature_names()
    metadata = {"schema_version": 1, "family": "statistical_sarimax", "city": dataset.city, "mode": dataset.mode,
                "synthetic": dataset.mode == "fixtures", "timezone": features.timezone,
                "dataset_id": dataset.dataset_id, "feature_run_id": features.run_id,
                "source_feature_hash": digest(features.model_dump(mode="json")),
                "source_target_hash": digest(dataset.model_dump(mode="json")), "horizon_hours": 24,
                "as_of": dataset.as_of.isoformat(), "dependencies": versions, "config": config.document(),
                "input_columns": list(columns), "fitted_outputs": [metric.value for metric in Metric if metric in models],
                "validation_start": split["validation_start"], "rain_event_threshold_mm": dataset.rain_event_threshold_mm}
    # Canonicalize shared city identity across file/store readers before Joblib
    # serialization; do not mutate an estimator supplied by a caller or cache.
    models = {metric: replace(model, city=metadata["city"]) for metric, model in models.items()}
    bundle = StatisticalBundle(models, columns, metadata)
    readiness = {"split_status": split["status"], "trained_output_count": len(models),
                 "all_outputs_trained": len(models) == len(Metric), "all_outputs_scored": evaluation["status"] == "scored",
                 "compared_output_count": len(compared), "outputs_beating_baseline": better, "promotion_performed": False,
                 "real_performance_measured": dataset.mode == "live" and any(item["n_pairs"] for item in evaluation["metrics"].values())}
    document = {**metadata, "protocol_version": 1, "report_version": 1,
                "model_sha256": sha256(bundle_bytes(bundle)).hexdigest(), "training": output_training,
                "split": split, "baseline": baseline, "evaluation": evaluation, "readiness": readiness,
                "warnings": list(dict.fromkeys(warnings)),
                "policy": {"fitting": "measured target values on a regular UTC grid at purged training valid_at hours",
                           "availability": "training measurements and label receipts strictly precede validation_start",
                           "replay": "extend fitted state through each origin using same-hour causal measured inputs; gaps are NaN",
                           "forecast": "24 hourly steps after each replayed origin; fixed parameters, no validation tuning",
                           "outputs": "canonical clipping; circular direction; uncalibrated binary-event Gaussian rain mean",
                           "comparison": "same Module 6/7 split and exact common baseline pairs; no promotion"}}
    document = redact(document, _training_secrets(settings))
    return {"training_id": digest(document), **document}, bundle


def run_statistical_command(args, settings):
    mode, backend_name, external = args.mode, "synthetic_generator", False
    if args.command == "train-statistical-demo":
        from agentweather.analytics.demo import demo_snapshots
        features, dataset = demo_snapshots(settings)
        mode = "fixtures"
    elif args.target_file:
        if not args.feature_file:
            raise TrainingError("invalid_input", "Statistical file training requires both linked feature and target snapshots.")
        features, dataset = load_snapshot(args.feature_file, FeatureRun), load_snapshot(args.target_file, TargetDataset)
        backend_name = "snapshot_files"
    elif args.dataset_id:
        if args.feature_file:
            raise TrainingError("invalid_input", "Select a stored dataset or paired snapshots.")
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
    config = StatisticalConfig(order=tuple(args.order), seasonal_order=tuple(args.seasonal_order), trend=args.trend,
                               maxiter=args.maxiter, min_training_rows=args.min_training_rows)
    document, bundle = build_statistical_training(features, dataset, settings=settings, mode=mode, config=config,
                                                 validation_fraction=args.validation_fraction, validation_start=args.validation_start)
    from agentweather.training.statistical_artifacts import publish_statistical
    directory, created = publish_statistical(document, bundle, args.output_dir or settings.artifact_dir / "statistical")
    ready = document["readiness"]["all_outputs_trained"] and document["readiness"]["all_outputs_scored"]
    metric_keys = ("status", "training_count", "n_pairs", "rmse", "mae", "r2", "r2_reason", "brier_score", "circular_rmse", "circular_mae")
    summary = {name: {**{key: item[key] for key in metric_keys if key in item},
                      "matched_baseline": {key: item["matched_baseline"][key] for key in
                                           ("status", "n_pairs", "criterion", "model", "baseline", "score_delta", "beats_baseline")}}
               for name, item in document["evaluation"]["metrics"].items()}
    return redact({"status": "demo" if ready and document["synthetic"] else "ok" if ready else "partial",
                   "city": dataset.city, "mode": mode, "synthetic": document["synthetic"], "backend": backend_name,
                   "external_connections_tested": external, "training_id": document["training_id"], "dataset_id": dataset.dataset_id,
                   "artifact_created": created, "row_count": len(features.rows), "split_counts": document["split"]["counts"],
                   "readiness": document["readiness"], "training": {name: {key: item[key] for key in
                                                                       ("status", "training_count", "unavailable_reason")}
                                                            for name, item in document["training"].items()},
                   "metrics": summary, "warnings": document["warnings"],
                   **{key: str((directory / name).resolve()) for key, name in
                      {"report_file": "report.html", "training_file": "training.json", "model_file": "model.joblib",
                       "split_file": "split.json", "evaluation_file": "evaluation.json", "baseline_file": "baseline.json"}.items()}},
                  _training_secrets(settings))
