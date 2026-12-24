"""Purged sequence training with fixed preprocessing and the shared pair scorer."""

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
from agentweather.training.lstm import fit_lstm
from agentweather.training.lstm_bundle import LSTMBundle, LSTMEvaluationAdapter
from agentweather.training.lstm_models import LSTMConfig
from agentweather.training.models import TrainingError
from agentweather.training.pipeline import _training_secrets, dependency_versions
from agentweather.training.validation import training_snapshots


def lstm_versions():
    versions = dependency_versions()
    try:
        versions["torch"] = version("torch")
    except PackageNotFoundError:
        raise TrainingError("missing_lstm_dependency", "Install CPU PyTorch and the training extra before LSTM fitting.") from None
    return versions


def build_lstm_training(features, dataset, *, settings, mode, config=None, validation_fraction=.2, validation_start=None):
    config = config if config is not None else LSTMConfig()
    if not isinstance(config, LSTMConfig):
        raise TrainingError("invalid_config", "LSTM fitting requires LSTMConfig.")
    features, dataset = training_snapshots(features, dataset, settings=settings, mode=mode)
    versions = lstm_versions()
    try:
        split = chronological_split(dataset, validation_fraction=validation_fraction, validation_start=validation_start)
        baseline = evaluate_baseline(features, dataset, split)
    except AnalyticsError as exc:
        raise TrainingError(exc.code, exc.message) from None
    selected = set(split["train_row_ids"])
    training = [row for row in dataset.rows if row.row_id in selected]
    cutoff = datetime.fromisoformat(split["validation_start"]) if split["validation_start"] else None
    columns, models, recorded = feature_names(), {}, {}
    warnings = list(dataset.availability_assumptions)
    for metric in Metric:
        eligible = [row for row in training if row.targets[metric] is not None and
                    (metric != Metric.WIND_DIRECTION or row.targets[Metric.WIND_SPEED] is not None and row.targets[Metric.WIND_SPEED] > 0)]
        reason = None
        if split["status"] != "ready" or len(eligible) < config.min_training_rows:
            reason = "insufficient_lstm_training_labels"
        else:
            try:
                fitted = fit_lstm(metric, training, history=features.rows, feature_columns=columns, config=config,
                                  training_cutoff=cutoff)
                models[metric] = replace(fitted, city=dataset.city)
            except TrainingError as exc:
                if exc.code not in {"insufficient_lstm_training_labels", "lstm_fit_failed"}:
                    raise
                reason = exc.code
        if reason:
            warnings.append(f"{metric.value}: LSTM unavailable ({reason}); {len(eligible)} labels before sequence-context filtering.")
        recorded[metric.value] = {"status": "trained" if metric in models else "unavailable", "unavailable_reason": reason,
                                  "eligible_label_count": len(eligible),
                                  "training_count": models[metric].training_count if metric in models else 0,
                                  "training_row_ids": models[metric].training_row_ids if metric in models else [],
                                  "preprocessing": models[metric].preprocessing if metric in models else None}
    adapters = {metric: LSTMEvaluationAdapter(model, features.rows) for metric, model in models.items()}
    evaluation = evaluate_models(adapters, features, dataset, split, baseline, family="deep_lstm")
    evaluation["policy"].update({"sequences": "exact hourly lookback ending at each origin; missing prehistory/gaps produce no prediction",
                                 "preprocessing": "fit only on unique feature hours in eligible purged training windows",
                                 "parameters": "fixed epochs and architecture; deterministic CPU; no validation tuning or refit",
                                 "rain_probability": "uncalibrated sigmoid probability learned from measured binary rain events"})
    compared = [name for name, item in evaluation["metrics"].items() if item["matched_baseline"]["status"] == "compared"]
    better = [name for name in compared if evaluation["metrics"][name]["matched_baseline"]["beats_baseline"]]
    if dataset.mode == "fixtures":
        warnings.append("Synthetic demonstration only. LSTM scores and fitted weights do not establish real Karachi performance.")
    warnings.extend(["The initial lookback warmup is excluded from fitting; incomplete sequence history is not padded from future data.",
                     "Validation does not choose epochs, preprocessing or architecture. Fixed training weights are saved without a full-data refit.",
                     "Rain sigmoid probabilities are uncalibrated; model promotion requires a separate fixed-cohort comparison."])
    metadata = {"schema_version": 1, "family": "deep_lstm", "city": dataset.city, "mode": dataset.mode,
                "synthetic": dataset.mode == "fixtures", "timezone": features.timezone, "dataset_id": dataset.dataset_id,
                "feature_run_id": features.run_id, "source_feature_hash": digest(features.model_dump(mode="json")),
                "source_target_hash": digest(dataset.model_dump(mode="json")), "horizon_hours": 24, "as_of": dataset.as_of.isoformat(),
                "dependencies": versions, "config": config.document(), "input_columns": list(columns),
                "fitted_outputs": [metric.value for metric in Metric if metric in models],
                "validation_start": split["validation_start"], "rain_event_threshold_mm": dataset.rain_event_threshold_mm}
    bundle = LSTMBundle(models, columns, metadata)
    document = {**metadata, "protocol_version": 1, "report_version": 1,
                "model_sha256": sha256(bundle_bytes(bundle)).hexdigest(), "training": recorded,
                "split": split, "baseline": baseline, "evaluation": evaluation,
                "readiness": {"split_status": split["status"], "trained_output_count": len(models),
                              "all_outputs_trained": len(models) == len(Metric), "all_outputs_scored": evaluation["status"] == "scored",
                              "compared_output_count": len(compared), "outputs_beating_baseline": better,
                              "promotion_performed": False, "real_performance_measured": dataset.mode == "live" and
                              any(item["n_pairs"] for item in evaluation["metrics"].values())},
                "warnings": list(dict.fromkeys(warnings)),
                "policy": {"sequences": "causal exact hourly lookback ending at origin; measured exact +24 labels",
                           "preprocessing": "unique training context cells only; training-only target scaling; no label imputation",
                           "fit": "deterministic CPU LSTM, fixed epochs, no holdout tuning or refit",
                           "artifacts": "NumPy weight arrays and architecture, reconstructed PyTorch network at inference"}}
    document = redact(document, _training_secrets(settings))
    return {"training_id": digest(document), **document}, bundle


def command_snapshots(args, settings):
    if args.command.endswith("-demo"):
        from agentweather.analytics.demo import demo_snapshots
        features, dataset = demo_snapshots(settings)
        return features, dataset, "fixtures", "synthetic_generator", False
    if args.target_file:
        if not args.feature_file:
            raise TrainingError("invalid_input", "Training requires both linked feature and target snapshot files.")
        return load_snapshot(args.feature_file, FeatureRun), load_snapshot(args.target_file, TargetDataset), args.mode, "snapshot_files", False
    if args.dataset_id and not args.feature_file:
        backend = backend_for(args.backend, settings=settings, database=args.database)
        try:
            repository = FeatureRepository(backend, settings=settings, mode=args.mode)
            dataset = repository.get_target_dataset(args.dataset_id)
            features = repository.get_feature_run(dataset.feature_run_id)
            return features, dataset, args.mode, args.backend, args.backend == "hopsworks"
        finally:
            backend.close()
    raise TrainingError("invalid_input", "Select a complete feature-store dataset or paired snapshots.")


def config_from_args(args):
    return LSTMConfig(lookback_hours=args.lookback_hours, hidden_size=args.hidden_size, num_layers=args.num_layers,
                      epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                      random_state=args.random_state, min_training_rows=args.min_training_rows, gradient_clip=args.gradient_clip)


def run_lstm_command(args, settings):
    features, dataset, mode, backend, external = command_snapshots(args, settings)
    document, bundle = build_lstm_training(features, dataset, settings=settings, mode=mode, config=config_from_args(args),
                                           validation_fraction=args.validation_fraction, validation_start=args.validation_start)
    from agentweather.training.lstm_artifacts import publish_lstm
    folder, created = publish_lstm(document, bundle, args.output_dir or settings.artifact_dir / "lstm")
    ready = document["readiness"]["all_outputs_trained"] and document["readiness"]["all_outputs_scored"]
    return redact({"status": "demo" if ready and mode == "fixtures" else "ok" if ready else "partial", "city": dataset.city,
                   "mode": mode, "synthetic": mode == "fixtures", "backend": backend, "external_connections_tested": external,
                   "training_id": document["training_id"], "artifact_created": created, "split_counts": document["split"]["counts"],
                   "training_counts": {name: item["training_count"] for name, item in document["training"].items()},
                   "readiness": document["readiness"], "warnings": document["warnings"],
                   "report_file": str((folder / "report.html").resolve()), "model_file": str((folder / "model.joblib").resolve()),
                   "training_file": str((folder / "training.json").resolve())}, _training_secrets(settings))
