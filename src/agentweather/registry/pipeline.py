"""Fit three fixed families and audit validation-based champion selection."""

from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from agentweather.ingestion.redaction import redact
from agentweather.metrics import Metric
from agentweather.registry.backend import RegistryError
from agentweather.registry.report import REPORT_VERSION, selection_report
from agentweather.storage.schema import canonical_json, digest
from agentweather.storage.schemas import feature_names
from agentweather.training.artifacts import _read_verified, load_classical, publish_classical
from agentweather.training.evaluation import evaluate_models
from agentweather.training.lstm_artifacts import load_lstm, publish_lstm
from agentweather.training.lstm_bundle import LSTMEvaluationAdapter
from agentweather.training.lstm_pipeline import build_lstm_training, command_snapshots, config_from_args
from agentweather.training.models import ClassicalConfig, TrainingError
from agentweather.training.pipeline import _training_secrets, build_classical_training
from agentweather.training.statistical_artifacts import load_statistical, publish_statistical
from agentweather.training.statistical_bundle import StatisticalEvaluationAdapter
from agentweather.training.statistical_models import StatisticalConfig
from agentweather.training.statistical_pipeline import build_statistical_training
from agentweather.training.validation import training_snapshots


def _aware(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError
    return parsed.astimezone(timezone.utc)


def incumbent_compatibility(document, features, dataset, split):
    """Conservatively prove the saved fit predates the new validation window.

    Old source hashes may differ. Classical artifacts have no separate receipt
    summary, so their fitted row receipts must still be present in the current
    target history. Otherwise their champions remain retained, uncomparable.
    """
    try:
        contract = {"schema_version": 1, "protocol_version": 1, "city": dataset.city,
                    "mode": dataset.mode, "synthetic": dataset.mode == "fixtures",
                    "timezone": features.timezone, "horizon_hours": 24,
                    "input_columns": list(feature_names()),
                    "rain_event_threshold_mm": dataset.rain_event_threshold_mm}
        if any(canonical_json(document.get(key)) != canonical_json(value) for key, value in contract.items()):
            return "incompatible_model_contract"
        boundary = _aware(split["validation_start"])
        if _aware(document["validation_start"]) > boundary:
            return "fit_crosses_validation_boundary"
        if document["split"]["validation_start"] != document["validation_start"]:
            return "invalid_fit_evidence"
        permitted = set(document["split"]["train_row_ids"])
        lookup = {row.row_id: row for row in dataset.rows}
        for name in document["fitted_outputs"]:
            metric = Metric(name)
            training = document["training"][name]
            ids = training["training_row_ids"]
            if len(ids) != training["training_count"] or not ids or len(set(ids)) != len(ids) or not set(ids) <= permitted:
                return "invalid_fit_evidence"
            family = document["family"]
            if family == "classical_random_forest":
                if any(row_id not in lookup for row_id in ids):
                    return "fit_label_receipts_unavailable"
                metrics = (metric, Metric.WIND_SPEED) if metric == Metric.WIND_DIRECTION else (metric,)
                for row_id in ids:
                    row = lookup[row_id]
                    if row.valid_at >= boundary:
                        return "fit_crosses_validation_boundary"
                    for output in metrics:
                        quality = row.target_quality[output]
                        if row.targets[output] is None or quality.provenance is None or quality.provenance.received_at is None:
                            return "fit_label_receipts_unavailable"
                        if quality.provenance.received_at >= boundary:
                            return "fit_crosses_validation_boundary"
            elif family in {"statistical_sarimax", "deep_lstm"}:
                preprocessing = training["preprocessing"]
                receipt = preprocessing["state_available_at" if family == "statistical_sarimax" else "model_available_at"]
                if _aware(receipt) >= boundary:
                    return "fit_crosses_validation_boundary"
                if family == "statistical_sarimax" and _aware(preprocessing["training_end"]) >= boundary:
                    return "fit_crosses_validation_boundary"
            else:
                return "incompatible_model_family"
        return None
    except (KeyError, TypeError, ValueError, AttributeError):
        return "invalid_fit_evidence"


def rescore_incumbents(snapshot, registry, features, dataset, split, baseline):
    """Load registered trusted models and recompute their current-window ledger."""
    if snapshot is None:
        return None
    evaluations, unavailable = {}, {}
    references = {item["reference"]["training_id"]: item["reference"]
                  for item in snapshot["manifest"]["outputs"].values() if item["reference"] is not None}
    loaders = {"classical_random_forest": load_classical, "statistical_sarimax": load_statistical,
               "deep_lstm": load_lstm}
    with TemporaryDirectory(prefix="agentweather-incumbent-") as cache:
        for training_id, reference in references.items():
            try:
                folder = registry.get_artifact(reference, Path(cache))
                document, _ = _read_verified(folder)
                reason = incumbent_compatibility(document, features, dataset, split)
                if reason:
                    unavailable[training_id] = reason
                    continue
                family = document["family"]
                bundle = loaders[family](folder, expected_city=dataset.city, expected_mode=dataset.mode, trusted=True)
                if family == "statistical_sarimax":
                    models = {metric: StatisticalEvaluationAdapter(model, features.rows) for metric, model in bundle.models.items()}
                elif family == "deep_lstm":
                    models = {metric: LSTMEvaluationAdapter(model, features.rows) for metric, model in bundle.models.items()}
                else:
                    models = bundle.models
                evaluations[training_id] = evaluate_models(models, features, dataset, split, baseline, family=family)
            except (TrainingError, RegistryError) as exc:
                unavailable[training_id] = exc.code
    return {"manifest": snapshot["manifest"], "evaluations": evaluations, "unavailable": unavailable}


def publish_promotion_audit(audit, output_dir):
    """Publish the full comparison audit without overwriting an existing run."""
    audit = {**audit, "report_version": REPORT_VERSION}
    audit = {"promotion_id": digest(audit), **audit}
    root = (Path(output_dir) / audit["mode"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / audit["promotion_id"]
    payload = {"promotion.json": (canonical_json(audit) + "\n").encode(),
               "report.html": selection_report(audit).encode()}
    manifest = {"schema_version": 1, "promotion_id": audit["promotion_id"],
                "files": {name: sha256(value).hexdigest() for name, value in payload.items()}}
    payload["manifest.json"] = (canonical_json(manifest) + "\n").encode()
    def verify():
        if any((target / name).read_bytes() != value for name, value in payload.items()):
            raise TrainingError("promotion_artifact_conflict", "A saved promotion audit changed and was not overwritten.")
    if target.exists():
        verify()
        return target
    staging = Path(mkdtemp(prefix=".promotion-", dir=root))
    try:
        for name, value in payload.items():
            with (staging / name).open("xb") as output:
                output.write(value)
                output.flush()
                os.fsync(output.fileno())
        try:
            os.rename(staging, target)
        except OSError:
            if not target.exists():
                raise
            verify()
        return target
    finally:
        if staging.exists() and staging.resolve().is_relative_to(root) and staging.name.startswith(".promotion-"):
            for name in payload:
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()


def build_model_promotion(features, dataset, *, settings, mode, registry, output_dir,
                          classical_config=None, statistical_config=None, lstm_config=None,
                          validation_fraction=.2, validation_start=None, min_pairs=24):
    from agentweather.registry.promotion import select_champions
    if type(min_pairs) is not int or min_pairs < 1:
        raise TrainingError("invalid_config", "Promotion min_pairs must be a positive integer.")
    if any(getattr(snapshot, "mode", mode) != mode for snapshot in (features, dataset)):
        raise TrainingError("dataset_mode_mismatch", "Feature and target modes must match the registry mode before training.")
    features, dataset = training_snapshots(features, dataset, settings=settings, mode=mode)
    root = Path(output_dir)
    candidates, summaries = [], []
    families = (("classical", build_classical_training, publish_classical, classical_config),
                ("statistical", build_statistical_training, publish_statistical, statistical_config),
                ("lstm", build_lstm_training, publish_lstm, lstm_config))
    for name, fit, publish, config in families:
        document, bundle = fit(features, dataset, settings=settings, mode=mode, config=config,
                               validation_fraction=validation_fraction, validation_start=validation_start)
        folder, created = publish(document, bundle, root / name)
        reference = registry.register(document, folder)
        candidates.append({"document": document, "evaluation": document["evaluation"], "reference": reference})
        summaries.append({"family": document["family"], "training_id": document["training_id"],
                          "artifact_created": created, "artifact_dir": str(folder.resolve()), "reference": reference,
                          "training_counts": {key: item["training_count"] for key, item in document["training"].items()}})
    split, baseline = candidates[0]["document"]["split"], candidates[0]["document"]["baseline"]
    previous = registry.get_champion(dataset.city, mode)
    incumbent = rescore_incumbents(previous, registry, features, dataset, split, baseline)
    selection = select_champions(candidates, features, dataset, split, baseline, incumbent=incumbent, min_pairs=min_pairs)
    prior_outputs = previous["manifest"]["outputs"] if previous else {}
    before = {metric.value: prior_outputs.get(metric.value, {}).get("reference") for metric in Metric}
    after = {name: item["reference"] for name, item in selection["outputs"].items()}
    changed = before != after
    snapshot = registry.commit_champion(dataset.city, mode, selection, previous["revision"] if previous else 0) if changed else previous
    audit = redact({"schema_version": 1, "city": dataset.city, "mode": mode, "synthetic": mode == "fixtures",
                    "dataset_id": dataset.dataset_id, "feature_run_id": features.run_id,
                    "registry_backend": registry.backend, "atomic_cas": registry.atomic_cas,
                    "coordination_mode": registry.coordination_mode,
                    "previous_revision": previous["revision"] if previous else 0,
                    "champion_revision": snapshot["revision"] if snapshot else 0,
                    "champion_changed": changed, "champion": snapshot, "selection": selection,
                    "candidates": summaries,
                    "candidate_evaluations": {item["reference"]["training_id"]: item["evaluation"] for item in candidates},
                    "incumbent_evaluations": incumbent["evaluations"] if incumbent else {},
                    "incumbent_unavailable": incumbent["unavailable"] if incumbent else {},
                    "split": split, "baseline": baseline}, _training_secrets(settings))
    folder = publish_promotion_audit(audit, root / "promotion")
    ready = all(item["document"]["readiness"]["all_outputs_trained"] and
                item["document"]["readiness"]["all_outputs_scored"] for item in candidates)
    summary = {"status": "demo" if ready and mode == "fixtures" else "ok" if ready else "partial",
            "city": dataset.city, "mode": mode, "synthetic": mode == "fixtures", "candidates": summaries,
            "registry_backend": registry.backend, "atomic_cas": registry.atomic_cas,
            "coordination_mode": registry.coordination_mode, "champion_revision": audit["champion_revision"],
            "champion_changed": changed, "selected_families": {name: ref["family"] if ref else "daily_persistence" for name, ref in after.items()},
            "split_counts": split["counts"], "incumbent_unavailable": audit["incumbent_unavailable"],
            "selection_file": str((folder / "promotion.json").resolve()), "report_file": str((folder / "report.html").resolve())}
    return redact(summary, _training_secrets(settings))


def run_models_command(args, settings):
    features, dataset, mode, source, external = command_snapshots(args, settings)
    if args.registry_backend == "hopsworks":
        from agentweather.registry.hopsworks import HopsworksRegistry
        registry = HopsworksRegistry(settings, serialized_writes=args.serialized_writes)
    else:
        from agentweather.registry.local import LocalRegistry
        registry = LocalRegistry(args.registry_database or settings.artifact_dir / "registry.sqlite3")
    try:
        result = build_model_promotion(features, dataset, settings=settings, mode=mode, registry=registry,
                                       output_dir=args.output_dir or settings.artifact_dir,
                                       classical_config=ClassicalConfig(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                           min_samples_leaf=args.min_samples_leaf, random_state=args.random_state,
                                           min_training_rows=args.classical_min_training_rows),
                                       statistical_config=StatisticalConfig(order=tuple(args.order), seasonal_order=tuple(args.seasonal_order),
                                           trend=args.trend, maxiter=args.maxiter, min_training_rows=args.statistical_min_training_rows),
                                       lstm_config=config_from_args(args), validation_fraction=args.validation_fraction,
                                       validation_start=args.validation_start, min_pairs=args.min_pairs)
        return {**result, "source_backend": source, "external_connections_tested": external or registry.backend == "hopsworks"}
    finally:
        registry.close()
