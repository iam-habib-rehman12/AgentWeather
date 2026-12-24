"""Runnable Module 5 import and explicitly synthetic round-trip verification."""

from pathlib import Path
import json
from uuid import NAMESPACE_URL, uuid5

from pydantic import ValidationError

from agentweather.backfill.archive import load_archive
from agentweather.backfill.models import TargetDataset
from agentweather.backfill.targets import build_targets
from agentweather.config import Settings
from agentweather.features.models import FeatureRun
from agentweather.features.pipeline import build_feature_run, load_collection_runs
from agentweather.ingestion.models import CollectionRun
from agentweather.ingestion.redaction import redact
from agentweather.storage.repository import FeatureRepository
from agentweather.storage.schema import StorageError, canonical_json, digest


def load_snapshot(path: Path, model):
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        canonical_json(document)
        return model.model_validate(document)
    except (OSError, ValueError, ValidationError):
        raise StorageError("invalid_input", "Snapshot file is unreadable or does not satisfy its versioned contract.") from None


def sync_snapshots(repository: FeatureRepository, *, raw_runs=None, features: FeatureRun | None = None,
                   targets: TargetDataset | None = None) -> dict:
    raw_runs = raw_runs or []
    if not raw_runs and features is None and targets is None:
        raise StorageError("invalid_input", "Supply raw collection snapshots, a feature snapshot or a target dataset.")
    # Complete all available input validation before publishing any table rows.
    raw_runs = [repository._contract(CollectionRun, run) for run in raw_runs]
    for run in raw_runs:
        repository._raw_rows(run)
    if features is not None:
        features = repository._contract(FeatureRun, features)
        repository._validate_features(features)
    if targets is not None:
        targets = repository._contract(TargetDataset, targets)
        linked = features if features is not None else repository.get_feature_run(targets.feature_run_id)
        repository._validate_targets(targets, linked)
    result = {"mode": repository.mode, "city": repository.settings.city, "version": repository.settings.feature_store_version,
              "verified": False, "synthetic": repository.mode == "fixtures"}
    if raw_runs:
        result["raw"] = repository.put_raw_runs(raw_runs)
        for run in raw_runs:
            loaded = repository.get_raw_run(run.run_id)
            # Verify the original source order as well as values and timestamps.
            expected = redact(run.model_dump(mode="json"), repository.secrets)
            if loaded.model_dump(mode="json") != expected:
                raise StorageError("readback_mismatch", "Raw snapshot did not reconstruct identically.")
        result["raw_run_count"] = len({run.run_id for run in raw_runs})
    if features is not None:
        result["features"] = repository.put_feature_run(features)
        loaded = repository.get_feature_run(features.run_id)
        if loaded.model_dump(mode="json") != redact(features.model_dump(mode="json"), repository.secrets):
            raise StorageError("readback_mismatch", "Feature snapshot did not reconstruct identically.")
        result["feature_run_id"] = features.run_id
        result["feature_row_count"] = len(features.rows)
        result["feature_count"] = len(features.rows[0].features) if features.rows else 0
    if targets is not None:
        result["targets"] = repository.put_target_dataset(targets)
        loaded = repository.get_target_dataset(targets.dataset_id)
        if loaded.model_dump(mode="json") != redact(targets.model_dump(mode="json"), repository.secrets):
            raise StorageError("readback_mismatch", "Target dataset did not reconstruct identically.")
        result["dataset_id"] = targets.dataset_id
        result["partition_counts"] = targets.summary()["partition_counts"]
    result["verified"] = True
    return result


def demo_snapshots(archive_dir: Path, *, settings: Settings):
    archive = load_archive(archive_dir, settings=settings)
    if archive.mode != "fixtures":
        raise StorageError("invalid_input", "The store demonstration accepts only explicitly synthetic archives.")
    features = build_feature_run(archive.runs, settings=settings)
    features = features.model_copy(update={"run_id": str(uuid5(NAMESPACE_URL, "agentweather:store-demo:features:" + digest(features.model_dump(mode="json", exclude={"run_id"}))))})
    targets = build_targets(features, rain_event_threshold_mm=settings.rain_event_threshold_mm)
    return archive.runs, features, targets


def backend_for(name: str, *, settings: Settings, database: Path | None = None):
    if name == "local":
        from agentweather.storage.local import LocalBackend
        return LocalBackend(database or settings.data_dir / "store" / "verification.sqlite")
    if name == "hopsworks":
        from agentweather.storage.hopsworks import HopsworksBackend
        return HopsworksBackend(settings)
    raise StorageError("invalid_input", "Select local verification or Hopsworks persistence explicitly.")


def run_store_command(args, settings: Settings) -> dict:
    raw_runs, features, targets = [], None, None
    mode = args.mode
    if args.command == "store-demo":
        raw_runs, features, targets = demo_snapshots(args.archive, settings=settings)
        mode = "fixtures"
    elif args.command == "store-sync":
        if args.raw_dir:
            try:
                raw_runs = load_collection_runs(args.raw_dir, mode=mode)
            except ValueError:
                raise StorageError("invalid_input", "Raw directory must contain valid collection snapshots of the selected mode.") from None
        if args.feature_file:
            features = load_snapshot(args.feature_file, FeatureRun)
        if args.target_file:
            targets = load_snapshot(args.target_file, TargetDataset)
        if not raw_runs and features is None and targets is None:
            raise StorageError("invalid_input", "Supply --raw-dir, --feature-file or --target-file.")
    backend = backend_for(args.backend, settings=settings, database=args.database)
    try:
        repository = FeatureRepository(backend, settings=settings, mode=mode)
        if args.command == "store-init":
            initialized = repository.initialize()
            result = {"group_count": initialized["group_count"],
                      "groups": [{"name": group["name"], "version": group["version"]} for group in initialized["groups"]],
                      "verified": False, "mode": mode, "city": settings.city}
        elif args.command == "store-read":
            if args.kind == "features":
                item = repository.get_feature_run(args.snapshot_id) if args.snapshot_id else repository.latest_feature_run()
            elif args.kind == "targets":
                if not args.snapshot_id:
                    raise StorageError("invalid_input", "Reading targets requires --snapshot-id to select its complete dataset.")
                item = repository.get_target_dataset(args.snapshot_id)
            else:
                if not args.snapshot_id:
                    raise StorageError("invalid_input", "Reading raw snapshots requires --snapshot-id.")
                item = repository.get_raw_run(args.snapshot_id)
            result = {"verified": True, "mode": mode, "city": settings.city, "snapshot": item.summary()}
            if args.output_file:
                # Export explicitly, without replacing any existing artifact.
                args.output_file.parent.mkdir(parents=True, exist_ok=True)
                with args.output_file.open("x", encoding="utf-8") as output:
                    output.write(canonical_json(item.model_dump(mode="json")) + "\n")
                result["output_file"] = str(args.output_file.resolve())
        else:
            result = sync_snapshots(repository, raw_runs=raw_runs, features=features, targets=targets)
        return {"status": "ok", "backend": args.backend, "external_connections_tested": args.backend == "hopsworks", **result}
    finally:
        backend.close()
