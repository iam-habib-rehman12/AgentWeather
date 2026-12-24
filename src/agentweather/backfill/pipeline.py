"""Idempotent archive import, shared feature construction and target publication."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import NAMESPACE_URL, uuid4, uuid5

from agentweather.backfill.models import ArchiveManifest, TargetDataset
from agentweather.config import Settings
from agentweather.features.fusion import ceil_hour, floor_hour, utc
from agentweather.features.pipeline import build_feature_run, load_collection_runs
from agentweather.ingestion.collector import credential_values
from agentweather.ingestion.redaction import redact
from agentweather.ingestion.storage import save_run


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _digest(document: dict) -> str:
    return sha256(json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _artifact_dataset(dataset: TargetDataset) -> TargetDataset:
    # Artifact identity includes its stable feature lineage, unlike a row's key.
    content = dataset.model_dump(mode="json", exclude={"dataset_id"})
    return dataset.model_copy(update={"dataset_id": str(uuid5(NAMESPACE_URL, "agentweather:target-artifact:v1:" + _digest(content)))})


def _availability_assumptions(runs) -> list[str]:
    assumptions = set()
    for run in runs:
        for record in run.records:
            if not isinstance(record.payload, dict):
                continue
            provenance = record.payload.get("archive_provenance", {})
            if isinstance(provenance, dict) and provenance.get("availability_policy") == "assumed_delay":
                manifest = ArchiveManifest.model_validate(provenance)
                delay = manifest.assumed_delay_seconds
                origin = manifest.origin
                assumptions.add(f"{origin}: historical availability assumed {delay:g}s after measurement")
    return sorted(assumptions)


def _publish(document: dict, path: Path, secrets: tuple[str, ...], *, archive_provenance: bool = False) -> bool:
    """Publish once; an identical artifact is reused, conflicting content fails."""
    safe_document = redact(document, secrets)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(safe_document, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary, path)
            return True
        except FileExistsError:
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise ValueError("Existing backfill artifact is unreadable; it was not overwritten.") from None
            if archive_provenance and isinstance(previous, dict) and isinstance(previous.get("archives"), list):
                # Earlier imports placed per-import counts in immutable lineage.
                # Ignore only those legacy fields when reusing the saved file.
                for archive in previous["archives"]:
                    if isinstance(archive, dict):
                        archive.pop("input_record_count", None)
                        archive.pop("duplicate_count", None)
            if previous != safe_document:
                raise ValueError("Existing backfill artifact conflicts with the requested content.")
            return False
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _persist_raw(runs, directory, secrets):
    created, reused = 0, 0
    for run in runs:
        try:
            save_run(run, directory, secrets=secrets)
            created += 1
        except FileExistsError:
            parent = directory / run.mode / run.started_at.strftime("%Y/%m/%d")
            path = parent / f"{run.started_at.strftime('%Y%m%dT%H%M%SZ')}_{run.run_id}.json"
            existing = json.loads(path.read_text(encoding="utf-8"))
            expected = redact({"schema_version": 1, "status": run.status, **run.model_dump(mode="json")}, secrets)
            if existing != expected:
                raise ValueError("An existing raw event conflicts with this archive; it was not overwritten.")
            reused += 1
    return created, reused


def run_backfill(
    archive_dirs: list[Path],
    *,
    settings: Settings,
    output_dir: Path | None = None,
    as_of: datetime | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    clock=_now,
) -> dict:
    """Validate archives first, then persist stable raw/feature/target snapshots."""
    from agentweather.backfill.archive import load_archive
    from agentweather.backfill.targets import build_targets

    if not archive_dirs:
        raise ValueError("Supply at least one archive directory.")
    loaded = [load_archive(path, settings=settings, clock=clock) for path in archive_dirs]
    imports = sorted({item.archive_id: item for item in loaded}.values(), key=lambda item: item.archive_id)
    modes = {item.mode for item in imports}
    if len(modes) != 1:
        raise ValueError("Synthetic and real archives must not be mixed.")
    mode = next(iter(modes))
    runs = [run for item in imports for run in item.runs]
    if not runs:
        raise ValueError("Archives contain no observations.")
    cutoff = utc(as_of) if as_of is not None else max(run.finished_at for run in runs)
    measurements = [record.observation.source_observed_at for run in runs for record in run.records
                    if record.observation is not None]
    if not measurements:
        raise ValueError("Archives contain no valid measurements.")
    last_source_hour = max(ceil_hour(value) for value in measurements)
    origin_end = utc(end, hour_boundary=True) if end is not None else min(floor_hour(cutoff), last_source_hour)
    if origin_end > floor_hour(cutoff):
        raise ValueError("Requested end exceeds the as_of hour.")
    origin_start = utc(start, hour_boundary=True) if start is not None else min(ceil_hour(value) for value in measurements)
    if origin_start > origin_end:
        raise ValueError("Requested feature start must not be after end.")
    requested_hours = int((origin_end - origin_start).total_seconds() / 3600) + 1
    if requested_hours > settings.feature_max_grid_hours:
        raise ValueError("Requested backfill range exceeds feature_max_grid_hours; select a smaller range.")
    # Extra target observations and prior feature history surround the origin range.
    build_end = max(origin_end, min(origin_end + timedelta(hours=24), floor_hour(cutoff), last_source_hour))
    feature_settings = settings.model_copy(update={"feature_max_grid_hours": settings.feature_max_grid_hours + 24})
    features = build_feature_run(runs, settings=feature_settings, as_of=cutoff, start=origin_start, end=build_end)
    feature_content = features.model_dump(mode="json", exclude={"run_id"})
    features = features.model_copy(update={"run_id": str(uuid5(NAMESPACE_URL, "agentweather:features:v1:" + _digest(feature_content)))})
    assumptions = sorted({
        f"{item.manifest.origin}: historical availability assumed {item.manifest.assumed_delay_seconds:g}s after measurement"
        for item in imports if item.manifest.availability_policy == "assumed_delay"
    })
    dataset = build_targets(features, as_of=cutoff, start=origin_start, end=origin_end,
                            rain_event_threshold_mm=settings.rain_event_threshold_mm,
                            availability_assumptions=assumptions)
    dataset = _artifact_dataset(dataset)
    directory = output_dir or settings.data_dir
    secrets = credential_values(settings)
    created, reused = _persist_raw(runs, directory / "raw", secrets)
    partition = cutoff.strftime("%Y/%m/%d")
    feature_path = directory / "features" / mode / partition / f"{features.run_id}.json"
    target_path = directory / "targets" / mode / partition / f"{dataset.dataset_id}.json"
    feature_created = _publish(features.model_dump(mode="json"), feature_path, secrets)
    target_created = _publish(dataset.model_dump(mode="json"), target_path, secrets)
    manifest_path = directory / "backfills" / mode / partition / f"{dataset.dataset_id}.json"
    provenance = {
        "schema_version": 1, "dataset_id": dataset.dataset_id, "city": settings.city, "mode": mode,
        "as_of": cutoff.isoformat(), "feature_start": origin_start.isoformat(), "feature_end": origin_end.isoformat(),
        "archives": [{"archive_id": item.archive_id, "manifest": item.manifest.model_dump(mode="json", exclude={"downloaded_at", "records_file"})}
                     for item in imports],
        "feature_file": str(feature_path.resolve()), "target_file": str(target_path.resolve()),
    }
    _publish(provenance, manifest_path, secrets, archive_provenance=True)
    imported_at = utc(clock())
    audit_path = directory / "backfills" / mode / "audit" / f"{imported_at.strftime('%Y%m%dT%H%M%SZ')}_{uuid4()}.json"
    _publish({"dataset_id": dataset.dataset_id, "imported_at": imported_at.isoformat(),
              "archive_ids": [item.archive_id for item in imports], "raw_events_created": created,
              "raw_events_reused": reused, "feature_created": feature_created,
              "target_created": target_created,
              "archives": [{"archive_id": item.archive_id, "imported_at": item.imported_at.isoformat(),
                            "manifest": item.manifest.model_dump(mode="json"),
                            "input_record_count": item.input_record_count,
                            "duplicate_count": item.duplicate_count} for item in imports]}, audit_path, secrets)
    summary = dataset.summary()
    # This status describes metric coverage, not training sufficiency or accuracy.
    status = "ok" if summary["row_count"] and all(summary["label_counts"].values()) else "partial"
    return redact({"status": status, **summary, "raw_events_created": created, "raw_events_reused": reused,
                   "feature_created": feature_created, "target_created": target_created,
                   "feature_row_count": len(features.rows), "feature_count": len(features.rows[0].features) if features.rows else 0,
                   "feature_file": str(feature_path.resolve()), "target_file": str(target_path.resolve()),
                   "provenance_file": str(manifest_path.resolve()),
                   "import_audit_file": str(audit_path.resolve()),
                   "imported_at": imported_at.isoformat()}, secrets)


def targets_from_snapshots(
    input_dir: Path,
    *,
    settings: Settings,
    mode: str,
    output_dir: Path | None = None,
    as_of: datetime | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> tuple[TargetDataset, Path, Path]:
    """Build exact targets from already normalized collection snapshots."""
    from agentweather.backfill.targets import build_targets
    runs = load_collection_runs(input_dir, mode=mode)
    cutoff = utc(as_of) if as_of is not None else max(run.finished_at for run in runs)
    build_end = min(utc(end, hour_boundary=True) + timedelta(hours=24), floor_hour(cutoff)) if end else None
    feature_settings = settings.model_copy(update={"feature_max_grid_hours": settings.feature_max_grid_hours + 24})
    features = build_feature_run(runs, settings=feature_settings, as_of=cutoff, start=start, end=build_end)
    content = features.model_dump(mode="json", exclude={"run_id"})
    features = features.model_copy(update={"run_id": str(uuid5(NAMESPACE_URL, "agentweather:features:v1:" + _digest(content)))})
    dataset = build_targets(features, as_of=cutoff, start=start, end=end,
                            rain_event_threshold_mm=settings.rain_event_threshold_mm,
                            availability_assumptions=_availability_assumptions(runs))
    if len(dataset.rows) > settings.feature_max_grid_hours:
        raise ValueError("Requested origin range exceeds feature_max_grid_hours.")
    dataset = _artifact_dataset(dataset)
    directory = output_dir or settings.data_dir
    feature_path = directory / "features" / mode / cutoff.strftime("%Y/%m/%d") / f"{features.run_id}.json"
    target_path = directory / "targets" / mode / cutoff.strftime("%Y/%m/%d") / f"{dataset.dataset_id}.json"
    _publish(features.model_dump(mode="json"), feature_path, credential_values(settings))
    _publish(dataset.model_dump(mode="json"), target_path, credential_values(settings))
    return dataset, target_path, feature_path
