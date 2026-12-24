"""Turn saved collection runs into versioned feature snapshots."""

from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from uuid import UUID

from pydantic import ValidationError

from agentweather.config import Settings
from agentweather.features.engineering import engineer_hours
from agentweather.features.fusion import floor_hour, fuse_records, utc
from agentweather.features.models import FeatureRun
from agentweather.ingestion.models import CollectionRun
from agentweather.ingestion.redaction import redact


def _reject_nonfinite(value: str):
    raise ValueError("Non-finite JSON values are invalid.")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON values are invalid.")
    return number


def load_collection_runs(directory: Path, *, mode: str) -> list[CollectionRun]:
    """Fail explicitly on corrupt or mixed-mode input; never reinterpret fixtures."""
    if mode not in {"live", "fixtures"}:
        raise ValueError("Mode must be live or fixtures.")
    if not directory.is_dir():
        raise ValueError("Input directory does not exist.")
    paths = sorted(directory.rglob("*.json"))
    if not paths:
        raise ValueError("No collection snapshots found. Run collect first.")
    runs = []
    for path in paths:
        try:
            document = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite, parse_float=_finite_float)
            if not isinstance(document, dict) or document.get("schema_version") != 1:
                raise ValueError("Unsupported collection snapshot schema.")
            content = {key: value for key, value in document.items() if key not in {"schema_version", "status"}}
            run = CollectionRun.model_validate(content)
            if document.get("status") != run.status:
                raise ValueError("Snapshot status does not match its records.")
        except (OSError, ValueError, ValidationError):
            raise ValueError("An input file is not a valid Module 2 collection snapshot.") from None
        if run.mode != mode or any(record.mode != mode for record in run.records):
            raise ValueError("Input mode mismatch. Select a directory containing only the requested live or fixture mode.")
        runs.append(run)
    return runs


def build_feature_run(
    runs: list[CollectionRun],
    *,
    settings: Settings,
    as_of: datetime | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> FeatureRun:
    if not runs:
        raise ValueError("At least one collection run is required.")
    modes = {run.mode for run in runs}
    if len(modes) != 1:
        raise ValueError("Live and fixture runs must not be mixed.")
    mode = next(iter(modes))
    as_of = as_of if as_of is not None else max(run.finished_at for run in runs)
    records = [record for run in runs for record in run.records]
    warmup_hours = 23
    fusion_settings = settings
    fusion_start = start
    if start is not None:
        start = utc(start, hour_boundary=True)
        cutoff = utc(as_of)
        end_hour = utc(end, hour_boundary=True) if end is not None else floor_hour(cutoff)
        if end_hour < start or end_hour > floor_hour(cutoff):
            raise ValueError("Requested range must satisfy start <= end <= as_of hour.")
        if int((end_hour - start).total_seconds() / 3600) + 1 > settings.feature_max_grid_hours:
            raise ValueError("Requested hourly grid exceeds feature_max_grid_hours.")
        try:
            fusion_start = start - timedelta(hours=warmup_hours)
        except OverflowError:
            fusion_start = start
        fusion_settings = settings.model_copy(update={"feature_max_grid_hours": settings.feature_max_grid_hours + warmup_hours})
    hours, exclusions = fuse_records(records, settings=fusion_settings, mode=mode, as_of=as_of, start=fusion_start, end=end)
    rows = engineer_hours(hours, timezone_name=settings.timezone, rolling_windows=(3, 6, 24))
    if start is not None:
        rows = [row for row in rows if row.hour >= start]
    return FeatureRun(run_id=str(uuid4()), city=settings.city, mode=mode, as_of=as_of,
                      timezone=settings.timezone, rows=rows, input_record_count=len(records),
                      excluded_records=exclusions, policy={
                          "feature_cutoff": "source timestamp and receipt timestamp <= row hour",
                          "observation_cutoff": "received by run as_of; last sample in (hour-1h, hour]",
                          "max_carry_hours": settings.feature_max_carry_hours,
                          "effective_carry_hours": min(settings.feature_max_carry_hours, settings.source_max_age_seconds / 3600),
                          "interval_metrics": "precipitation and rain probability require exact hour; never carried",
                          "rolling_windows_hours": [3, 6, 24],
                          "range_warmup_hours": warmup_hours,
                          "observations_imputed": "never",
                          "source_priority": "OpenWeather weather before AQICN for same-hour weather; AQICN for verified AQI",
                      })


def save_feature_run(run: FeatureRun, directory: Path, *, secrets: tuple[str, ...] = ()) -> Path:
    # UUIDs are generated by the builder; validate filename safety for library callers.
    if str(UUID(run.run_id)) != run.run_id:
        raise ValueError("Feature run ID must be a canonical UUID.")
    target_dir = directory / run.mode / run.as_of.strftime("%Y/%m/%d")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{run.as_of.strftime('%Y%m%dT%H%M%SZ')}_{run.run_id}.json"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target_dir, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(redact(run.model_dump(mode="json"), secrets), file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
