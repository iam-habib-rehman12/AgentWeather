"""Validate historical archives and reuse the provider/feature data contracts.

Original availability is explicit. Import time is never substituted for a
historical publication time or silently backdated to a measurement timestamp.
"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Callable
from uuid import NAMESPACE_URL, uuid5

from pydantic import ValidationError

from agentweather.backfill.models import ArchiveImport, ArchiveManifest, ArchiveRecord
from agentweather.config import Settings
from agentweather.features.fusion import utc
from agentweather.ingestion.collector import _distance_km, credential_values
from agentweather.ingestion.errors import ParseError
from agentweather.ingestion.models import CollectionRecord, CollectionRun, ProviderObservation
from agentweather.ingestion.parsers import parse_aqicn, parse_openweather_air, parse_openweather_weather
from agentweather.ingestion.redaction import redact
from agentweather.metrics import METRIC_SPECS, Metric


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _reject_constant(value: str):
    raise ValueError("Non-finite JSON numbers are invalid.")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON numbers are invalid.")
    return number


def _json(text: str):
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)


def _stable_id(value: dict) -> str:
    content = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return str(uuid5(NAMESPACE_URL, "agentweather:historical:v1:" + sha256(content.encode()).hexdigest()))


def _availability(record: ArchiveRecord, manifest: ArchiveManifest, measured_at: datetime) -> datetime:
    if manifest.availability_policy == "recorded":
        if record.available_at is None:
            raise ValueError("Recorded historical availability requires available_at on every record.")
        available = record.available_at
    else:
        if record.available_at is not None:
            raise ValueError("Assumed availability must not also supply a recorded available_at.")
        try:
            available = measured_at + timedelta(seconds=manifest.assumed_delay_seconds)
        except (OverflowError, TypeError):
            raise ValueError("Assumed historical delay is outside the supported date range.") from None
    if available < measured_at:
        raise ValueError("Historical availability must not precede the measurement.")
    return available


def _canonical(record: ArchiveRecord, manifest: ArchiveManifest, imported_at: datetime) -> ProviderObservation:
    if record.source != "historical_archive" or record.payload is not None or record.observed_at is None:
        raise ValueError("Canonical archive records require historical_archive source and observed_at, without a provider payload.")
    measured_at = utc(record.observed_at, hour_boundary=True)
    for metric in record.measurements:
        if manifest.units.get(metric) != METRIC_SPECS[metric].unit:
            raise ValueError("Canonical archive units must match every supplied metric's documented units.")
    if record.measurements.get(Metric.AQI) is not None and manifest.aqi_standard != "US_EPA":
        raise ValueError("Canonical archive AQI requires an explicitly verified US EPA scale.")
    available = _availability(record, manifest, measured_at)
    values = {metric: None for metric in Metric}
    values.update(record.measurements)
    return ProviderObservation(
        source="historical_archive", city=manifest.city, source_observed_at=measured_at,
        received_at=available, measurements=values, aqi_standard=manifest.aqi_standard,
        latitude=record.latitude, longitude=record.longitude, station_id=record.station_id,
        station_name=manifest.origin,
    )


def _provider(record: ArchiveRecord, manifest: ArchiveManifest, imported_at: datetime) -> ProviderObservation:
    parsers = {"openweather_weather": parse_openweather_weather,
               "openweather_air": parse_openweather_air, "aqicn": parse_aqicn}
    if record.source not in parsers or record.payload is None or record.measurements:
        raise ValueError("Provider archives require a supported source and payload, without canonical measurement overrides.")
    kwargs = {"city": manifest.city, "received_at": imported_at}
    if record.source == "aqicn":
        kwargs["aqi_standard"] = manifest.aqi_standard
    observation = parsers[record.source](record.payload, **kwargs)
    if record.observed_at is not None and record.observed_at != observation.source_observed_at:
        raise ValueError("Declared archive timestamp does not match the provider payload.")
    for field in ("latitude", "longitude", "station_id"):
        declared = getattr(record, field)
        if declared is not None and declared != getattr(observation, field):
            raise ValueError("Declared archive location or station does not match the provider payload.")
    available = _availability(record, manifest, observation.source_observed_at)
    return observation.model_copy(update={"received_at": available})


def load_archive(
    directory: Path,
    *,
    settings: Settings,
    clock: Callable[[], datetime] = _utc_now,
) -> ArchiveImport:
    """Return validated stable events; this function writes nothing and calls no API.

    Exact duplicate events collapse, while differing receipt/content revisions
    remain distinct. Synthetic archive mode is determined by its manifest and
    cannot be relabelled as live with a caller option.
    """
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError("Archive directory does not exist.")
    imported_at = utc(clock())
    secrets = credential_values(settings)
    try:
        manifest_data = redact(_json((directory / "manifest.json").read_text(encoding="utf-8")), secrets)
        manifest = ArchiveManifest.model_validate(manifest_data)
    except (OSError, ValueError, ValidationError):
        raise ValueError("Archive manifest is missing or invalid; provenance and availability policy are required.") from None
    if any(not value.strip() for value in (manifest.city, manifest.description, manifest.origin)):
        raise ValueError("Archive city, description and origin must not be blank.")
    if manifest.city != settings.city:
        raise ValueError("Archive city must match the configured city.")
    records_path = (directory / manifest.records_file).resolve()
    if records_path == directory or not records_path.is_relative_to(directory):
        raise ValueError("Archive records_file must resolve inside its archive directory.")
    try:
        lines = records_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        raise ValueError("Archive records file is missing or unreadable.") from None
    events, count = {}, 0
    mode = "fixtures" if manifest.kind == "synthetic_test_archive" else "live"
    # Download/import times do not change an observation event's stable identity.
    provenance = manifest.model_dump(mode="json", exclude={"downloaded_at", "records_file"})
    for line in lines:
        if not line.strip():
            continue
        count += 1
        try:
            document = redact(_json(line), secrets)
            if isinstance(document, dict) and isinstance(document.get("measurements"), dict):
                if any(isinstance(value, bool) for value in document["measurements"].values()):
                    raise ValueError("Boolean values are not metric observations.")
            record = ArchiveRecord.model_validate(document)
            observation = _canonical(record, manifest, imported_at) if manifest.format == "canonical_observations" else (
                _provider(record, manifest, imported_at)
            )
            if observation.source_observed_at > imported_at or observation.received_at > imported_at:
                raise ValueError("Historical archive events must not be dated after import time.")
            if observation.latitude is None or observation.longitude is None:
                raise ValueError("Historical observations require explicit geographic coverage.")
            distance = _distance_km(settings.latitude, settings.longitude, observation.latitude, observation.longitude)
            if distance > settings.max_station_distance_km:
                raise ValueError("Historical observation location is outside the configured city radius.")
            if record.source == "aqicn":
                if observation.station_id is None:
                    raise ValueError("AQICN archive observations require a station identity.")
                if settings.aqicn_station_id and observation.station_id != str(settings.aqicn_station_id):
                    raise ValueError("AQICN archive station does not match the configured pinned station.")
        except (ValueError, ValidationError, ParseError, TypeError, OverflowError):
            raise ValueError("Archive record is invalid; check timestamps, availability, units, source, location and values.") from None
        warnings = list(observation.warnings)
        if manifest.availability_policy == "assumed_delay":
            warnings.append("historical_availability_assumed")
        age = (observation.received_at - observation.source_observed_at).total_seconds()
        if age > settings.source_max_age_seconds:
            warnings.append("historical_delayed_publication")
        observation = observation.model_copy(update={"warnings": warnings})
        payload = {"archive_record": record.model_dump(mode="json"), "archive_provenance": provenance}
        identity = {"observation": observation.model_dump(mode="json"), "payload": payload, "mode": mode}
        event_id = _stable_id(identity)
        collection_record = CollectionRecord(
            run_id=event_id, source=record.source, city=manifest.city, mode=mode, status="ok",
            received_at=observation.received_at, endpoint="archive://historical-observations",
            request_parameters={"format": manifest.format, "availability_policy": manifest.availability_policy},
            payload=payload, observation=observation, source_age_seconds=age, station_distance_km=round(distance, 3),
        )
        events[event_id] = CollectionRun(
            run_id=event_id, city=manifest.city, mode=mode, started_at=observation.received_at,
            finished_at=observation.received_at, records=[collection_record],
        )
    if not count:
        raise ValueError("Archive contains no observation records.")
    ordered = sorted(events.values(), key=lambda run: (run.records[0].observation.source_observed_at,
                                                      run.finished_at, run.records[0].source, run.run_id))
    archive_id = _stable_id({"provenance": provenance, "event_ids": sorted(events)})
    return ArchiveImport(archive_id=archive_id, manifest=manifest, imported_at=imported_at,
                         runs=ordered, input_record_count=count, duplicate_count=count - len(events))
