"""Download historical pollutant data without inventing historical availability.

The endpoint's documented source times are preserved. Its original publication
times are not supplied, so every archive explicitly records the caller's assumed
delay. Download receipt times and full request attempts remain separate audit data.
"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp, NamedTemporaryFile

from agentweather.backfill.models import ArchiveManifest, ArchiveRecord
from agentweather.config import Settings
from agentweather.ingestion.errors import FetchError, ParseError
from agentweather.ingestion.models import RequestAttempt
from agentweather.ingestion.parsers import parse_openweather_air
from agentweather.ingestion.redaction import redact
from agentweather.ingestion.transport import JsonTransport

ENDPOINT = "https://api.openweathermap.org/data/2.5/air_pollution/history"
DOCUMENTATION = "https://openweathermap.org/api/air-pollution"
FIRST_SUPPORTED_TIME = datetime(2020, 11, 27, tzinfo=timezone.utc)
DAY = timedelta(hours=24)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime, *, aligned: bool = False) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Historical timestamps must be timezone-aware.")
    value = value.astimezone(timezone.utc)
    if aligned and (value.minute or value.second or value.microsecond):
        raise ValueError("Historical request bounds must be UTC hour boundaries.")
    return value


def _source_time(entry: dict) -> datetime:
    try:
        value = entry["dt"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0 or not seconds.is_integer():
            raise ValueError
        return datetime.fromtimestamp(seconds, timezone.utc)
    except (KeyError, ValueError, OverflowError, OSError):
        raise ValueError("Historical response contains an invalid source timestamp.") from None


def _serialize(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _write_file(path: Path, content: str):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())


def _existing_matches(target: Path, identity: dict, records_text: str) -> bool:
    try:
        existing = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        existing.pop("downloaded_at", None)
        # Downloader deliberately leaves defaults explicit, including records_file.
        return existing == identity and (target / "records.jsonl").read_text(encoding="utf-8") == records_text
    except (OSError, ValueError, AttributeError):
        return False


def _append_audit(target: Path, audit: dict):
    """Retain each distinct repeat download without replacing the original audit."""
    content = _serialize(audit) + "\n"
    original = target / "audit.json"
    if original.exists() and original.read_text(encoding="utf-8") == content:
        return
    digest = sha256(content.encode("utf-8")).hexdigest()
    destination = target / f"audit-{digest}.json"
    if destination.exists():
        if destination.read_text(encoding="utf-8") != content:
            raise FileExistsError("Existing history audit does not match its identity.")
        return
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.read_text(encoding="utf-8") != content:
                raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _publish(output_dir: Path, manifest: ArchiveManifest, records: list[ArchiveRecord], audit: dict) -> Path:
    identity = manifest.model_dump(mode="json", exclude={"downloaded_at"})
    records_text = "".join(_serialize(record.model_dump(mode="json", exclude_none=True)) + "\n" for record in records)
    digest = sha256((_serialize(identity) + "\n" + records_text).encode("utf-8")).hexdigest()
    root = output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"openweather-air-history-{digest}"
    if not target.resolve().is_relative_to(root):
        raise ValueError("Historical archive destination is outside the output directory.")
    if target.exists():
        if _existing_matches(target, identity, records_text):
            _append_audit(target, audit)
            return target
        raise FileExistsError("Existing historical archive does not match its content identity.")
    staging = Path(mkdtemp(prefix=".air-history-", dir=root))
    filenames = ("manifest.json", "records.jsonl", "audit.json")
    try:
        _write_file(staging / "manifest.json", _serialize(manifest.model_dump(mode="json")) + "\n")
        _write_file(staging / "records.jsonl", records_text)
        _write_file(staging / "audit.json", _serialize(audit) + "\n")
        try:
            os.rename(staging, target)
        except OSError:
            # A concurrent identical download may already have published this ID.
            if target.exists() and _existing_matches(target, identity, records_text):
                _append_audit(target, audit)
                return target
            raise
        return target
    finally:
        # Only remove this operation's three known staging files, never recurse.
        if staging.exists() and staging.resolve().is_relative_to(root) and staging.name.startswith(".air-history-"):
            for name in filenames:
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()


def _download(settings, start, end, output_dir, delay, transport, downloaded_at, secrets):
    records_by_content = {}
    audit_chunks = []
    previous_attempts = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + DAY, end)
        parameters = {
            "lat": settings.latitude, "lon": settings.longitude,
            "start": int(chunk_start.timestamp()), "end": int(chunk_end.timestamp()),
            "appid": settings.openweather_api_key.get_secret_value(),
        }
        try:
            response = transport.get_json(ENDPOINT, parameters, secrets=secrets)
        except FetchError as exc:
            failures = [RequestAttempt.model_validate(redact(attempt.model_dump(), secrets)) for attempt in exc.attempts]
            raise FetchError(exc.code, redact(exc.message, secrets), previous_attempts + failures) from None
        previous_attempts.extend(RequestAttempt.model_validate(redact(attempt.model_dump(), secrets)) for attempt in response.attempts)
        payload = redact(response.payload, secrets)
        code = payload.get("cod")
        if code is not None and (isinstance(code, bool) or str(code) != "200"):
            raise ValueError("OpenWeather reported an historical API error.")
        entries = payload.get("list")
        if not isinstance(entries, list):
            raise ValueError("Historical response has no observation list.")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Historical response contains an invalid observation entry.")
            measured = _source_time(entry)
            # API end inclusion is unspecified. Enforce this module's [start,end)
            # contract locally; repeated chunk-boundary records collapse by content.
            if not start <= measured < end:
                continue
            record_payload = {"coord": payload.get("coord"), "list": [entry]}
            try:
                observation = parse_openweather_air(record_payload, city=settings.city, received_at=response.received_at)
            except ParseError:
                raise ValueError("Historical response cannot be normalized by the air-pollution parser.") from None
            if observation.latitude is None or observation.longitude is None:
                raise ValueError("Historical response is missing source coordinates.")
            record = ArchiveRecord(source="openweather_air", payload=record_payload)
            encoded = _serialize(record.model_dump(mode="json", exclude_none=True))
            records_by_content[encoded] = (measured, record)
        audit_chunks.append({
            "endpoint": ENDPOINT, "request_parameters": redact(parameters, secrets),
            "received_at": response.received_at.isoformat(), "payload": payload,
            "attempts": redact([attempt.model_dump(mode="json") for attempt in response.attempts], secrets),
        })
        chunk_start = chunk_end
    if not records_by_content:
        raise ValueError("No historical observations were returned for the requested interval.")
    ordered = [record for _, record in sorted(records_by_content.values(), key=lambda item: (item[0], _serialize(item[1].model_dump(mode="json"))))]
    manifest = ArchiveManifest(
        kind="historical_archive", format="provider_payloads", city=settings.city,
        description="OpenWeather historical pollutant observations; original publication time is unknown and reconstructed using an explicit delay assumption.",
        origin=DOCUMENTATION, availability_policy="assumed_delay", assumed_delay_seconds=delay,
        downloaded_at=downloaded_at,
    )
    audit = redact({
        "schema_version": 1, "downloaded_at": downloaded_at.isoformat(),
        "start": start.isoformat(), "end_exclusive": end.isoformat(),
        "availability_policy": "assumed_delay", "assumed_delay_seconds": delay,
        "historical_availability_verified": False,
        "coverage": "pollutant concentrations and OpenWeather ordinal AQI only",
        "chunks": audit_chunks,
    }, secrets)
    return _publish(output_dir, manifest, ordered, audit)


def fetch_air_history(
    settings: Settings,
    *,
    start: datetime,
    end: datetime,
    output_dir: Path,
    assumed_delay_seconds: float,
    transport=None,
    clock=utc_now,
) -> Path:
    """Download an end-exclusive historical interval in at-most-24-hour calls.

    An explicit delay is required because downloads do not establish when these
    measurements were originally published. The archive is compatible with the
    Module 4 importer, which records that assumption rather than treating it as
    known receipt time. No complete archive is published after a failed request.
    """
    start, end, downloaded_at = _utc(start, aligned=True), _utc(end, aligned=True), _utc(clock())
    if start < FIRST_SUPPORTED_TIME:
        raise ValueError("Air-pollution history is documented from 27 November 2020.")
    if start >= end:
        raise ValueError("Historical start must be before exclusive end.")
    if end > downloaded_at.replace(minute=0, second=0, microsecond=0):
        raise ValueError("Historical end must not be after the current UTC hour.")
    if isinstance(assumed_delay_seconds, bool) or not isinstance(assumed_delay_seconds, (int, float)) or (
        not math.isfinite(assumed_delay_seconds) or assumed_delay_seconds < 0
    ):
        raise ValueError("An explicit finite nonnegative historical availability delay is required.")
    if settings.openweather_api_key is None:
        raise FetchError("missing_credentials", "Configure OPENWEATHER_API_KEY before fetching historical data.")
    output_dir = Path(output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError("Historical output path must be a directory.")
    secrets = tuple(value.get_secret_value() for value in (settings.openweather_api_key, settings.aqicn_api_token) if value is not None)
    if transport is None:
        with JsonTransport(
            timeout_seconds=settings.request_timeout_seconds,
            max_attempts=settings.request_max_attempts,
            backoff_seconds=settings.request_backoff_seconds,
            max_retry_delay_seconds=settings.request_max_retry_delay_seconds,
            clock=clock,
        ) as owned:
            return _download(settings, start, end, output_dir, assumed_delay_seconds, owned, downloaded_at, secrets)
    return _download(settings, start, end, output_dir, assumed_delay_seconds, transport, downloaded_at, secrets)
