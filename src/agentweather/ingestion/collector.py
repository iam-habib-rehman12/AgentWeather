"""Collect independent provider records; never fabricate an hourly fused row."""

from datetime import datetime, timezone
import json
from math import asin, cos, isfinite, radians, sin, sqrt
from pathlib import Path
from typing import Callable
from uuid import uuid4

from pydantic import AwareDatetime, TypeAdapter, ValidationError

from agentweather.config import Settings
from agentweather.ingestion.errors import FetchError, ParseError
from agentweather.ingestion.models import CollectionRecord, CollectionRun, FetchResponse, Source
from agentweather.ingestion.redaction import redact


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def credential_values(settings: Settings) -> tuple[str, ...]:
    return tuple(value.get_secret_value() for value in
                 (settings.openweather_api_key, settings.aqicn_api_token) if value is not None)


def _reject_nonfinite(value: str):
    raise ValueError("Non-finite values are not valid JSON.")


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError("Non-finite values are not valid JSON.")
    return number


def _request(settings: Settings, source: Source) -> tuple[str, dict, str | None]:
    coordinates = {"lat": settings.latitude, "lon": settings.longitude}
    if source == "aqicn":
        feed = f"@{settings.aqicn_station_id}" if settings.aqicn_station_id else (
            f"geo:{settings.latitude};{settings.longitude}"
        )
        token = settings.aqicn_api_token
        return f"https://api.waqi.info/feed/{feed}/", {
            "token": token.get_secret_value() if token else None,
        }, None if token else "AQICN_API_TOKEN"
    key = settings.openweather_api_key
    coordinates["appid"] = key.get_secret_value() if key else None
    if source == "openweather_weather":
        coordinates["units"] = "metric"
    path = "weather" if source == "openweather_weather" else "air_pollution"
    return f"https://api.openweathermap.org/data/2.5/{path}", coordinates, None if key else "OPENWEATHER_API_KEY"


def _fixture_response(directory: Path, source: Source, received_at: datetime) -> FetchResponse:
    try:
        payload = json.loads((directory / f"{source}.json").read_text(encoding="utf-8"),
                             parse_constant=_reject_nonfinite, parse_float=_finite_json_float)
    except (OSError, ValueError):
        raise FetchError("fixture_unavailable", "Fixture file is missing, unreadable or invalid JSON.") from None
    if not isinstance(payload, dict):
        raise FetchError("invalid_json_shape", "Fixture JSON must be an object.")
    return FetchResponse(payload=payload, received_at=received_at, http_status=200, attempts=[])


def _replay_clock(directory: Path) -> datetime:
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("kind") != "synthetic_test_fixtures":
            raise ValueError("invalid fixture provenance")
        return TypeAdapter(AwareDatetime).validate_python(manifest["received_at"]).astimezone(timezone.utc)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("Fixture manifest must label synthetic_test_fixtures and contain an aware received_at.") from None


def _distance_km(latitude: float, longitude: float, other_latitude: float, other_longitude: float) -> float:
    delta_lat, delta_lon = radians(other_latitude - latitude), radians(other_longitude - longitude)
    value = sin(delta_lat / 2) ** 2 + cos(radians(latitude)) * cos(radians(other_latitude)) * sin(delta_lon / 2) ** 2
    return 6371 * 2 * asin(sqrt(min(1, max(0, value))))


def collect(
    settings: Settings,
    *,
    transport=None,
    fixture_dir: Path | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> CollectionRun:
    """Collect weather, pollutant concentrations and station AQI independently.

    Fixture mode uses an explicit replay clock, requires no credentials and never
    calls HTTP. Live failures produce records without erasing successful sources.
    Both modes retain provider timing and raw payloads for Module 3.
    """
    from agentweather.ingestion.parsers import parse_aqicn, parse_openweather_air, parse_openweather_weather

    secrets = credential_values(settings)
    if fixture_dir is None and transport is None and secrets:
        from agentweather.ingestion.transport import JsonTransport
        with JsonTransport(
            timeout_seconds=settings.request_timeout_seconds,
            max_attempts=settings.request_max_attempts,
            backoff_seconds=settings.request_backoff_seconds,
            max_retry_delay_seconds=settings.request_max_retry_delay_seconds,
            clock=clock,
        ) as live_transport:
            return collect(settings, transport=live_transport, clock=clock)

    mode = "fixtures" if fixture_dir is not None else "live"
    started = _replay_clock(fixture_dir) if fixture_dir is not None else clock()
    if started.tzinfo is None or started.utcoffset() is None:
        raise ValueError("Collection clock must be timezone-aware.")
    started = started.astimezone(timezone.utc)
    run_id = str(uuid4())
    records = []
    parsers = {"openweather_weather": parse_openweather_weather,
               "openweather_air": parse_openweather_air, "aqicn": parse_aqicn}
    for source in parsers:
        endpoint, parameters, missing = _request(settings, source)
        values = dict(run_id=run_id, city=settings.city, source=source, mode=mode,
                      received_at=started if mode == "fixtures" else clock(), endpoint=endpoint,
                      request_parameters=redact(parameters, secrets))
        if missing and mode == "live":
            records.append(CollectionRecord(**values, status="error", error_code="missing_credentials",
                                            message=f"Configure {missing} in .env or service secrets."))
            continue
        try:
            response = _fixture_response(fixture_dir, source, started) if fixture_dir is not None else (
                transport.get_json(endpoint, parameters, secrets=secrets)
            )
            values.update(received_at=response.received_at, payload=redact(response.payload, secrets),
                          attempts=[attempt.model_copy(update=redact(attempt.model_dump(), secrets))
                                    for attempt in response.attempts])
            parser_parameters = {"city": settings.city, "received_at": response.received_at}
            if source == "aqicn":
                parser_parameters["aqi_standard"] = settings.aqicn_aqi_standard
            observation = parsers[source](values["payload"], **parser_parameters)
            age = (observation.received_at - observation.source_observed_at).total_seconds()
            values.update(observation=observation, source_age_seconds=age)
            status, error_code, message = "ok", None, None
            if age < 0:
                status, error_code, message = "error", "future_timestamp", "Provider timestamp is after receipt time."
            elif age > settings.source_max_age_seconds:
                status, error_code, message = "stale", "stale_source", "Provider reading exceeds the configured age limit."
            if observation.latitude is None or observation.longitude is None:
                status, error_code, message = "error", "location_missing", "Provider location is missing; city coverage is unverified."
            else:
                distance = _distance_km(settings.latitude, settings.longitude, observation.latitude, observation.longitude)
                values["station_distance_km"] = round(distance, 3)
                if distance > settings.max_station_distance_km:
                    status, error_code, message = "error", "location_mismatch", "Provider location is outside the configured city radius."
            if source == "aqicn":
                if observation.station_id is None:
                    status, error_code, message = "error", "station_id_missing", "AQICN station identity is unavailable."
                elif settings.aqicn_station_id and observation.station_id != str(settings.aqicn_station_id):
                    status, error_code, message = "error", "station_mismatch", "AQICN returned a different station from the pinned ID."
            records.append(CollectionRecord(**values, status=status, error_code=error_code, message=message))
        except FetchError as exc:
            attempts = [attempt.model_copy(update=redact(attempt.model_dump(), secrets)) for attempt in exc.attempts]
            if attempts:
                values.update(received_at=attempts[-1].received_at, attempts=attempts, payload=attempts[-1].payload)
            records.append(CollectionRecord(**values, status="error", error_code=exc.code, message=redact(exc.message, secrets)))
        except ParseError as exc:
            records.append(CollectionRecord(**values, status="error", error_code=exc.code, message=redact(exc.message, secrets)))
        except ValidationError:
            records.append(CollectionRecord(**values, status="error", error_code="invalid_observation",
                                            message="Provider observation failed unit or timestamp validation."))
    finished = started if mode == "fixtures" else clock().astimezone(timezone.utc)
    return CollectionRun(run_id=run_id, city=settings.city, mode=mode, started_at=started,
                         finished_at=finished, records=records)

