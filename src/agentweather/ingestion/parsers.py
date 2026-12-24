"""Provider-specific parsing without time alignment or invented observations.

The collector stores the complete sanitized JSON alongside these parsed values.
Optional corrupt fields are marked unavailable while useful fields survive.
"""

from datetime import datetime, timezone
import math
import re
from typing import Any

from agentweather.ingestion.errors import ParseError
from agentweather.ingestion.models import ProviderObservation
from agentweather.metrics import Metric


def _root(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ParseError("invalid_payload", "Provider response must be a JSON object.")
    return payload


def _object(value: Any, label: str, warnings: list[str], *, required: bool = False) -> dict:
    if isinstance(value, dict):
        return value
    if required:
        raise ParseError("invalid_payload", "Provider response is missing a required data object.")
    if value is not None:
        warnings.append(f"invalid_{label}")
    return {}


def _number(value: Any, label: str, warnings: list[str], *, minimum: float | None = None,
            maximum: float | None = None, integer: bool = False) -> float | None:
    if value is None or (isinstance(value, str) and value.strip().casefold() in {"", "-", "n/a", "null"}):
        return None
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError
        number = float(value)
        if not math.isfinite(number) or (minimum is not None and number < minimum):
            raise ValueError
        if (maximum is not None and number > maximum) or (integer and not number.is_integer()):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        warnings.append(f"invalid_{label}")
        return None
    return number


def _epoch(value: Any) -> datetime:
    if value is None:
        raise ParseError("missing_timestamp", "Provider response has no source timestamp.")
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError
        return datetime.fromtimestamp(seconds, timezone.utc)
    except (ValueError, TypeError, OverflowError, OSError):
        raise ParseError("invalid_timestamp", "Provider source timestamp is invalid.") from None


def _valid_offset(value: str) -> bool:
    match = re.fullmatch(r"[+-](\d{2}):?(\d{2})", value)
    # datetime.fromisoformat normalizes e.g. +05:99 rather than rejecting it.
    return match is not None and int(match[1]) < 24 and int(match[2]) < 60


def _aqicn_timestamp(value: Any) -> datetime:
    if not isinstance(value, dict):
        raise ParseError("missing_timestamp", "Provider response has no source timestamp.")
    if value.get("iso") is not None:
        iso = value["iso"]
        try:
            if not isinstance(iso, str):
                raise ValueError
            if not iso.endswith("Z"):
                offset_match = re.search(r"([+-]\d{2}:?\d{2})$", iso)
                if offset_match is None or not _valid_offset(offset_match[1]):
                    raise ValueError
            timestamp = datetime.fromisoformat(iso.replace("Z", "+00:00"))
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError
            return timestamp.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            raise ParseError("invalid_timestamp", "Provider source timestamp must include a valid timezone.") from None
    if value.get("s") is None:
        # time.v is not used: its timezone semantics are not explicit enough.
        raise ParseError("missing_timestamp", "Provider response has no explicit source timestamp.")
    try:
        local, offset = value["s"], value.get("tz")
        if not isinstance(local, str) or not isinstance(offset, str):
            raise ValueError
        if not _valid_offset(offset):
            raise ValueError
        timestamp = datetime.fromisoformat(local)
        if timestamp.tzinfo is not None:
            raise ValueError
        timestamp = datetime.fromisoformat(local + offset)
        return timestamp.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        raise ParseError("invalid_timestamp", "Provider source timestamp must include a valid timezone.") from None


def _coordinates(value: Any, warnings: list[str]) -> tuple[float | None, float | None]:
    if isinstance(value, dict):
        lat, lon = value.get("lat"), value.get("lon")
    elif isinstance(value, list) and len(value) == 2:
        lat, lon = value
    else:
        lat, lon = None, None
    latitude = _number(lat, "latitude", warnings, minimum=-90, maximum=90)
    longitude = _number(lon, "longitude", warnings, minimum=-180, maximum=180)
    if latitude is None or longitude is None:
        warnings.append("location_missing")
    return latitude, longitude


def _text(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def _check_openweather_status(payload: dict) -> None:
    code = payload.get("cod")
    if code is not None and (isinstance(code, bool) or str(code) != "200"):
        raise ParseError("provider_error", "OpenWeather reported an API error.")


def parse_openweather_weather(payload, *, city: str, received_at: datetime) -> ProviderObservation:
    """Parse current weather requested with units=metric.

    Current documentation calls rain.1h/snow.1h rates in mm/h. Preserve
    those rates as auxiliary fields rather than relabelling them as measured
    one-hour totals. Unsupported UV and rain probability remain unknown.
    """
    payload = _root(payload)
    _check_openweather_status(payload)
    timestamp = _epoch(payload.get("dt"))
    warnings = ["hourly_precipitation_unavailable", "uv_index_unavailable", "rain_probability_unavailable"]
    measurements = {metric: None for metric in Metric}
    main = _object(payload.get("main"), "main", warnings, required=True)
    wind = _object(payload.get("wind"), "wind", warnings)
    measurements[Metric.TEMPERATURE] = _number(main.get("temp"), "temperature", warnings)
    measurements[Metric.HUMIDITY] = _number(main.get("humidity"), "humidity", warnings, minimum=0, maximum=100)
    speed = _number(wind.get("speed"), "wind_speed", warnings, minimum=0)
    direction = _number(wind.get("deg"), "wind_direction", warnings, minimum=0, maximum=360)
    measurements[Metric.WIND_SPEED] = speed
    if speed is None or speed == 0:
        if direction is not None:
            warnings.append("wind_direction_undefined_without_nonzero_speed")
        measurements[Metric.WIND_DIRECTION] = None
    else:
        measurements[Metric.WIND_DIRECTION] = direction % 360 if direction is not None else None
    auxiliary = {}
    for provider_key, label in (("rain", "rain"), ("snow", "snow")):
        values = _object(payload.get(provider_key), label, warnings)
        if "1h" in values:
            rate = _number(values["1h"], f"{label}_rate", warnings, minimum=0)
            if rate is not None:
                auxiliary[f"{label}_rate_mm_per_hour"] = rate
                warnings.append(f"{label}_rate_not_hourly_accumulation")
        if "3h" in values:
            accumulation = _number(values["3h"], f"{label}_3h", warnings, minimum=0)
            if accumulation is not None:
                auxiliary[f"{label}_3h"] = accumulation
                warnings.append(f"{label}_3h_not_hourly_accumulation")
    for key in ("pressure", "feels_like"):
        number = _number(main.get(key), key, warnings)
        if number is not None:
            auxiliary[key] = number
    latitude, longitude = _coordinates(payload.get("coord"), warnings)
    return ProviderObservation(
        source="openweather_weather", city=city, source_observed_at=timestamp,
        received_at=received_at, measurements=measurements, latitude=latitude,
        longitude=longitude, station_id=_text(payload.get("id")),
        station_name=_text(payload.get("name")), auxiliary=auxiliary, warnings=warnings,
    )


def parse_openweather_air(payload, *, city: str, received_at: datetime) -> ProviderObservation:
    """Keep pollutant concentrations separate from the provider's ordinal AQI."""
    payload = _root(payload)
    _check_openweather_status(payload)
    entries = payload.get("list")
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict):
        raise ParseError("invalid_payload", "OpenWeather air response has no current data entry.")
    entry = entries[0]
    timestamp = _epoch(entry.get("dt"))
    warnings = ["openweather_category_is_not_us_aqi"]
    main = _object(entry.get("main"), "main", warnings)
    components = _object(entry.get("components"), "components", warnings)
    category = _number(main.get("aqi"), "aqi_category", warnings, minimum=1, maximum=5, integer=True)
    auxiliary = {"source_entry_count": len(entries)}
    if category is not None:
        auxiliary["openweather_aqi_category"] = int(category)
    pollutants = {}
    for key in ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"):
        number = _number(components.get(key), key, warnings, minimum=0)
        if number is not None:
            pollutants[key] = number
    latitude, longitude = _coordinates(payload.get("coord"), warnings)
    return ProviderObservation(
        source="openweather_air", city=city, source_observed_at=timestamp,
        received_at=received_at, aqi_standard="OPENWEATHER_1_TO_5",
        pollutant_values=pollutants, pollutant_unit="ug/m3", latitude=latitude,
        longitude=longitude, auxiliary=auxiliary, warnings=warnings,
    )


def parse_aqicn(payload, *, city: str, received_at: datetime,
                aqi_standard: str = "UNVERIFIED") -> ProviderObservation:
    """Parse station AQI without treating individual pollutant AQIs as masses."""
    payload = _root(payload)
    if payload.get("status") != "ok":
        raise ParseError("provider_error", "AQICN reported an API error.")
    if aqi_standard not in {"UNVERIFIED", "US_EPA"}:
        raise ParseError("invalid_aqi_standard", "AQICN scale must be UNVERIFIED or US_EPA.")
    warnings = []
    data = _object(payload.get("data"), "data", warnings, required=True)
    timestamp = _aqicn_timestamp(data.get("time"))
    iaqi = _object(data.get("iaqi"), "iaqi", warnings)
    station = _object(data.get("city"), "city", warnings)
    measurements = {metric: None for metric in Metric}
    reported_aqi = _number(data.get("aqi"), "aqi", warnings, minimum=0)
    auxiliary = {}
    if reported_aqi is not None:
        auxiliary["reported_aqi"] = reported_aqi
    if aqi_standard == "US_EPA":
        measurements[Metric.AQI] = reported_aqi
    else:
        warnings.append("aqi_scale_unverified")
    pollutants = {}
    for key in ("pm25", "pm10", "no2", "so2", "co", "o3", "no", "nh3"):
        values = _object(iaqi.get(key), key, warnings)
        number = _number(values.get("v"), key, warnings, minimum=0)
        if number is not None:
            pollutants[key] = number
    for key, metric, minimum, maximum in (
        ("t", Metric.TEMPERATURE, None, None),
        ("h", Metric.HUMIDITY, 0, 100),
    ):
        values = _object(iaqi.get(key), key, warnings)
        measurements[metric] = _number(values.get("v"), key, warnings, minimum=minimum, maximum=maximum)
    pressure = _object(iaqi.get("p"), "p", warnings)
    number = _number(pressure.get("v"), "pressure", warnings, minimum=0)
    if number is not None:
        auxiliary["pressure"] = number
    if isinstance(data.get("attributions"), list):
        auxiliary["attributions"] = data["attributions"]
    if _text(station.get("url")):
        auxiliary["station_url"] = station["url"]
    latitude, longitude = _coordinates(station.get("geo"), warnings)
    return ProviderObservation(
        source="aqicn", city=city, source_observed_at=timestamp, received_at=received_at,
        measurements=measurements, aqi_standard=aqi_standard, pollutant_values=pollutants,
        pollutant_unit="individual_AQI", latitude=latitude, longitude=longitude,
        station_id=_text(data.get("idx")), station_name=_text(station.get("name")),
        auxiliary=auxiliary, warnings=warnings,
    )
