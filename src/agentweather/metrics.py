"""Canonical units and the eight outputs behind six public metric groups."""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType


class Metric(StrEnum):
    AQI = "aqi"
    TEMPERATURE = "temperature_c"
    PRECIPITATION = "precipitation_mm"
    RAIN_PROBABILITY = "rain_probability"
    HUMIDITY = "humidity_pct"
    UV = "uv_index"
    WIND_SPEED = "wind_speed_mps"
    WIND_DIRECTION = "wind_direction_deg"


@dataclass(frozen=True)
class MetricSpec:
    label: str
    group: str
    unit: str
    minimum: float | None = None
    maximum: float | None = None
    maximum_exclusive: bool = False


METRIC_SPECS = MappingProxyType({
    Metric.AQI: MetricSpec("Air quality index", "Air quality", "US AQI", 0),
    Metric.TEMPERATURE: MetricSpec("Temperature", "Temperature", "°C"),
    Metric.PRECIPITATION: MetricSpec("Hourly precipitation", "Precipitation", "mm", 0),
    Metric.RAIN_PROBABILITY: MetricSpec("Rain probability", "Precipitation", "fraction", 0, 1),
    Metric.HUMIDITY: MetricSpec("Relative humidity", "Humidity", "%", 0, 100),
    Metric.UV: MetricSpec("UV index", "UV", "index", 0),
    Metric.WIND_SPEED: MetricSpec("Wind speed", "Wind", "m/s", 0),
    Metric.WIND_DIRECTION: MetricSpec("Wind direction", "Wind", "degrees", 0, 360, True),
})

PUBLIC_METRIC_GROUPS = tuple(dict.fromkeys(spec.group for spec in METRIC_SPECS.values()))
FORECAST_HORIZON_HOURS = 24

