"""Artificial two-week data to verify analysis without claiming model skill."""

from datetime import datetime, timedelta, timezone
from math import cos, pi, sin
from uuid import NAMESPACE_URL, uuid5

from agentweather.backfill.targets import build_targets
from agentweather.config import Settings
from agentweather.features.pipeline import build_feature_run
from agentweather.ingestion.models import CollectionRecord, CollectionRun, ProviderObservation
from agentweather.metrics import Metric
from agentweather.storage.schema import digest


def demo_snapshots(settings: Settings):
    """336 artificial hours; instantaneous publication is explicit test policy."""
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    runs = []
    for index in range(336):
        hour = start + timedelta(hours=index)
        phase = 2 * pi * (index % 24) / 24
        daily = index // 24
        rain = 1.5 + (daily % 3) * 0.4 if index % 37 in {0, 1, 2} else 0.0
        measurements = {
            Metric.AQI: 65 + 8 * cos(phase) + daily * 0.7,
            Metric.TEMPERATURE: 28 + 4 * sin(phase) + daily * 0.08,
            Metric.PRECIPITATION: rain,
            Metric.RAIN_PROBABILITY: None,
            Metric.HUMIDITY: 60 - 12 * sin(phase) + daily * 0.1,
            Metric.UV: max(0, 7 * sin(phase)),
            Metric.WIND_SPEED: 3 + 1.2 * cos(phase) + (daily % 4) * 0.1,
            Metric.WIND_DIRECTION: (350 + index * 4 + daily * 2) % 360,
        }
        event_id = str(uuid5(NAMESPACE_URL, f"agentweather:analytics-demo:v1:{settings.city}:{hour.isoformat()}"))
        observation = ProviderObservation(source="historical_archive", city=settings.city, source_observed_at=hour,
                                          received_at=hour, measurements=measurements, aqi_standard="US_EPA",
                                          latitude=settings.latitude, longitude=settings.longitude)
        payload = {"kind": "synthetic_analytics_demo", "description": "Artificial cycles and trend; not real weather or training data.",
                   "availability_policy": "instantaneous_artificial_publication", "measurements": {metric.value: value for metric, value in measurements.items()}}
        record = CollectionRecord(run_id=event_id, source="historical_archive", city=settings.city, mode="fixtures", status="ok",
                                  received_at=hour, endpoint="synthetic:analytics-demo", payload=payload, observation=observation,
                                  source_age_seconds=0, station_distance_km=0)
        runs.append(CollectionRun(run_id=event_id, city=settings.city, mode="fixtures", started_at=hour, finished_at=hour, records=[record]))
    features = build_feature_run(runs, settings=settings)
    features = features.model_copy(update={"policy": {**features.policy,
                                                    "demo_kind": "synthetic_analytics_demo",
                                                    "demo_availability": "instantaneous_artificial_publication"}})
    features = features.model_copy(update={"run_id": str(uuid5(NAMESPACE_URL, "agentweather:analytics-demo:features:v1:" + digest(features.model_dump(mode="json", exclude={"run_id"}))))})
    return features, build_targets(features, rain_event_threshold_mm=settings.rain_event_threshold_mm)
