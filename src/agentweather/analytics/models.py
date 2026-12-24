"""Validation shared by independently runnable Module 6 analyses."""

from pydantic import ValidationError

from agentweather.backfill.models import TargetDataset
from agentweather.backfill.targets import build_targets
from agentweather.features.models import FeatureRun
from agentweather.metrics import METRIC_SPECS
from agentweather.storage.schema import StorageError, canonical_json


class AnalyticsError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def validated_snapshots(features: FeatureRun, dataset: TargetDataset, *, city: str | None = None,
                        mode: str | None = None) -> tuple[FeatureRun, TargetDataset]:
    """Revalidate copies, then verify inputs and labels against exact lineage."""
    try:
        features = FeatureRun.model_validate(features.model_dump(mode="json") if isinstance(features, FeatureRun) else features)
        dataset = TargetDataset.model_validate(dataset.model_dump(mode="json") if isinstance(dataset, TargetDataset) else dataset)
        canonical_json(features.model_dump(mode="json"))
        canonical_json(dataset.model_dump(mode="json"))
        if not features.run_id or not dataset.dataset_id or features.schema_version != 1:
            raise ValueError
        if features.city != dataset.city or features.mode != dataset.mode or features.as_of != dataset.as_of or features.run_id != dataset.feature_run_id:
            raise ValueError
        if (city is not None and dataset.city != city) or (mode is not None and dataset.mode != mode):
            raise ValueError
        if features.mode == "live" and features.policy.get("demo_kind") == "synthetic_analytics_demo":
            raise ValueError
        for row in features.rows:
            for metric, value in row.feature_values.items():
                if value is None:
                    continue
                spec = METRIC_SPECS[metric]
                if spec.minimum is not None and value < spec.minimum:
                    raise ValueError
                if spec.maximum is not None and (value >= spec.maximum if spec.maximum_exclusive else value > spec.maximum):
                    raise ValueError
        expected = build_targets(features, as_of=dataset.as_of, rain_event_threshold_mm=dataset.rain_event_threshold_mm)
        lookup = {row.feature_timestamp: row for row in expected.rows}
        hours = [row.feature_timestamp for row in dataset.rows]
        if hours != sorted(set(hours)) or any(lookup.get(row.feature_timestamp) != row for row in dataset.rows):
            raise ValueError
        return features, dataset
    except (ValueError, TypeError, OverflowError, ValidationError, StorageError):
        raise AnalyticsError("invalid_dataset", "Features and targets must be valid snapshots of one city/mode and cutoff, with matching lineage and measured exact 24-hour labels.") from None
