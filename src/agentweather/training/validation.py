"""Rebuild causal engineered inputs before they can enter a fitted model."""

from math import isclose, isfinite
from numbers import Real

from agentweather.analytics.models import AnalyticsError, validated_snapshots
from agentweather.features.engineering import engineer_hours
from agentweather.features.fusion import AUXILIARY_SPECS, INTERVAL_METRICS, PRIORITY
from agentweather.features.models import FusedHour
from agentweather.metrics import Metric
from agentweather.storage.schemas import feature_names
from agentweather.training.models import TrainingError


def _causal_quality(value, quality, hour, *, sources, carry_limit, interval=False):
    if value is None:
        if quality.status != "missing":
            raise ValueError
        return
    if (quality.status == "missing" or quality.source not in sources or not quality.run_id
            or quality.measurement_at is None or quality.received_at is None
            or not quality.measurement_at <= quality.received_at <= hour):
        raise ValueError
    age = (hour - quality.measurement_at).total_seconds() / 3600
    if quality.age_hours is None or not isclose(quality.age_hours, age, rel_tol=0, abs_tol=1e-10):
        raise ValueError
    if quality.status == "observed" and not 0 <= age < 1:
        raise ValueError
    if quality.status == "carried" and not 1 <= age <= carry_limit:
        raise ValueError
    if interval and (quality.status != "observed" or quality.measurement_at != hour):
        raise ValueError


def training_snapshots(features, dataset, *, settings, mode):
    """Require the full feature context and the fixed version-one schema.

    A target dataset may select a range within that context. A feature export
    trimmed after computing rolling statistics must be regenerated with its
    earlier context, so no unverifiable warmup values can enter training.
    """
    try:
        features, dataset = validated_snapshots(features, dataset, city=settings.city, mode=mode)
    except AnalyticsError as exc:
        raise TrainingError(exc.code, exc.message) from None
    try:
        if features.timezone != settings.timezone or features.policy.get("rolling_windows_hours") != [3, 6, 24]:
            raise ValueError
        carry = features.policy.get("effective_carry_hours")
        if isinstance(carry, bool) or not isinstance(carry, Real) or not isfinite(carry) or not 0 <= carry <= 24:
            raise ValueError
        names, auxiliary = set(feature_names()), set(AUXILIARY_SPECS)
        hours = []
        for row in features.rows:
            if (row.city != features.city or row.hour > features.as_of or set(row.features) != names
                    or set(row.feature_values) != set(Metric) or set(row.quality) != set(Metric)
                    or set(row.auxiliary_values) != auxiliary or set(row.auxiliary_quality) != auxiliary):
                raise ValueError
            for metric, value in row.feature_values.items():
                _causal_quality(value, row.quality[metric], row.hour, sources=PRIORITY[metric],
                                carry_limit=carry, interval=metric in INTERVAL_METRICS)
            for name, value in row.auxiliary_values.items():
                _causal_quality(value, row.auxiliary_quality[name], row.hour,
                                sources={AUXILIARY_SPECS[name][0]}, carry_limit=carry)
            hours.append(FusedHour.model_validate(row.model_dump(mode="json", exclude={"features"})))
        rebuilt = engineer_hours(hours, timezone_name=features.timezone, rolling_windows=(3, 6, 24))
        if any(original != expected for original, expected in zip(features.rows, rebuilt)):
            raise ValueError
    except (ValueError, TypeError, KeyError, OverflowError):
        raise TrainingError("invalid_feature_lineage", "Training requires causal source/receipt provenance, the fixed Module 3/5 schema and features recomputed from complete hourly context. Export the full FeatureRun; select a target range separately.") from None
    return features, dataset
