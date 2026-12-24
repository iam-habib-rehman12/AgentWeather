"""CPU LSTM forecasts from exact causal hourly windows and frozen preprocessing."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import atan2, degrees, hypot, isclose, isfinite
from numbers import Real
from typing import Any

from agentweather.backfill.models import TargetRow
from agentweather.features.fusion import PRIORITY
from agentweather.features.models import FeatureRow
from agentweather.metrics import METRIC_SPECS, Metric
from agentweather.training.classical import _encode_rows, _encoded_schema, _training_targets
from agentweather.training.models import TrainingError


HOUR = timedelta(hours=1)
HORIZON = timedelta(hours=24)
_MIN_DIRECTION_NORM = 1e-8


def _time(value, *, hour=False):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise TrainingError("invalid_lstm_time", "LSTM timestamps must include a timezone.")
    value = value.astimezone(timezone.utc)
    if hour and (value.minute or value.second or value.microsecond):
        raise TrainingError("invalid_lstm_time", "LSTM sequence timestamps require UTC hour boundaries.")
    return value


def _history_map(history, city, columns):
    expected, lookup, previous = set(columns), {}, None
    for row in history:
        if (not isinstance(row, FeatureRow) or row.city != city or not isinstance(row.features, dict)
                or set(row.features) != expected):
            raise TrainingError("invalid_lstm_history", "LSTM history must contain feature rows in the fitted city and schema.")
        hour = _time(row.hour, hour=True)
        if previous is not None and hour <= previous:
            raise TrainingError("invalid_lstm_history", "LSTM history requires ordered, unique hourly identities.")
        previous, lookup[hour] = hour, row
    return lookup


def _window(origin, lookup, lookback):
    try:
        hours = [origin - (lookback - index - 1) * HOUR for index in range(lookback)]
    except OverflowError:
        return None
    if any(hour not in lookup for hour in hours):
        return None
    return hours


def _target_receipts(row, metric, cutoff):
    quality = row.target_quality.get(metric)
    provenance = quality.provenance if quality is not None else None
    if (quality is None or quality.status != "observed" or provenance is None
            or provenance.status != "observed" or provenance.source not in PRIORITY[metric]
            or provenance.measurement_at is None or provenance.received_at is None
            or not row.valid_at - HOUR < provenance.measurement_at <= row.valid_at
            or provenance.received_at < provenance.measurement_at
            or cutoff is not None and provenance.received_at >= cutoff):
        raise TrainingError("invalid_lstm_target", "LSTM targets require measured label provenance available strictly before the training cutoff.")
    if metric in {Metric.RAIN_PROBABILITY, Metric.PRECIPITATION} and provenance.measurement_at != row.valid_at:
        raise TrainingError("invalid_lstm_target", "Rain labels require the exact target hour accumulation interval.")
    if metric == Metric.RAIN_PROBABILITY and quality.derived_from != "precipitation_mm":
        raise TrainingError("invalid_lstm_target", "Rain labels must be observed binary events derived from accumulation.")
    receipts = [provenance.received_at]
    if metric == Metric.WIND_DIRECTION:
        receipts.extend(_target_receipts(row, Metric.WIND_SPEED, cutoff))
    return receipts


def _torch_module():
    try:
        import torch
    except ImportError:
        raise TrainingError("missing_lstm_dependency", "Install the optional CPU PyTorch training dependencies.") from None
    except (OSError, RuntimeError):
        raise TrainingError("lstm_dependency_failure", "The installed PyTorch native runtime could not be loaded.") from None
    return torch


@contextmanager
def _cpu_runtime(torch, seed):
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(threads)


def _network(torch, architecture):
    class SequenceNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = torch.nn.LSTM(architecture["input_size"], architecture["hidden_size"],
                                      num_layers=architecture["num_layers"], batch_first=True)
            self.head = torch.nn.Linear(architecture["hidden_size"], architecture["output_size"])

        def forward(self, values):
            sequence, _ = self.lstm(values)
            return self.head(sequence[:, -1, :])

    return SequenceNetwork().to(device="cpu", dtype=torch.float32)


def _fit_inputs(rows, columns):
    import numpy as np
    matrix = np.asarray(_encode_rows(rows, columns), dtype=np.float64)
    missing = np.isnan(matrix)
    fill = np.asarray([np.median(matrix[~missing[:, index], index]) if (~missing[:, index]).any() else 0.0
                       for index in range(matrix.shape[1])], dtype=np.float64)
    indicator_indices = np.flatnonzero(missing.any(axis=0))
    filled = np.where(missing, fill, matrix)
    transformed = np.concatenate([filled, missing[:, indicator_indices].astype(np.float64)], axis=1)
    center, scale = transformed.mean(axis=0), transformed.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    if not np.isfinite(fill).all() or not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise TrainingError("invalid_lstm_preprocessing", "Training features exceed the finite numerical range for LSTM preprocessing.")
    return fill, indicator_indices, center, scale, np.flatnonzero(missing.all(axis=0))


def _transform(rows, columns, preprocessing):
    import numpy as np
    matrix = np.asarray(_encode_rows(rows, columns), dtype=np.float64)
    fill = np.asarray(preprocessing["fill_values"], dtype=np.float64)
    indicator_indices = np.asarray(preprocessing["indicator_indices"], dtype=np.int64)
    missing = np.isnan(matrix)
    transformed = np.concatenate([np.where(missing, fill, matrix), missing[:, indicator_indices].astype(np.float64)], axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        transformed = ((transformed - np.asarray(preprocessing["input_mean"]))
                       / np.asarray(preprocessing["input_scale"])).astype(np.float32)
    if not np.isfinite(transformed).all():
        raise TrainingError("invalid_lstm_preprocessing", "LSTM inputs must remain finite after frozen training preprocessing.")
    return transformed


@dataclass
class LSTMEstimator:
    metric: Metric
    city: str
    training_count: int
    input_columns: tuple[str, ...]
    encoded_columns: tuple[str, ...]
    training_row_ids: list[str]
    weights: dict[str, Any]
    preprocessing: dict[str, Any]

    def predict(self, rows, *, history):
        """Use an exact lookback ending at each origin, preserving caller order."""
        import numpy as np
        rows, history = list(rows), list(history)
        lookup = _history_map(history, self.city, self.input_columns)
        available = _time(datetime.fromisoformat(self.preprocessing["model_available_at"]))
        windows, context = [], set()
        for row in rows:
            if not isinstance(row, FeatureRow) or row.city != self.city:
                raise TrainingError("invalid_lstm_history", "LSTM forecast origins must be feature rows in the fitted city.")
            origin = _time(row.hour, hour=True)
            if origin < available:
                raise TrainingError("lstm_origin_before_fit", "Forecast origins cannot precede fitted-label availability.")
            if origin not in lookup or lookup[origin].features != row.features:
                raise TrainingError("invalid_lstm_history", "Forecast origins must match their authoritative history features.")
            window = _window(origin, lookup, self.preprocessing["architecture"]["lookback_hours"])
            windows.append(window)
            if window is not None:
                context.update(window)
        if not rows:
            return []
        if not context:
            return [None] * len(rows)
        hours = sorted(context)
        positions = {hour: index for index, hour in enumerate(hours)}
        matrix = _transform([lookup[hour] for hour in hours], self.input_columns, self.preprocessing)
        torch = _torch_module()
        output = []
        with _cpu_runtime(torch, self.preprocessing["random_state"]):
            try:
                network = _network(torch, self.preprocessing["architecture"])
                state = {}
                for name, values in self.weights.items():
                    if not isinstance(values, np.ndarray) or values.dtype != np.float32 or not np.isfinite(values).all():
                        raise ValueError
                    state[name] = torch.from_numpy(values.copy())
                network.load_state_dict(state, strict=True)
                network.eval()
                with torch.no_grad():
                    for window in windows:
                        if window is None:
                            output.append(None)
                            continue
                        sequence = matrix[[positions[hour] for hour in window]][None, ...]
                        prediction = network(torch.from_numpy(sequence)).numpy()[0]
                        if not np.isfinite(prediction).all():
                            raise ValueError
                        if self.metric == Metric.RAIN_PROBABILITY:
                            value = float(torch.sigmoid(torch.from_numpy(prediction))[0])
                        elif self.metric == Metric.WIND_DIRECTION:
                            sine, cosine = map(float, prediction)
                            if hypot(sine, cosine) <= _MIN_DIRECTION_NORM:
                                output.append(None)
                                continue
                            value = degrees(atan2(sine, cosine)) % 360
                            if isclose(value, 0, abs_tol=1e-10) or isclose(value, 360, rel_tol=0, abs_tol=1e-10):
                                value = 0.0
                        else:
                            value = float(prediction[0]) * self.preprocessing["target_scale"] + self.preprocessing["target_mean"]
                        spec = METRIC_SPECS[self.metric]
                        if spec.minimum is not None:
                            value = max(spec.minimum, value)
                        if spec.maximum is not None and not spec.maximum_exclusive:
                            value = min(spec.maximum, value)
                        if not isfinite(value):
                            raise ValueError
                        output.append(float(value))
            except (ValueError, TypeError, KeyError, RuntimeError, IndexError) as exc:
                raise TrainingError("lstm_prediction_failed", "The frozen LSTM weights or inference inputs are invalid.") from exc
        return output


def fit_lstm(metric, training_rows, *, history, feature_columns, config, training_cutoff=None):
    """Fit each output using only eligible purged origins and their past windows."""
    from agentweather.training.lstm_models import LSTMConfig
    import numpy as np
    if not isinstance(config, LSTMConfig):
        raise TrainingError("invalid_config", "LSTM training requires LSTMConfig.")
    try:
        metric = Metric(metric)
    except (ValueError, TypeError):
        raise TrainingError("invalid_lstm_target", "Unknown LSTM forecast metric.") from None
    encoded_columns = _encoded_schema(feature_columns)
    rows, history = list(training_rows), list(history)
    if not rows or any(not isinstance(row, TargetRow) for row in rows):
        raise TrainingError("insufficient_lstm_training_labels", "LSTM requires a nonempty purged training target window.")
    city = rows[0].city
    lookup = _history_map(history, city, feature_columns)
    cutoff = _time(training_cutoff) if training_cutoff is not None else None
    eligible, windows, receipts, context, excluded = [], [], [], set(), {}
    previous, identities = None, set()
    for row in rows:
        origin = _time(row.feature_timestamp, hour=True)
        if (row.city != city or row.partition == "forecast_only" or row.valid_at != origin + HORIZON
                or previous is not None and origin <= previous or row.row_id in identities
                or cutoff is not None and row.valid_at >= cutoff):
            raise TrainingError("invalid_lstm_training_window", "LSTM training requires unique ordered origins, exact +24 labels and valid times before the cutoff.")
        previous = origin
        identities.add(row.row_id)
        if not isinstance(row.targets, dict) or not isinstance(row.target_quality, dict):
            raise TrainingError("invalid_lstm_target", "Training targets and quality must be mappings.")
        value = row.targets.get(metric)
        reason = "target_label_missing" if value is None else None
        if metric == Metric.WIND_DIRECTION and value is not None:
            speed = row.targets.get(Metric.WIND_SPEED)
            if speed is None or isinstance(speed, bool) or not isinstance(speed, Real) or not isfinite(speed) or speed <= 0:
                reason = "target_direction_undefined_without_nonzero_speed"
        window = _window(origin, lookup, config.lookback_hours)
        if reason is None and window is None:
            reason = "sequence_history_unavailable"
        if reason is not None:
            excluded.setdefault(reason, []).append(row.row_id)
            continue
        if row.features != lookup[origin].features:
            raise TrainingError("invalid_lstm_training_context", "Target origins must match their authoritative history features.")
        _training_targets(metric, [row])
        receipts.extend(_target_receipts(row, metric, cutoff))
        eligible.append(row)
        windows.append(window)
        context.update(window)
    if len(eligible) < config.min_training_rows:
        raise TrainingError("insufficient_lstm_training_labels", "Too few measured training labels have complete causal sequence context.")
    hours = sorted(context)
    context_rows = [lookup[hour] for hour in hours]
    fill, indicators, center, scale, all_missing = _fit_inputs(context_rows, feature_columns)
    architecture = {"version": 1, "input_size": len(encoded_columns) + len(indicators),
                    "hidden_size": config.hidden_size, "num_layers": config.num_layers,
                    "output_size": 2 if metric == Metric.WIND_DIRECTION else 1,
                    "lookback_hours": config.lookback_hours}
    preprocessing = {
        "strategy": "median, learned missing indicators, standardization",
        "fitted_on": "unique_hourly_cells_in_eligible_purged_training_sequences_only",
        "training_row_count": len(eligible), "training_row_ids": [row.row_id for row in eligible],
        "excluded_training_row_ids": excluded, "training_context_hour_count": len(hours),
        "training_context_hours": [hour.isoformat() for hour in hours],
        "all_missing_placeholder": 0.0, "all_missing_columns": [encoded_columns[int(index)] for index in all_missing],
        "fill_values": fill.tolist(), "indicator_indices": indicators.tolist(),
        "missing_indicator_columns": [encoded_columns[int(index)] for index in indicators],
        "input_mean": center.tolist(), "input_scale": scale.tolist(),
        "transformed_columns": list(encoded_columns) + [f"{encoded_columns[int(index)]}__imputed_missing" for index in indicators],
        "target_imputation": "never", "target_mean": 0.0, "target_scale": 1.0,
        "architecture": architecture, "random_state": config.random_state,
        "model_available_at": max(receipts).isoformat(),
        "runtime": {"device": "cpu", "threads": 1, "deterministic_algorithms": True},
        "validation_tuning": "none; fixed epochs; no validation early stopping or full-data refit",
    }
    targets = np.asarray(_training_targets(metric, eligible), dtype=np.float64)
    if metric not in {Metric.RAIN_PROBABILITY, Metric.WIND_DIRECTION}:
        target_mean, target_scale = float(targets.mean()), float(targets.std())
        target_scale = target_scale if target_scale > 1e-12 else 1.0
        if not isfinite(target_mean) or not isfinite(target_scale):
            raise TrainingError("invalid_lstm_preprocessing", "LSTM target scaling requires finite training statistics.")
        preprocessing.update(target_mean=target_mean, target_scale=target_scale)
        targets = (targets - target_mean) / target_scale
    if targets.ndim == 1:
        targets = targets[:, None]
    positions = {hour: index for index, hour in enumerate(hours)}
    transformed = _transform(context_rows, feature_columns, preprocessing)
    sequences = np.asarray([transformed[[positions[hour] for hour in window]] for window in windows], dtype=np.float32)
    targets = targets.astype(np.float32)
    if not np.isfinite(targets).all():
        raise TrainingError("invalid_lstm_preprocessing", "LSTM targets must remain finite after training scaling.")
    torch = _torch_module()
    loss_trace = []
    with _cpu_runtime(torch, config.random_state):
        try:
            network = _network(torch, architecture)
            optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
            criterion = torch.nn.BCEWithLogitsLoss() if metric == Metric.RAIN_PROBABILITY else torch.nn.MSELoss()
            x, y = torch.from_numpy(sequences), torch.from_numpy(targets)
            generator = torch.Generator(device="cpu").manual_seed(config.random_state)
            network.train()
            for _ in range(config.epochs):
                order = torch.randperm(len(eligible), generator=generator)
                total = 0.0
                for offset in range(0, len(eligible), config.batch_size):
                    indices = order[offset:offset + config.batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(network(x[indices]), y[indices])
                    if not torch.isfinite(loss):
                        raise ValueError
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), config.gradient_clip, error_if_nonfinite=True)
                    optimizer.step()
                    total += float(loss.detach()) * len(indices)
                loss_trace.append(total / len(eligible))
            weights = {name: value.detach().cpu().numpy().copy() for name, value in network.state_dict().items()}
            if any(not np.isfinite(value).all() for value in weights.values()):
                raise ValueError
        except (ValueError, RuntimeError, TypeError) as exc:
            raise TrainingError("lstm_fit_failed", "The fixed CPU LSTM could not fit finite training weights.") from exc
    preprocessing.update(training_loss_trace=loss_trace,
                         loss="BCEWithLogitsLoss" if metric == Metric.RAIN_PROBABILITY else "MSELoss",
                         epochs=config.epochs, batch_size=config.batch_size, learning_rate=config.learning_rate,
                         gradient_clip=config.gradient_clip)
    if metric == Metric.RAIN_PROBABILITY:
        preprocessing["probability"] = "uncalibrated sigmoid probability of observed binary rain event"
    if metric == Metric.WIND_DIRECTION:
        preprocessing.update(target_components=["sin", "cos"], undefined_vector_norm_threshold=_MIN_DIRECTION_NORM)
    return LSTMEstimator(metric, city, len(eligible), feature_columns, encoded_columns,
                         [row.row_id for row in eligible], weights, preprocessing)
