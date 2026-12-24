"""Classical validation scores and comparisons on identical baseline pairs."""

from collections import Counter
from collections.abc import Mapping
from math import isfinite
from numbers import Real

from agentweather.analytics.evaluation import _scores, chronological_split, evaluate_baseline
from agentweather.analytics.models import AnalyticsError, validated_snapshots
from agentweather.metrics import METRIC_SPECS, Metric
from agentweather.storage.schema import StorageError, canonical_json
from agentweather.training.models import TrainingError


def _unchanged(document, expected, *, code, message):
    try:
        unchanged = isinstance(document, dict) and canonical_json(document) == canonical_json(expected)
    except (StorageError, OverflowError, RecursionError):
        unchanged = False
    if not unchanged:
        raise TrainingError(code, message)


def _predictions(models, rows):
    if models is None:
        models = {}
    if not isinstance(models, Mapping):
        raise TrainingError("invalid_models", "Classical evaluation requires a mapping of output metrics to fitted models.")
    selected = {}
    try:
        for key, model in models.items():
            metric = Metric(key)
            if metric in selected or model is None:
                raise ValueError
            selected[metric] = model
    except (ValueError, TypeError):
        raise TrainingError("invalid_models", "Classical models must have unique canonical output metrics and fitted estimators.") from None
    predictions, counts = {}, {}
    for metric in Metric:
        model = selected.get(metric)
        if model is None:
            predictions[metric], counts[metric] = [None] * len(rows), 0
            continue
        try:
            count = model.training_count
            predict = model.predict
        except Exception:
            raise TrainingError("invalid_models", "Each fitted model must expose its training count and prediction method.") from None
        if isinstance(count, bool) or not isinstance(count, int) or count < 0 or not callable(predict):
            raise TrainingError("invalid_models", "Fitted models require a nonnegative integer training count and prediction method.")
        try:
            output = predict(rows) if rows else []
            if isinstance(output, (str, bytes, Mapping)):
                raise TypeError
            output = list(output)
        except Exception:
            raise TrainingError("prediction_failed", "A classical model could not produce validation predictions.") from None
        if len(output) != len(rows):
            raise TrainingError("invalid_prediction", "Classical predictions must preserve the validation origin count and order.")
        spec = METRIC_SPECS[metric]
        values = []
        for value in output:
            if value is None:
                values.append(None)
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TrainingError("invalid_prediction", "Classical predictions must be finite numeric values or explicit missing values.")
            try:
                value = float(value)
            except (ValueError, TypeError, OverflowError):
                raise TrainingError("invalid_prediction", "Classical predictions must be finite numeric values or explicit missing values.") from None
            if (not isfinite(value) or spec.minimum is not None and value < spec.minimum
                    or spec.maximum is not None and (value >= spec.maximum if spec.maximum_exclusive else value > spec.maximum)):
                raise TrainingError("invalid_prediction", "Classical predictions must satisfy the canonical bounds for their output metric.")
            values.append(value)
        predictions[metric], counts[metric] = values, count
    return selected, predictions, counts


def _score_document(truth, guesses, metric):
    scores = _scores(truth, guesses, metric=metric)
    status = ("scored" if truth and scores["rmse"] is not None and scores["mae"] is not None
              else "numeric_overflow" if truth else "no_eligible_pairs")
    return {**scores, "status": status, "n_pairs": len(truth)}


def _comparison(model, baseline, metric, row_ids):
    criterion = ("brier_score" if metric == Metric.RAIN_PROBABILITY
                 else "circular_rmse" if metric == Metric.WIND_DIRECTION else "rmse")
    deltas = {}
    for name in ("rmse", "mae", "r2", "brier_score", "circular_rmse", "circular_mae"):
        if name not in model:
            continue
        model_value, baseline_value = model[name], baseline[name]
        delta = model_value - baseline_value if model_value is not None and baseline_value is not None else None
        deltas[name] = delta if delta is not None and isfinite(delta) else None
    model_value, baseline_value = model[criterion], baseline[criterion]
    comparable = model_value is not None and baseline_value is not None
    return {"status": "compared" if comparable else "numeric_overflow" if row_ids else "no_matched_pairs",
            "n_pairs": len(row_ids), "pair_row_ids": row_ids,
            "model": model, "baseline": baseline, "criterion": criterion,
            "score_delta": deltas[criterion], "score_deltas": deltas,
            "delta_convention": "model minus baseline; negative error deltas favor the model; positive R2 deltas favor the model",
            "beats_baseline": model_value < baseline_value if comparable else None}


def evaluate_models(models, features, dataset, split, baseline, *, family="classical_random_forest") -> dict:
    """Score measured validation labels, then rescore each exact common subset.

    Full validation scores can include origins unavailable to persistence. Only
    the intersection of available model predictions and baseline pair row IDs
    enters a comparison, with both predictors rescored on that intersection.
    Comparisons describe this fixed holdout and never promote a model.
    """
    try:
        features, dataset = validated_snapshots(features, dataset)
        if not isinstance(split, dict):
            raise TrainingError("invalid_split", "Classical evaluation requires the unchanged chronological split.")
        expected_split = chronological_split(dataset, validation_fraction=split.get("validation_fraction", 0.2),
                                             validation_start=split.get("requested_validation_start"))
        _unchanged(split, expected_split, code="invalid_split",
                   message="Classical evaluation must use the unchanged chronological split for this dataset.")
        expected_baseline = evaluate_baseline(features, dataset, expected_split)
        _unchanged(baseline, expected_baseline, code="invalid_baseline",
                   message="Classical evaluation must use the unchanged daily-persistence report for this validation split.")
    except AnalyticsError as exc:
        raise TrainingError(exc.code, exc.message) from None
    selected_ids = set(split["validation_row_ids"])
    validation = [row for row in dataset.rows if row.row_id in selected_ids]
    selected_models, predictions, training_counts = _predictions(models, validation)
    baseline_pairs = {(pair["metric"], pair["row_id"]): pair for pair in expected_baseline["pairs"]}
    metrics, ledger, full_rows, matched_rows = {}, [], {}, {}
    for metric in Metric:
        truth, guesses, matched_truth, matched_guesses, matched_baseline = [], [], [], [], []
        row_ids, matched_ids = [], []
        excluded, missing, unavailable_baseline = Counter(), Counter(), Counter()
        eligible, available = 0, 0
        baseline_ids = set(expected_baseline["pair_row_ids"][metric.value])
        for index, row in enumerate(validation):
            actual, guess = row.targets[metric], predictions[metric][index]
            label_reason = None
            if actual is None:
                label_reason = "target_label_missing"
            elif metric == Metric.WIND_DIRECTION and (row.targets[Metric.WIND_SPEED] is None or row.targets[Metric.WIND_SPEED] <= 0):
                label_reason = "target_direction_undefined_without_nonzero_speed"
            prediction_reason = None
            if metric not in selected_models:
                prediction_reason = "model_unavailable"
            elif guess is None:
                prediction_reason = "model_prediction_missing"
            elif metric == Metric.WIND_DIRECTION and (predictions[Metric.WIND_SPEED][index] is None or predictions[Metric.WIND_SPEED][index] <= 0):
                guess = None
                prediction_reason = "predicted_direction_undefined_without_nonzero_speed"
            if guess is not None:
                available += 1
            if label_reason is not None:
                excluded[label_reason] += 1
            else:
                eligible += 1
                if guess is None:
                    missing[prediction_reason] += 1
                else:
                    truth.append(float(actual))
                    guesses.append(guess)
                    row_ids.append(row.row_id)
                    if row.row_id not in baseline_ids:
                        unavailable_baseline["baseline_prediction_unavailable"] += 1
            pair = baseline_pairs.get((metric.value, row.row_id))
            paired = label_reason is None and guess is not None and row.row_id in baseline_ids
            if paired:
                matched_truth.append(float(actual))
                matched_guesses.append(guess)
                matched_baseline.append(pair["prediction"])
                matched_ids.append(row.row_id)
            error = guess - actual if guess is not None and label_reason is None else None
            entry = {"row_id": row.row_id, "city": row.city, "metric": metric.value,
                     "feature_timestamp": row.feature_timestamp.isoformat(), "issued_at": row.feature_timestamp.isoformat(),
                     "valid_at": row.valid_at.isoformat(), "truth": float(actual) if actual is not None else None,
                     "prediction": guess, "baseline_prediction": pair["prediction"] if pair is not None else None,
                     "label_provenance": row.target_quality[metric].model_dump(mode="json"),
                     "baseline_prediction_provenance": pair["prediction_provenance"] if pair is not None else None,
                     "eligible_label": label_reason is None, "label_excluded_reason": label_reason,
                     "prediction_unavailable_reason": prediction_reason, "matched_baseline": paired,
                     "error": error if error is not None and isfinite(error) else None,
                     "absolute_error": abs(error) if error is not None and isfinite(error) else None}
            if metric == Metric.WIND_DIRECTION:
                entry["circular_error"] = (error + 180) % 360 - 180 if error is not None else None
            ledger.append(entry)
        full = {**_score_document(truth, guesses, metric), "pair_row_ids": row_ids,
                "eligible_label_count": eligible, "prediction_count": available,
                "missing_label_count": len(validation) - eligible,
                "missing_prediction_count": sum(missing.values()),
                "prediction_unavailable_reasons": dict(sorted(missing.items())),
                "excluded_label_reasons": dict(sorted(excluded.items()))}
        matched = _comparison(_score_document(matched_truth, matched_guesses, metric),
                              _score_document(matched_truth, matched_baseline, metric), metric, matched_ids)
        metrics[metric.value] = {**full, "training_count": training_counts[metric],
                                "training_label_count": split["train_label_counts"][metric.value],
                                "model_status": "available" if metric in selected_models else "unavailable",
                                "matched_baseline_count": len(matched_ids),
                                "unmatched_model_pair_count": len(row_ids) - len(matched_ids),
                                "baseline_unavailable_reasons": dict(sorted(unavailable_baseline.items())),
                                "full_validation": full, "matched_baseline": matched}
        full_rows[metric.value], matched_rows[metric.value] = row_ids, matched_ids
    scored = sum(item["status"] == "scored" for item in metrics.values())
    status = ("scored" if scored == len(Metric) else "partial" if scored
              else "numeric_overflow" if any(item["n_pairs"] for item in metrics.values())
              else "no_eligible_pairs" if selected_models else "no_models")
    return {"schema_version": 1, "model": family, "dataset_id": dataset.dataset_id,
            "feature_run_id": features.run_id, "city": dataset.city, "mode": dataset.mode,
            "synthetic": dataset.mode == "fixtures", "as_of": dataset.as_of.isoformat(), "horizon_hours": 24,
            "status": status, "model_count": len(selected_models), "validation_origin_count": len(validation),
            "promotion": "not_performed", "metrics": metrics, "pair_row_ids": full_rows,
            "matched_baseline_row_ids": matched_rows, "pairs": ledger,
            "policy": {"validation": "unchanged chronological matured origins with measured labels; no target imputation",
                       "full_validation": "all eligible labels with available model predictions, scored separately from comparison",
                       "comparison": "exact per-metric intersection of baseline pair row IDs and available model predictions; both rescored",
                       "rain_probability": "continuous probability scored against measured rain/no-rain using Brier score",
                       "wind_direction": "measured positive target speed and predicted positive speed required; compare circular RMSE",
                       "promotion": "descriptive holdout comparison only; no automatic model promotion"}}


def evaluate_classical(models, features, dataset, split, baseline):
    """Backward-compatible classical entry point to the common pair scorer."""
    return evaluate_models(models, features, dataset, split, baseline)
