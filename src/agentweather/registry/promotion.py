"""Select champions on unchanged measured cohorts and current predictions.

This module selects a manifest only. Artifact verification, safe loading,
incumbent fit-cutoff checks and the atomic registry commit belong to the caller.
No stored aggregate score is used to select or replace an output model.
"""

from math import isfinite
from numbers import Real

from agentweather.analytics.evaluation import _scores
from agentweather.analytics.models import AnalyticsError, validated_snapshots
from agentweather.metrics import METRIC_SPECS, Metric
from agentweather.registry.backend import FAMILIES, RegistryError, validate_reference
from agentweather.storage.schema import StorageError, canonical_json, digest
from agentweather.storage.schemas import feature_names
from agentweather.training.evaluation import _unchanged, evaluate_models
from agentweather.training.models import TrainingError


PREDICTION_FIELDS = {"prediction", "prediction_unavailable_reason", "matched_baseline",
                     "error", "absolute_error", "circular_error"}
REPORT_CONTEXT = ("schema_version", "dataset_id", "feature_run_id", "city", "mode", "synthetic",
                  "as_of", "horizon_hours", "validation_origin_count")
WIND = (Metric.WIND_SPEED, Metric.WIND_DIRECTION)


def _same(actual, expected):
    try:
        return canonical_json(actual) == canonical_json(expected)
    except (StorageError, OverflowError, RecursionError):
        return False


def _reference(reference, *, context, code):
    try:
        return validate_reference(reference, city=context["city"], mode=context["mode"])
    except RegistryError:
        raise TrainingError(code, "Promotion requires a canonical immutable model reference in the current city and mode.") from None


def _ledger(report, canonical, *, family, fitted=None, code="invalid_promotion_predictions"):
    """Validate every origin, truth and provenance, retaining only predictions."""
    try:
        if (not isinstance(report, dict) or report.get("model") != family
                or any(key not in report or not _same(report[key], canonical[key]) for key in REPORT_CONTEXT)
                or not isinstance(report.get("pairs"), list)
                or len(report["pairs"]) != len(canonical["pairs"])):
            raise ValueError
        expected = {(pair["metric"], pair["row_id"]): pair for pair in canonical["pairs"]}
        predictions = {}
        for pair in report["pairs"]:
            if not isinstance(pair, dict):
                raise ValueError
            key = (pair.get("metric"), pair.get("row_id"))
            original = expected.get(key)
            if (original is None or key in predictions or set(pair) != set(original)
                    or any(not _same(pair[field], value) for field, value in original.items()
                           if field not in PREDICTION_FIELDS)):
                raise ValueError
            metric, value = Metric(key[0]), pair["prediction"]
            reason = pair["prediction_unavailable_reason"]
            if value is None:
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError
            else:
                if isinstance(value, bool) or not isinstance(value, Real) or reason is not None:
                    raise ValueError
                value = float(value)
                spec = METRIC_SPECS[metric]
                if (not isfinite(value) or spec.minimum is not None and value < spec.minimum
                        or spec.maximum is not None and (value >= spec.maximum if spec.maximum_exclusive else value > spec.maximum)
                        or fitted is not None and metric.value not in fitted):
                    raise ValueError
            predictions[key] = value
        if set(predictions) != set(expected):
            raise ValueError
        for (metric, row_id), value in predictions.items():
            if metric == Metric.WIND_DIRECTION.value and value is not None:
                speed = predictions[(Metric.WIND_SPEED.value, row_id)]
                if speed is None or speed <= 0:
                    raise ValueError
        return predictions
    except (ValueError, TypeError, KeyError, OverflowError):
        raise TrainingError(code, "Promotion prediction ledgers must preserve every validation origin, canonical truth, eligibility and provenance, with bounded finite predictions or explicit missing values.") from None


def _candidate(item, *, context, split, baseline, canonical):
    try:
        if not isinstance(item, dict) or set(item) != {"document", "evaluation", "reference"}:
            raise ValueError
        document = item["document"]
        if not isinstance(document, dict) or any(key not in document or not _same(document[key], value) for key, value in context.items()):
            raise ValueError
        if document.get("family") not in FAMILIES:
            raise ValueError
        _unchanged(document.get("split"), split, code="invalid_promotion_candidate",
                   message="Fresh candidates must share the unchanged current chronological split.")
        if "baseline" in document:
            _unchanged(document["baseline"], baseline, code="invalid_promotion_candidate",
                       message="Fresh candidates must share the unchanged current baseline.")
        fitted = document.get("fitted_outputs")
        if (not isinstance(fitted, list) or len(set(fitted)) != len(fitted)
                or set(fitted) - {metric.value for metric in Metric}
                or fitted != [metric.value for metric in Metric if metric.value in fitted]):
            raise ValueError
        reference = _reference(item["reference"], context=context, code="invalid_promotion_candidate")
        if any(document.get(key) != reference[key] for key in ("training_id", "family", "city", "mode", "model_sha256")):
            raise ValueError
    except (ValueError, TypeError, KeyError):
        raise TrainingError("invalid_promotion_candidate", "Fresh candidates must match the current dataset, features, schema, split, rain threshold and immutable registry identity.") from None
    predictions = _ledger(item["evaluation"], canonical, family=document["family"], fitted=set(fitted))
    return {"reference": reference, "predictions": predictions}


def _incumbent(incumbent, *, context, canonical):
    references = {metric.value: None for metric in Metric}
    if incumbent is None:
        return references, {}, {}
    try:
        if not isinstance(incumbent, dict) or set(incumbent) != {"manifest", "evaluations", "unavailable"}:
            raise ValueError
        manifest, reports, unavailable = (incumbent[key] for key in ("manifest", "evaluations", "unavailable"))
        if (not isinstance(manifest, dict) or manifest.get("city") != context["city"] or manifest.get("mode") != context["mode"]
                or not isinstance(manifest.get("outputs"), dict) or set(manifest["outputs"]) - set(references)
                or not isinstance(reports, dict) or not isinstance(unavailable, dict)):
            raise ValueError
        canonical_json(manifest)
        by_id = {}
        for name, output in manifest["outputs"].items():
            if not isinstance(output, dict) or "reference" not in output:
                raise ValueError
            if output["reference"] is None:
                continue
            reference = _reference(output["reference"], context=context, code="invalid_incumbent")
            training_id = reference["training_id"]
            if training_id in by_id and by_id[training_id] != reference:
                raise ValueError
            by_id[training_id] = reference
            references[name] = reference
        if references[WIND[0].value] != references[WIND[1].value]:
            raise ValueError
        if (set(reports) - set(by_id) or set(unavailable) - set(by_id) or set(reports) & set(unavailable)
                or any(not isinstance(reason, str) or not reason.strip() for reason in unavailable.values())):
            raise ValueError
        predictions, reasons = {}, dict(unavailable)
        for training_id, reference in by_id.items():
            if training_id in reports:
                predictions[training_id] = _ledger(reports[training_id], canonical, family=reference["family"], code="invalid_incumbent")
            elif training_id not in reasons:
                reasons[training_id] = "incumbent_evaluation_unavailable"
        return references, predictions, reasons
    except (ValueError, TypeError, KeyError, StorageError):
        raise TrainingError("invalid_incumbent", "Incumbents require consistent city/mode references, coupled wind outputs and current evaluation ledgers or explicit unavailability reasons.") from None


def _criterion(metric):
    return "brier_score" if metric == Metric.RAIN_PROBABILITY else "circular_rmse" if metric == Metric.WIND_DIRECTION else "rmse"


def _measurement(metric, row_ids, predictions, truths, baseline, min_pairs):
    """Never reduce a baseline cohort to accommodate missing model predictions."""
    criterion = _criterion(metric)
    missing = [row_id for row_id in row_ids if predictions.get((metric.value, row_id)) is None]
    truth = [truths[(metric.value, row_id)] for row_id in row_ids]
    baseline_scores = _scores(truth, [baseline[(metric.value, row_id)] for row_id in row_ids], metric=metric)
    model_scores = _scores(truth, [predictions[(metric.value, row_id)] for row_id in row_ids], metric=metric) if not missing else None
    status = ("insufficient_pairs" if len(row_ids) < min_pairs else "incomplete_coverage" if missing
              else "numeric_overflow" if model_scores[criterion] is None or baseline_scores[criterion] is None else "compared")
    return {"status": status, "criterion": criterion, "n_pairs": len(row_ids), "pair_row_ids": list(row_ids),
            "missing_row_ids": missing, "model": model_scores, "baseline": baseline_scores,
            "model_score": model_scores[criterion] if model_scores else None, "baseline_score": baseline_scores[criterion],
            "beats_baseline": model_scores[criterion] < baseline_scores[criterion] if status == "compared" else None}


def select_champions(candidates, features, dataset, split, baseline, *, incumbent=None, min_pairs=24):
    """Select each output on the full fixed baseline cohort, with coupled wind.

    Candidates are verified registered artifacts evaluated on this dataset.
    Incumbent evaluations must already be screened by the caller for compatible
    contracts and a fit availability cutoff preceding the validation window.
    Missing or incomparable incumbent evidence always retains its reference.
    Strict improvement over both baseline and current incumbent is required.
    """
    if type(min_pairs) is not int or min_pairs < 1:
        raise TrainingError("invalid_config", "Promotion min_pairs must be a positive integer.")
    try:
        features, dataset = validated_snapshots(features, dataset)
        canonical = evaluate_models({}, features, dataset, split, baseline)
    except (AnalyticsError, TrainingError, StorageError, ValueError, TypeError, AttributeError, OverflowError):
        raise TrainingError("invalid_promotion_context", "Promotion requires validated snapshots, their unchanged chronological split and exact unchanged persistence baseline.") from None
    context = {"schema_version": 1, "protocol_version": 1, "city": dataset.city, "mode": dataset.mode,
               "synthetic": dataset.mode == "fixtures", "timezone": features.timezone, "horizon_hours": 24,
               "dataset_id": dataset.dataset_id, "feature_run_id": features.run_id, "as_of": dataset.as_of.isoformat(),
               "source_feature_hash": digest(features.model_dump(mode="json")),
               "source_target_hash": digest(dataset.model_dump(mode="json")), "input_columns": list(feature_names()),
               "rain_event_threshold_mm": dataset.rain_event_threshold_mm}
    if not isinstance(candidates, (list, tuple)):
        raise TrainingError("invalid_promotion_candidate", "Promotion candidates must be a finite list of unique model families.")
    prepared, families, identities = [], set(), set()
    for candidate in candidates:
        item = _candidate(candidate, context=context, split=split, baseline=baseline, canonical=canonical)
        family, training_id = item["reference"]["family"], item["reference"]["training_id"]
        if family in families or training_id in identities:
            raise TrainingError("invalid_promotion_candidate", "Promotion requires one fresh candidate per family and unique training identities.")
        families.add(family)
        identities.add(training_id)
        prepared.append(item)
    # Tie breaking is deterministic. An equal score never replaces an incumbent.
    prepared.sort(key=lambda item: (item["reference"]["family"], item["reference"]["training_id"]))
    previous, current, unavailable = _incumbent(incumbent, context=context, canonical=canonical)
    truths = {(pair["metric"], pair["row_id"]): pair["truth"] for pair in canonical["pairs"]}
    baseline_predictions = {(pair["metric"], pair["row_id"]): pair["prediction"] for pair in baseline["pairs"]}
    measurements, incumbent_scores = {}, {}
    for metric in Metric:
        name, row_ids = metric.value, baseline["pair_row_ids"][metric.value]
        measurements[name] = {
            item["reference"]["training_id"]: _measurement(metric, row_ids, item["predictions"], truths, baseline_predictions, min_pairs)
            for item in prepared}
        reference = previous[name]
        if reference is not None:
            training_id = reference["training_id"]
            if training_id in current:
                incumbent_scores[name] = _measurement(metric, row_ids, current[training_id], truths, baseline_predictions, min_pairs)
            else:
                incumbent_scores[name] = {"status": "unavailable", "reason": unavailable[training_id],
                                          "criterion": _criterion(metric), "n_pairs": len(row_ids), "pair_row_ids": list(row_ids),
                                          "model_score": None}
        else:
            incumbent_scores[name] = None
    outputs = {}
    groups = [(metric,) for metric in Metric if metric not in WIND] + [WIND]
    for group in groups:
        names = [metric.value for metric in group]
        eligible = []
        for item in prepared:
            training_id = item["reference"]["training_id"]
            allowed = True
            for name in names:
                score, old = measurements[name][training_id], incumbent_scores[name]
                if (score["status"] != "compared" or not score["beats_baseline"]
                        or old is not None and (old["status"] != "compared" or not score["model_score"] < old["model_score"])
                        or previous[name] is not None and previous[name] == item["reference"]):
                    allowed = False
            if allowed:
                eligible.append(item)
        winner = min(eligible, key=lambda item: tuple(measurements[name][item["reference"]["training_id"]]["model_score"] for name in names)
                     + (item["reference"]["family"], item["reference"]["training_id"])) if eligible else None
        for name in names:
            old = incumbent_scores[name]
            if winner is not None:
                training_id = winner["reference"]["training_id"]
                decision = "promoted_over_baseline_and_incumbent" if previous[name] else "bootstrapped_over_baseline"
                reference, chosen = winner["reference"], measurements[name][training_id]
            else:
                reference, chosen = previous[name], None
                decision = ("retained_incumbent_uncomparable" if old is not None and old["status"] != "compared"
                            else "retained_incumbent_no_strict_improvement" if reference is not None
                            else "no_candidate_improves_baseline")
            comparison = {"criterion": _criterion(Metric(name)), "n_pairs": len(baseline["pair_row_ids"][name]),
                          "pair_row_ids": list(baseline["pair_row_ids"][name]), "min_pairs": min_pairs,
                          "selected": chosen, "incumbent": old,
                          "candidates": [{"reference": item["reference"], **measurements[name][item["reference"]["training_id"]]}
                                         for item in prepared]}
            if len(group) > 1:
                comparison["coupled_outputs"] = names
                comparison["selection"] = "both wind scores must strictly improve; rank eligible candidates by speed then circular direction error"
            outputs[name] = {"reference": reference, "decision": decision, "promoted": winner is not None, "comparison": comparison}
    return {**context, "outputs": {metric.value: outputs[metric.value] for metric in Metric},
            "split_hash": digest(split), "baseline_hash": digest(baseline), "validation_start": split["validation_start"],
            "fixed_pair_row_ids": baseline["pair_row_ids"], "min_pairs": min_pairs,
            "promoted_output_count": sum(item["promoted"] for item in outputs.values()),
            "policy": {"cohort": "unchanged baseline-eligible measured validation pairs; complete challenger coverage required",
                       "scores": "recomputed from validated full prediction ledgers; stored aggregate scores ignored",
                       "incumbent": "current-window predictions screened for compatible contracts and prior fit availability; otherwise retained",
                       "promotion": "strict improvement over baseline and any comparable incumbent; ties retain incumbent",
                       "wind": "speed and direction reference changes are coupled and require both respective scores to improve",
                       "registry": "selection only; caller verifies artifacts and commits the manifest with registry concurrency control"}}
