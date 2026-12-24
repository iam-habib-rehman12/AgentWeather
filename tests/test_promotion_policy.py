"""Promotion uses fixed measured cohorts and current incumbent predictions."""

from copy import deepcopy
from math import isfinite
import unittest

from agentweather.analytics.demo import demo_snapshots
from agentweather.analytics.evaluation import chronological_split, evaluate_baseline
from agentweather.config import Settings
from agentweather.metrics import METRIC_SPECS, Metric
from agentweather.registry.backend import model_name
from agentweather.storage.schema import digest
from agentweather.training.evaluation import evaluate_models
from agentweather.training.models import TrainingError


FAMILIES = ("classical_random_forest", "statistical_sarimax", "deep_lstm")


class PerfectFixtureModel:
    """Artificial scoring fixture; it is never trained or registered."""
    training_count = 225

    def __init__(self, metric):
        self.metric = metric

    def predict(self, rows):
        return [row.targets[self.metric] for row in rows]


class PromotionPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agentweather.registry.promotion import select_champions
        cls.select_champions = staticmethod(select_champions)
        cls.settings = Settings(_env_file=None)
        cls.features, cls.dataset = demo_snapshots(cls.settings)
        cls.split = chronological_split(cls.dataset)
        cls.baseline = evaluate_baseline(cls.features, cls.dataset, cls.split)
        cls.perfect = evaluate_models({metric: PerfectFixtureModel(metric) for metric in Metric},
                                     cls.features, cls.dataset, cls.split, cls.baseline)
        cls.metadata = {
            "schema_version": 1, "protocol_version": 1, "city": cls.dataset.city,
            "mode": cls.dataset.mode, "synthetic": True, "timezone": cls.features.timezone,
            "horizon_hours": 24, "dataset_id": cls.dataset.dataset_id,
            "feature_run_id": cls.features.run_id, "as_of": cls.dataset.as_of.isoformat(),
            "source_feature_hash": digest(cls.features.model_dump(mode="json")),
            "source_target_hash": digest(cls.dataset.model_dump(mode="json")),
            "input_columns": sorted(cls.features.rows[0].features),
            "rain_event_threshold_mm": cls.dataset.rain_event_threshold_mm,
            "split": cls.split,
        }

    def candidate(self, family=FAMILIES[0], *, label=None, offsets=None, missing=None):
        offsets = {metric.value: .01 for metric in Metric} | (offsets or {})
        offsets[Metric.WIND_DIRECTION.value] = (offsets or {}).get(Metric.WIND_DIRECTION.value, 1.0)
        report = deepcopy(self.perfect)
        report["model"] = family
        missing = missing or {}
        for pair in report["pairs"]:
            metric = Metric(pair["metric"])
            actual = pair["truth"]
            value = actual + offsets[metric.value] if actual is not None else None
            if value is not None:
                if metric == Metric.WIND_DIRECTION:
                    value %= 360
                else:
                    spec = METRIC_SPECS[metric]
                    if spec.minimum is not None:
                        value = max(spec.minimum, value)
                    if spec.maximum is not None and not spec.maximum_exclusive:
                        value = min(spec.maximum, value)
            if pair["row_id"] in missing.get(metric.value, set()):
                value = None
            pair["prediction"] = value
            pair["prediction_unavailable_reason"] = "fixture_missing" if value is None else None
            pair["matched_baseline"] = value is not None and pair["baseline_prediction"] is not None
            error = value - actual if value is not None and actual is not None else None
            pair["error"] = error
            pair["absolute_error"] = abs(error) if error is not None else None
            if metric == Metric.WIND_DIRECTION:
                pair["circular_error"] = (error + 180) % 360 - 180 if error is not None else None
        document = deepcopy(self.metadata)
        document["family"] = family
        document["training_id"] = digest({"family": family, "label": label or family,
                                           "offsets": offsets,
                                           "missing": {key: sorted(value) for key, value in missing.items()}})
        document["evaluation"] = report
        document["fitted_outputs"] = [metric.value for metric in Metric]
        document["model_sha256"] = "a" * 64
        reference = {"backend": "local", "model_name": model_name(self.dataset.city, self.dataset.mode, family, document["training_id"]), "version": 1,
                     "training_id": document["training_id"], "family": family,
                     "city": self.dataset.city, "mode": self.dataset.mode,
                     "model_sha256": document["model_sha256"], "artifact_manifest_hash": "b" * 64}
        return {"document": document, "evaluation": report, "reference": reference}

    def incumbent(self, candidate):
        outputs = {metric.value: {"reference": deepcopy(candidate["reference"]),
                                  "decision": "promoted", "promoted": True,
                                  "comparison": {"criterion": "rmse", "model_score": 999.0}}
                   for metric in Metric}
        return {"manifest": {"city": self.dataset.city, "mode": self.dataset.mode,
                             "outputs": outputs},
                "evaluations": {candidate["reference"]["training_id"]: candidate["evaluation"]},
                "unavailable": {}}

    def select(self, candidates, *, incumbent=None, min_pairs=24, split=None, baseline=None):
        return self.select_champions(candidates, self.features, self.dataset,
                                     self.split if split is None else split,
                                     self.baseline if baseline is None else baseline,
                                     incumbent=incumbent, min_pairs=min_pairs)

    def reject(self, candidates, code, **kwargs):
        with self.assertRaises(TrainingError) as failure:
            self.select(candidates, **kwargs)
        self.assertEqual(failure.exception.code, code)

    def test_bootstrap_requires_strict_improvement_over_baseline_for_each_output(self):
        candidate = self.candidate()
        result = self.select([candidate])
        self.assertEqual((result["city"], result["mode"]), (self.dataset.city, "fixtures"))
        for metric in Metric:
            output = result["outputs"][metric.value]
            if metric == Metric.UV:
                self.assertFalse(output["promoted"])
                self.assertIsNone(output["reference"])
            else:
                self.assertTrue(output["promoted"])
                self.assertEqual(output["reference"], candidate["reference"])

    def test_best_candidate_is_rescored_instead_of_using_forged_summary_scores(self):
        worse = self.candidate(FAMILIES[0], offsets={"temperature_c": .04})
        better = self.candidate(FAMILIES[2], offsets={"temperature_c": .005})
        worse["evaluation"]["metrics"]["temperature_c"]["rmse"] = 0.0
        better["evaluation"]["metrics"]["temperature_c"]["rmse"] = 999.0
        output = self.select([worse, better])["outputs"]["temperature_c"]
        self.assertTrue(output["promoted"])
        self.assertEqual(output["reference"], better["reference"])

    def test_incomplete_challenger_cannot_shrink_the_fixed_reference_cohort(self):
        complete = self.candidate(FAMILIES[0], offsets={"temperature_c": .02})
        row_id = self.baseline["pair_row_ids"]["temperature_c"][-1]
        incomplete = self.candidate(FAMILIES[2], offsets={"temperature_c": .001},
                                    missing={"temperature_c": {row_id}})
        output = self.select([complete, incomplete])["outputs"]["temperature_c"]
        self.assertEqual(output["reference"], complete["reference"])
        self.assertTrue(output["promoted"])
        self.assertIn("comparison", output)

    def test_insufficient_fixed_pairs_never_bootstraps_a_model(self):
        result = self.select([self.candidate()], min_pairs=64)
        self.assertTrue(all(not output["promoted"] and output["reference"] is None
                            for output in result["outputs"].values()))

    def test_incumbent_current_window_predictions_override_its_old_stored_score(self):
        current = self.candidate(FAMILIES[0], offsets={"temperature_c": .005})
        challenger = self.candidate(FAMILIES[2], offsets={"temperature_c": .02})
        old = self.incumbent(current)
        old["manifest"]["outputs"]["temperature_c"]["comparison"] = {"model_score": 999.0}
        output = self.select([challenger], incumbent=old)["outputs"]["temperature_c"]
        self.assertFalse(output["promoted"])
        self.assertEqual(output["reference"], current["reference"])

    def test_equal_incumbent_score_retains_the_incumbent(self):
        current = self.candidate(FAMILIES[0], offsets={"temperature_c": .01})
        challenger = self.candidate(FAMILIES[2], offsets={"temperature_c": .01})
        output = self.select([challenger], incumbent=self.incumbent(current))["outputs"]["temperature_c"]
        self.assertFalse(output["promoted"])
        self.assertEqual(output["reference"], current["reference"])

    def test_challenger_must_improve_both_baseline_and_incumbent(self):
        current = self.candidate(FAMILIES[0], offsets={"temperature_c": .05})
        challenger = self.candidate(FAMILIES[2], offsets={"temperature_c": .02})
        output = self.select([challenger], incumbent=self.incumbent(current))["outputs"]["temperature_c"]
        self.assertTrue(output["promoted"])
        self.assertEqual(output["reference"], challenger["reference"])
        bad = self.candidate(FAMILIES[2], offsets={"temperature_c": .1})
        poor_current = self.candidate(FAMILIES[0], offsets={"temperature_c": .2})
        output = self.select([bad], incumbent=self.incumbent(poor_current))["outputs"]["temperature_c"]
        self.assertFalse(output["promoted"])
        self.assertEqual(output["reference"], poor_current["reference"])

    def test_wind_pair_cannot_mix_families_or_improve_only_one_component(self):
        current = self.candidate(FAMILIES[0], offsets={"wind_speed_mps": .1, "wind_direction_deg": 5.0})
        speed_only = self.candidate(FAMILIES[2], offsets={"wind_speed_mps": .01, "wind_direction_deg": 10.0})
        outputs = self.select([speed_only], incumbent=self.incumbent(current))["outputs"]
        for name in ("wind_speed_mps", "wind_direction_deg"):
            self.assertFalse(outputs[name]["promoted"])
            self.assertEqual(outputs[name]["reference"], current["reference"])

    def test_wind_pair_that_improves_both_components_is_promoted_atomically(self):
        current = self.candidate(FAMILIES[0], offsets={"wind_speed_mps": .1, "wind_direction_deg": 5.0})
        better = self.candidate(FAMILIES[2], offsets={"wind_speed_mps": .01, "wind_direction_deg": 1.0})
        outputs = self.select([better], incumbent=self.incumbent(current))["outputs"]
        for name in ("wind_speed_mps", "wind_direction_deg"):
            self.assertTrue(outputs[name]["promoted"])
            self.assertEqual(outputs[name]["reference"], better["reference"])

    def test_uncomparable_incumbent_is_retained_without_using_stale_scores(self):
        current, challenger = self.candidate(FAMILIES[0]), self.candidate(FAMILIES[2])
        old = self.incumbent(current)
        old["evaluations"] = {}
        old["unavailable"] = {current["reference"]["training_id"]: "fit_crosses_validation_boundary"}
        outputs = self.select([challenger], incumbent=old)["outputs"]
        self.assertTrue(all(not output["promoted"] for output in outputs.values()))
        self.assertTrue(all(output["reference"] == current["reference"] for output in outputs.values()))

    def test_changed_candidate_context_or_reference_is_rejected(self):
        cases = ("city", "mode", "timezone", "horizon_hours", "protocol_version", "dataset_id",
                 "feature_run_id", "source_feature_hash", "source_target_hash", "input_columns", "rain_event_threshold_mm")
        for field in cases:
            with self.subTest(field=field):
                candidate = self.candidate()
                value = candidate["document"][field]
                candidate["document"][field] = [] if isinstance(value, list) else 999 if isinstance(value, (float, int)) else "mismatch"
                self.reject([candidate], "invalid_promotion_candidate")
        candidate = self.candidate()
        candidate["reference"]["training_id"] = "f" * 64
        self.reject([candidate], "invalid_promotion_candidate")

    def test_duplicate_family_or_training_identity_is_rejected(self):
        candidate = self.candidate()
        same_family = self.candidate(label="another_same_family")
        self.reject([candidate, same_family], "invalid_promotion_candidate")
        duplicate = self.candidate(FAMILIES[2])
        duplicate["document"]["training_id"] = candidate["document"]["training_id"]
        duplicate["reference"]["training_id"] = candidate["document"]["training_id"]
        self.reject([candidate, duplicate], "invalid_promotion_candidate")

    def test_foreign_truth_or_eligibility_cannot_change_the_measured_cohort(self):
        for changes in ({"truth": 999.0}, {"eligible_label": False}, {"feature_timestamp": "2020-01-01T00:00:00Z"}):
            with self.subTest(changes=changes):
                candidate = self.candidate()
                candidate["evaluation"]["pairs"][0].update(changes)
                self.reject([candidate], "invalid_promotion_predictions")

    def test_nonfinite_nonnumeric_or_out_of_range_predictions_are_rejected(self):
        for prediction in (float("nan"), float("inf"), True, "0.1", -1.0):
            with self.subTest(prediction=prediction):
                candidate = self.candidate()
                next(pair for pair in candidate["evaluation"]["pairs"] if pair["metric"] == "rain_probability")["prediction"] = prediction
                self.reject([candidate], "invalid_promotion_predictions")

    def test_duplicate_missing_or_foreign_ledger_rows_are_rejected(self):
        for mutation in ("duplicate", "missing", "foreign"):
            with self.subTest(mutation=mutation):
                candidate = self.candidate()
                pairs = candidate["evaluation"]["pairs"]
                if mutation == "duplicate":
                    pairs.append(deepcopy(pairs[0]))
                elif mutation == "missing":
                    pairs.pop()
                else:
                    pairs[0]["row_id"] = "foreign-origin"
                self.reject([candidate], "invalid_promotion_predictions")

    def test_changed_split_or_baseline_is_not_an_accepted_promotion_context(self):
        split = deepcopy(self.split)
        split["train_row_ids"] = split["train_row_ids"][1:]
        self.reject([self.candidate()], "invalid_promotion_context", split=split)
        baseline = deepcopy(self.baseline)
        baseline["pairs"][0]["truth"] += 99
        self.reject([self.candidate()], "invalid_promotion_context", baseline=baseline)

    def test_invalid_minimum_and_inconsistent_incumbent_wind_pair_are_rejected(self):
        for minimum in (True, 0, -1, 1.5):
            with self.subTest(minimum=minimum):
                self.reject([self.candidate()], "invalid_config", min_pairs=minimum)
        old = self.incumbent(self.candidate())
        old["manifest"]["outputs"]["wind_direction_deg"]["reference"] = self.candidate(FAMILIES[2])["reference"]
        self.reject([self.candidate(FAMILIES[1])], "invalid_incumbent", incumbent=old)


if __name__ == "__main__":
    unittest.main()
