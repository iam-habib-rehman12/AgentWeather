"""Regular series, frozen causal replay and statistical output semantics."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from math import isfinite, sin
import unittest
from unittest.mock import patch

import numpy as np

from agentweather.backfill.models import TargetQuality, TargetRow
from agentweather.contracts import HourlyObservation
from agentweather.features.models import FeatureRow, ValueQuality
from agentweather.metrics import Metric
from agentweather.training.artifacts import bundle_bytes
from agentweather.training.models import TrainingError
from agentweather.training.sarimax import SarimaxEstimator, fit_sarimax
from agentweather.training.statistical_models import StatisticalConfig


START = datetime(2026, 11, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
CONFIG = StatisticalConfig(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), min_training_rows=4)


def provenance(hour, *, status="observed", receipt=None):
    return ValueQuality(status=status, source="historical_archive", run_id="source-event",
                        measurement_at=hour, received_at=receipt or hour, age_hours=0)


def target(index, *, value=20.0, metric=Metric.TEMPERATURE, receipt=None):
    origin = START + index * HOUR
    hour = origin + 24 * HOUR
    values = {name: None for name in Metric}
    values[metric] = value
    if metric == Metric.WIND_DIRECTION:
        values[Metric.WIND_SPEED] = 3.0
    qualities = {name: TargetQuality(status="observed", provenance=provenance(hour, receipt=receipt),
                                    derived_from="precipitation_mm" if name == Metric.RAIN_PROBABILITY else None)
                 if scalar is not None else TargetQuality(status="missing")
                 for name, scalar in values.items()}
    return TargetRow(row_id=f"training-{index}", city="Karachi", feature_timestamp=origin,
                     valid_at=hour, partition="partial", features={"x": float(index)},
                     targets=values, target_quality=qualities)


def feature(hour, *, value=20.0, metric=Metric.TEMPERATURE, quality=None):
    values = {name: None for name in Metric}
    if metric == Metric.RAIN_PROBABILITY:
        metric = Metric.PRECIPITATION
    values[metric] = value
    if metric == Metric.WIND_DIRECTION:
        values[Metric.WIND_SPEED] = 3.0
    qualities = {name: quality or provenance(hour) if scalar is not None else ValueQuality(status="missing")
                 for name, scalar in values.items()}
    return FeatureRow(city="Karachi", hour=hour, observed=HourlyObservation(city="Karachi", observed_at=hour),
                      feature_values=values, quality=qualities, observation_quality=qualities,
                      features={"x": 0.0})


class FakeResult:
    def __init__(self, values, *, params=None, converged=True):
        self.values = np.asarray(values, dtype=float)
        finite = self.values[np.isfinite(self.values)]
        self.last = float(finite[-1]) if len(finite) else 0.0
        self.params = np.asarray([.5, 1.] if params is None else params)
        self.param_names = ["ar.L1", "sigma2"]
        self.mle_retvals = {"converged": converged, "iterations": 2}
        self.llf, self.aic = -20., 44.
        self.extended = []

    def extend(self, values, **kwargs):
        result = FakeResult(np.concatenate([self.values, np.asarray(values)]), params=self.params)
        result.extended = self.extended + [list(values)]
        return result

    def forecast(self, *, steps):
        return self.last + np.arange(1, steps + 1, dtype=float)


class FakeModel:
    created = []

    def __init__(self, values, **kwargs):
        self.values, self.kwargs = np.asarray(values), kwargs
        self.created.append(self)

    def fit(self, **kwargs):
        self.fit_kwargs = kwargs
        return FakeResult(self.values)


class SarimaxEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.rows = [target(index, value=20.0 + index) for index in range(8)]
        FakeModel.created = []
        mock = patch("statsmodels.tsa.statespace.sarimax.SARIMAX", FakeModel)
        mock.start()
        self.addCleanup(mock.stop)

    def fit(self, rows=None, metric=Metric.TEMPERATURE, **kwargs):
        return fit_sarimax(metric, self.rows if rows is None else rows, config=CONFIG,
                          training_cutoff=START + 40 * HOUR, **kwargs)

    def rejection(self, rows, code, **kwargs):
        with self.assertRaises(TrainingError) as failure:
            self.fit(rows, **kwargs)
        self.assertEqual(failure.exception.code, code)

    def test_unordered_empty_sarimax_terms_have_a_stable_serialized_identity(self):
        def fit_with_order(terms):
            fitted = FakeResult([10., 11., 12.])
            fitted._params_ar = fitted.params[:1]
            for term in terms:
                setattr(fitted, term, np.empty(0))
            with patch.object(FakeModel, "fit", return_value=fitted):
                estimator = self.fit()
            np.testing.assert_array_equal(fitted._params_ar, [.5])
            self.assertTrue(all(getattr(fitted, term).size == 0 for term in terms))
            return bundle_bytes(estimator)

        terms = ["_params_ma", "_params_seasonal_ar", "_params_seasonal_ma"]
        self.assertEqual(fit_with_order(terms), fit_with_order(terms[::-1]))

    def test_fit_uses_regular_measured_target_times_and_fixed_configuration(self):
        estimator = self.fit()
        model = FakeModel.created[0]
        self.assertEqual(model.values.tolist(), [20.0 + index for index in range(8)])
        self.assertEqual(model.kwargs["order"], CONFIG.order)
        self.assertEqual(model.kwargs["seasonal_order"], CONFIG.seasonal_order)
        self.assertTrue(model.kwargs["enforce_stationarity"])
        self.assertEqual(model.fit_kwargs["maxiter"], CONFIG.maxiter)
        self.assertEqual(estimator.training_start, START + 24 * HOUR)
        self.assertEqual(estimator.training_end, START + 31 * HOUR)
        self.assertEqual(estimator.training_count, 8)
        self.assertEqual(estimator.preprocessing["forecast_steps"], 24)

    def test_missing_rows_and_missing_labels_stay_nan_at_their_exact_hours(self):
        rows = [row for index, row in enumerate(self.rows) if index != 3]
        rows[4] = target(5, value=None)
        estimator = self.fit(rows)
        values = FakeModel.created[0].values
        self.assertEqual(len(values), 8)
        self.assertTrue(np.isnan(values[3]))
        self.assertTrue(np.isnan(values[5]))
        self.assertEqual(estimator.training_count, 6)
        self.assertEqual(estimator.preprocessing["missing_series_hour_count"], 2)

    def test_forecast_returns_the_24th_step_after_filtering_origin_hour(self):
        estimator = self.fit()
        origin = estimator.training_end + HOUR
        row = feature(origin, value=50.0)
        self.assertEqual(estimator.predict([row], history=[row]), [74.0])

    def test_future_values_and_retrospective_observations_do_not_change_earlier_prediction(self):
        estimator = self.fit()
        origin = estimator.training_end + HOUR
        row = feature(origin, value=50.0)
        future = feature(origin + HOUR, value=999.0)
        first = estimator.predict([row], history=[row, future])
        changed = future.model_copy(update={"feature_values": {**future.feature_values, Metric.TEMPERATURE: -999.0}})
        altered_row = row.model_copy(update={"observed": row.observed.model_copy(update={"temperature_c": 99999.0})})
        self.assertEqual(first, estimator.predict([altered_row], history=[altered_row, changed]))

    def test_carry_late_receipt_and_unknown_source_are_missing_filter_measurements(self):
        estimator = self.fit()
        origin = estimator.training_end + HOUR
        for quality in (provenance(origin, status="carried"), provenance(origin, receipt=origin + timedelta(minutes=1)),
                        provenance(origin).model_copy(update={"source": "unknown_provider"})):
            row = feature(origin, value=99., quality=quality)
            self.assertEqual(estimator.predict([row], history=[row]), [51.0])

    def test_sparse_replay_propagates_gap_hours_and_preserves_origin_order(self):
        estimator = self.fit()
        first = feature(estimator.training_end + HOUR, value=40.)
        last = feature(estimator.training_end + 3 * HOUR, value=60.)
        with patch.object(FakeResult, "extend", autospec=True, side_effect=FakeResult.extend) as extend:
            self.assertEqual(estimator.predict([last, first, last], history=[first, last]), [84., 64., 84.])
            second = extend.call_args_list[1].args[1]
            self.assertTrue(np.isnan(second[0]))
            self.assertEqual(second[1], 60.)
            self.assertEqual(extend.call_args_list[0].kwargs["trend_offset"], 9)
            self.assertEqual(extend.call_args_list[1].kwargs["trend_offset"], 10)

    def test_predictions_do_not_refit_or_mutate_persisted_parameters_or_state(self):
        estimator = self.fit()
        before = deepcopy(estimator.results["value"].values)
        parameters = estimator.results["value"].params.copy()
        rows = [feature(estimator.training_end + index * HOUR, value=40. + index) for index in range(1, 4)]
        first = estimator.predict(rows, history=rows)
        second = estimator.predict(rows, history=rows)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(estimator.results["value"].values, before)
        np.testing.assert_array_equal(estimator.results["value"].params, parameters)
        self.assertEqual(estimator.results["value"].extended, [])
        self.assertEqual(len(FakeModel.created), 1)

    def test_delayed_training_receipt_prevents_forecasts_before_state_availability(self):
        rows = self.rows[:-1] + [target(7, value=27., receipt=START + 32 * HOUR + timedelta(minutes=1))]
        estimator = self.fit(rows)
        row = feature(START + 32 * HOUR)
        with self.assertRaises(TrainingError) as failure:
            estimator.predict([row], history=[row])
        self.assertEqual(failure.exception.code, "statistical_origin_before_fit")

    def test_nonconvergence_and_nonfinite_parameters_reject_the_model(self):
        for result, code in ((FakeResult([1], converged=False), "statistical_nonconvergence"),
                             (FakeResult([1], params=[float("nan")]), "statistical_invalid_fit")):
            with patch.object(FakeModel, "fit", return_value=result):
                with self.assertRaises(TrainingError) as failure:
                    self.fit()
                self.assertEqual(failure.exception.code, code)

    def test_invalid_training_window_cutoff_and_future_partition_are_rejected(self):
        self.rejection([self.rows[1], self.rows[0]], "invalid_statistical_training_window")
        self.rejection([self.rows[0], self.rows[0]], "invalid_statistical_training_window")
        self.rejection(self.rows[:-1] + [self.rows[-1].model_copy(update={"city": "Lahore"})],
                       "invalid_statistical_training_window")
        self.rejection(self.rows[:-1] + [self.rows[-1].model_copy(update={"partition": "forecast_only"})],
                       "invalid_statistical_training_window")
        with self.assertRaises(TrainingError) as failure:
            fit_sarimax(Metric.TEMPERATURE, self.rows, config=CONFIG, training_cutoff=self.rows[-1].valid_at)
        self.assertEqual(failure.exception.code, "invalid_statistical_training_window")

    def test_late_or_unmeasured_target_provenance_cannot_enter_fitting(self):
        for quality in (TargetQuality(status="missing"), TargetQuality(status="observed", provenance=provenance(self.rows[-1].valid_at, receipt=START + 40 * HOUR))):
            altered = self.rows[-1].model_copy(update={"target_quality": {**self.rows[-1].target_quality, Metric.TEMPERATURE: quality}})
            self.rejection(self.rows[:-1] + [altered], "invalid_statistical_target")

    def test_insufficient_or_invalid_labels_are_rejected_without_fitting(self):
        self.rejection(self.rows[:3], "insufficient_statistical_training_labels")
        invalid = self.rows[0].model_copy(update={"targets": {**self.rows[0].targets, Metric.TEMPERATURE: float("inf")}})
        self.rejection([invalid], "invalid_statistical_value")

    def test_rain_uses_binary_targets_precipitation_updates_and_bounded_proxy(self):
        rows = [target(index, value=float(index % 2), metric=Metric.RAIN_PROBABILITY) for index in range(8)]
        estimator = self.fit(rows, metric=Metric.RAIN_PROBABILITY, rain_event_threshold_mm=.5)
        self.assertEqual(FakeModel.created[-1].values.tolist(), [float(index % 2) for index in range(8)])
        row = feature(estimator.training_end + HOUR, value=2., metric=Metric.RAIN_PROBABILITY)
        self.assertEqual(estimator.predict([row], history=[row]), [1.])
        self.assertIn("uncalibrated", estimator.preprocessing["probability"])
        bad = rows[:-1] + [target(7, value=.7, metric=Metric.RAIN_PROBABILITY)]
        self.rejection(bad, "invalid_statistical_target", metric=Metric.RAIN_PROBABILITY)

    def test_scalar_forecasts_are_clipped_to_canonical_bounds(self):
        rows = [target(index, value=90., metric=Metric.HUMIDITY) for index in range(8)]
        estimator = self.fit(rows, metric=Metric.HUMIDITY)
        row = feature(estimator.training_end + HOUR, value=99., metric=Metric.HUMIDITY)
        self.assertEqual(estimator.predict([row], history=[row]), [100.])
        with patch.object(FakeResult, "forecast", return_value=np.repeat(-2., 24)):
            estimator = self.fit([target(index, value=3., metric=Metric.WIND_SPEED) for index in range(8)], metric=Metric.WIND_SPEED)
            row = feature(estimator.training_end + HOUR, value=3., metric=Metric.WIND_SPEED)
            self.assertEqual(estimator.predict([row], history=[row]), [0.])

    def test_direction_uses_components_and_handles_wraparound_and_cancelling_vectors(self):
        rows = [target(index, value=359., metric=Metric.WIND_DIRECTION) for index in range(8)]
        estimator = self.fit(rows, metric=Metric.WIND_DIRECTION)
        self.assertEqual(set(estimator.results), {"sin", "cos"})
        origin = feature(estimator.training_end + HOUR, value=1., metric=Metric.WIND_DIRECTION)
        with patch.object(FakeResult, "forecast", autospec=True, side_effect=lambda result, steps: np.repeat(result.last, steps)):
            self.assertAlmostEqual(estimator.predict([origin], history=[origin])[0], 1.)
        with patch.object(FakeResult, "forecast", return_value=np.zeros(24)):
            self.assertEqual(estimator.predict([origin], history=[origin]), [None])

    def test_direction_labels_without_positive_speed_are_excluded(self):
        rows = [target(index, value=359., metric=Metric.WIND_DIRECTION) for index in range(8)]
        for index in (1, 2):
            rows[index] = rows[index].model_copy(update={"targets": {**rows[index].targets, Metric.WIND_SPEED: 0. if index == 1 else None}})
        estimator = self.fit(rows, metric=Metric.WIND_DIRECTION)
        self.assertEqual(estimator.training_count, 6)
        self.assertTrue(np.isnan(FakeModel.created[0].values[1:3]).all())

    def test_prediction_history_must_match_city_unique_hours_and_origin_content(self):
        estimator = self.fit()
        row = feature(estimator.training_end + HOUR)
        for requested, history in (([row], []), ([row], [row, row]),
                                   ([row.model_copy(update={"city": "Lahore"})], [row]),
                                   ([row], [row.model_copy(update={"feature_values": {**row.feature_values, Metric.TEMPERATURE: 21.}})])):
            with self.assertRaises(TrainingError) as failure:
                estimator.predict(requested, history=history)
            self.assertEqual(failure.exception.code, "invalid_statistical_history")
        self.assertEqual(estimator.predict([], history=[]), [])


class RealSarimaxSmokeTests(unittest.TestCase):
    def test_linear_trend_replay_is_invariant_to_origin_batching(self):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        values = np.arange(120, dtype=float) / 5 + 1
        fitted = SARIMAX(values, order=(0, 0, 0), seasonal_order=(0, 0, 0, 0), trend="ct").filter([1., .2, 1.])
        start, end = START + 24 * HOUR, START + 143 * HOUR
        estimator = SarimaxEstimator(Metric.TEMPERATURE, "Karachi", 120, start, end, end,
                                     0., {"value": fitted}, {"trend": "ct"})
        history = [feature(end + index * HOUR, value=25 + index / 5) for index in range(1, 7)]
        batched = estimator.predict(history, history=history)
        separate = [estimator.predict([row], history=history)[0] for row in history]
        np.testing.assert_allclose(batched, separate, atol=1e-10)

    def test_real_fit_and_replay_are_finite_and_reproducible(self):
        rows = [target(index, value=20 + 3 * sin(index / 9) + .01 * index) for index in range(120)]
        config = StatisticalConfig(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), min_training_rows=72, maxiter=100)
        estimator = fit_sarimax(Metric.TEMPERATURE, rows, config=config, training_cutoff=START + 144 * HOUR)
        history = [feature(estimator.training_end + index * HOUR, value=23 + sin(index / 4)) for index in range(1, 7)]
        parameters = estimator.results["value"].params.copy()
        first, second = estimator.predict(history, history=history), estimator.predict(history, history=history)
        self.assertTrue(all(isfinite(value) for value in first))
        self.assertEqual(first, second)
        np.testing.assert_array_equal(estimator.results["value"].params, parameters)


if __name__ == "__main__":
    unittest.main()
