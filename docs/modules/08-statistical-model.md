# Module 8 checkpoint: Statistical model (SARIMAX)

**Implemented and verified offline.** SARIMAX is the second fitted model family.
It uses the same complete feature-store snapshots, exact +24-hour target labels,
purged chronological split and daily baseline as Modules 6 and 7. Real Karachi
performance and the live Hopsworks round-trip still require real observations,
credentials and a compatible SDK runtime. Registry promotion is Module 9.

## Run this module

From the project folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[statistical]'
.\.venv\Scripts\python.exe -m agentweather train-statistical-demo --json
```

The default demonstration reuses the 336 artificial hourly observations from
Module 6. All eight output models fit successfully, with nine SARIMAX component
fits because wind direction has separate sine and cosine series. The common
split has 225 training origins, 24 purged origins, 63 validation origins and
24 forecasting-only origins. Every output has 63 full validation pairs and
63 common persistence pairs. These synthetic scores verify implementation and
do not establish real Karachi model performance.

Read a complete real target dataset and its linked FeatureRun from Hopsworks:

```powershell
.\.venv\Scripts\python.exe -m agentweather train-statistical --backend hopsworks --mode live --dataset-id YOUR_TARGET_DATASET_ID --json
```

The dataset ID comes from the earlier target/backfill/store commands. The same
repository path is tested offline using `--backend local --database PATH`.
Linked validated file exports are also supported:

```powershell
.\.venv\Scripts\python.exe -m agentweather train-statistical --mode live --feature-file data/features/live/features.json --target-file data/targets/live/targets.json --json
```

Use actual filenames from the earlier modules. Both snapshots must match city,
mode, cutoff and measured target lineage. Keep complete feature context, as
required by Module 7's recomputation checks. A target export can select a
subrange of the full FeatureRun. Mixed fixture/live inputs, changed engineered
columns, future receipts and inconsistent label lineage are rejected.

Controls include `--order p d q`, `--seasonal-order P D Q hours`, `--trend`,
`--maxiter`, `--min-training-rows`, `--validation-fraction`, an aware hourly
`--validation-start`, and `--output-dir`. Set orders before examining validation.
There is no holdout-based order search or automatic parameter tuning.

Exit code `0` means all eight outputs trained and scored, including a labelled
successful demo. Code `1` means partial fit/score coverage or a dependency/service
failure. Code `2` means invalid input, configuration, split or artifact conflict.
An output with too few labels or an optimizer that does not converge is recorded
as unavailable. No fallback silently substitutes another model.

## Training series and availability

The parameter fit uses only the unchanged split's training TargetRows. Each
measured target enters the series at its `valid_at` hour, rather than at its
origin 24 hours earlier. The series is reindexed to a regular UTC hourly grid
between the training window's first and last valid times. Missing labels and
missing rows retain their hourly slots as NaN; they are not imputed into truth.
Both the valid times and every fitted label receipt must strictly precede the
validation boundary.

For the default demo, the parameter-fit series runs from 2026-11-02 00:00 UTC
through 2026-11-11 08:00 UTC. The first validation origin is 2026-11-11 09:00 UTC.
After incorporating the causal measurement at that origin, the model forecasts
24 steps to 2026-11-12 09:00 UTC. That is the same valid time scored for the
classical model and daily persistence at this origin.

Each output fits SARIMAX with order `(1, 0, 0)`, seasonal order `(1, 0, 0, 24)`,
constant trend, stationarity/invertibility constraints and a maximum of 100
L-BFGS iterations. The default minimum is 72 measured training labels per
output. This is an implementation guard, not a claim that three days establish
adequate coverage or scientific reliability. The initial family uses endogenous
measurement history; the 446 engineered columns are verified as snapshot
context but are not exogenous regressors.

Saved diagnostics include the hourly series bounds, measured/missing counts,
availability time, optimizer convergence and iteration counts, likelihood, AIC,
fitted parameter names/values and warning categories. Nonconvergence or nonfinite
fits leave the output unavailable. Warning categories remain visible even when
the optimizer converges.

## Rolling-origin forecasting

Model parameters remain frozen after the training fit. For each validation
origin, a copied state advances from the training endpoint through every
intervening UTC hour. It uses only the causal input view: measured values in
that hour, received by that hour. Carried values, unavailable hours and late
retrospective observations remain NaN for filtering. The Kalman filter propagates
latent state over these gaps without creating measured labels.

After reaching the origin, the model forecasts exactly 24 hourly steps.
Newly available measurements can condition later origins, including earlier
scored outcomes once they are causally observed. This is rolling-origin state
conditioning; it does not refit parameters using validation data. Future rows
cannot enter an earlier prediction. Stored fitted results remain unchanged, and
repeated or reordered prediction requests replay from the same fitted state.

Linear-trend configurations use a cumulative trend offset across replay segments.
This avoids statsmodels resetting trend time when extending successive short
segments. The batched-versus-independent prediction check covers that behavior.

## Output and comparison policy

Scalar outputs are clipped to canonical ranges. Rain learns the observed binary
rain/no-rain event derived from accumulation and the dataset's recorded threshold.
Its Gaussian conditional mean, clipped to [0, 1], is an **uncalibrated statistical
probability proxy**. It is not presented as a calibrated classifier. Brier score
accompanies RMSE, MAE and R².

Direction fits separate sine and cosine series, reconstructs a heading in
[0, 360), and leaves cancelling vectors undefined. A training direction label
requires positive measured target speed. Replay direction inputs require positive
causal measured speed. Final predicted direction requires positive predicted
speed from the independently fitted speed model. Circular RMSE and MAE accompany
the scalar scores.

The common scorer reports full measured validation coverage separately from the
model/baseline intersection. Both predictors are rescored on exactly the same
pair IDs. RMSE is the scalar comparison criterion; probability uses Brier score
and direction uses circular RMSE. Ties do not count as improvements.

The default synthetic demonstration produces:

| Output | Common-pair criterion | SARIMAX | Persistence | Improved |
|---|---|---:|---:|---|
| AQI | RMSE | 0.12577 | 0.70000 | Yes |
| Temperature | RMSE, °C | 0.06628 | 0.08000 | Yes |
| Precipitation | RMSE, mm | 0.50259 | 0.74706 | Yes |
| Rain probability | Brier score | 0.08608 | 0.19048 | Yes |
| Humidity | RMSE, percentage points | 0.09507 | 0.10000 | Yes |
| UV | RMSE | 0.00025 | 0.00000 | No |
| Wind speed | RMSE, m/s | 0.22616 | 0.20119 | No |
| Wind direction | Circular RMSE, degrees | 108.82215 | 98.00000 | No |

Every entry uses 63 pairs. Five artificial outputs beat persistence and three
do not. No overall champion or registry promotion is declared. The standalone
report includes full RMSE/MAE/R², circular/Brier scores, common-pair counts, fit
diagnostics and a scientific figure. The UV ratio is undefined because baseline
error is zero.

## Artifacts and inference interface

Artifacts use their own mode-separated tree:
`artifacts/statistical/<live-or-fixtures>/<training-content-id>/`.

```text
training.json          Orders, versions, source hashes, series bounds and fit diagnostics
split.json             Unchanged common train/purge/validation/forecast-only origin IDs
baseline.json          Original daily persistence scores and provenance
evaluation.json        Full/common scores, predictions, exclusions and label provenance
model.joblib           Frozen fitted SARIMAX component results and context metadata
model_vs_baseline.png   Exportable scientific comparison figure
report.html            Standalone report with embedded figure
manifest.json          Checksums for the complete artifact set
```

Classical and statistical models share immutable staging/manifest publication
and the common pair scorer, with separate family metadata, bundles and renderers.
Repetition reuses verified identical content. Changed, incomplete or conflicting
artifacts are rejected without overwriting them. Family, city, mode and exact
runtime versions are checked before deserialization. Estimator type, component
keys, training counts/bounds, availability and threshold are cross-checked
against the evaluated metadata.

`load_statistical(path, expected_city="Karachi", expected_mode="fixtures",
trusted=True)` returns a `StatisticalBundle`. Call
`bundle.predict(origin_rows, history=full_feature_rows)` with FeatureRows in the
fitted city/schema. The full causal history supplies intervening observations;
the origin rows choose the forecasts. The result preserves requested order and
contains one list per output, with missing values for unfitted outputs or
undefined direction. Joblib requires a caller-trusted artifact source; a
checksum verifies integrity, not trust in an unknown downloaded model.

The actual default demo was repeated with identical artifact reuse. Trusted
reloads reproduced every saved validation prediction and produced repeatable
predictions for the newest 24 forecasting-only origins.

## Verification and next module

The first eight modules have **401 passing tests**, including **38 Module 8
checks**. The broad regression run passed 382 tests, and the remaining 19
statistical integration cases passed their focused checks. Shared artifact
changes also passed the classical artifact checks.

Estimator checks cover regular missing-hour grids, measured target provenance,
strict fit receipts, frozen parameters/state, exact +24 lead time, future/late
data invariance, rain bounds, circular wind, nonconvergence and cumulative linear
trend offsets. Integration checks cover the shared split and pair scorer, partial
model coverage, file/local-store commands, trusted loading, corrupted artifacts,
family/runtime isolation, malformed contexts and four-service secret redaction.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

The default demo uses statsmodels 0.14.6 and records the complete runtime in its
artifacts. Reading the same data through snapshot files retains its artifact
identity after normalizing equivalent city metadata during serialization.
`pip check` reports no broken requirements. Real data performance,
live Hopsworks verification and registry promotion remain unclaimed.

**Next: Module 9 — LSTM and model promotion.**
