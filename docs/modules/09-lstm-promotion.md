# Module 9 checkpoint · LSTM and model promotion

The offline pipeline trains Random Forest, SARIMAX and PyTorch LSTM models,
compares them with daily persistence and saves a versioned selection for each
output. The synthetic Karachi example selected seven learned outputs. Daily
persistence retained UV because its validation error was zero.

**Scope.** These results verify the pipeline on artificial observations.
Real Karachi accuracy requires measured history. The Hopsworks adapter has
offline SDK contract tests. Live registration and readback still require
credentials and a compatible SDK runtime.

## Reproduce the offline check

From the project directory in PowerShell, use Python 3.11–3.13.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[training]'
.\.venv\Scripts\python.exe -m agentweather train-lstm-demo --json
.\.venv\Scripts\python.exe -m agentweather train-demo --json
```

The first training command evaluates only the LSTM. The second trains all three
families, registers each artifact and compares them. Both demos force fixture
mode. The combined demo defaults to the local registry. Its JSON output includes
`report_file`, `selection_file`, `selected_families`, `champion_revision` and
`champion_changed`. Open `report_file` to compare errors side by side and follow
the links to the three family reports.

Run `train-demo` again to exercise the saved-model comparison. With a new
registry, the first successful selection creates revision 1. Repeating the
same comparison keeps revision 1 and returns `champion_changed=false`.
A run can finish successfully while retaining every existing selection.

## How the LSTM uses time

The shared 336-hour demo yields 225 training origins, 24 purged origins, 63
validation origins and 24 forecasting-only origins. The first validation
origin is 2026-11-11 09:00 UTC. A forecast there uses the feature hours from
2026-11-10 10:00 through 2026-11-11 09:00 UTC and targets 2026-11-12 09:00 UTC.

- Each output learns from an exact sequence ending at the origin. The default
  24-hour lookback excludes the first 23 training origins, leaving 202 complete
  training sequences for each output. Absent hours invalidate a sequence.
  A missing value within an existing hour follows the input imputation policy.
- Inputs pass the common causal feature checks. Each distinct hour in eligible
  training windows contributes once to the fitted medians, missing indicators
  and standardization. Scalar target scaling uses only measured training labels.
  Both valid times and label receipts must precede the validation boundary.
- The default network has one LSTM layer with 32 hidden units and a linear
  output head. It runs on CPU for 40 epochs with Adam, learning rate 0.001,
  batch size 32, gradient clipping at 1.0 and seed 42. Each output needs at
  least 48 complete training sequences. Validation never selects an epoch or
  updates the weights.
- Rain uses a binary event derived from measured hourly accumulation, binary
  cross-entropy with logits and an uncalibrated sigmoid probability. Wind
  direction uses sine and cosine targets. A negligible vector or nonpositive
  predicted wind speed leaves the heading undefined. Scalar outputs respect
  canonical ranges.

## Selection on identical validation hours

The comparison uses all measured validation pairs eligible for daily
persistence for each output. The default minimum is 24 pairs. Missing a
prediction on any required pair disqualifies that candidate for that output.
The three family reports also show their full validation results, including
RMSE, MAE and R². Those full results can cover more hours than the comparison.

Every row below uses 63 synthetic validation pairs. Lower error wins within a
row. The selection logic compares unrounded values.

| Output | Error | Persistence | Random Forest | SARIMAX | LSTM | Selected |
|---|---|---:|---:|---:|---:|---|
| AQI | RMSE | 0.70000 | 0.81114 | 0.12577 | 1.60818 | SARIMAX |
| Temperature | RMSE, °C | 0.08000 | 0.10415 | 0.06628 | 0.31038 | SARIMAX |
| Hourly precipitation | RMSE, mm | 0.74706 | 0.59667 | 0.50259 | 0.49554 | LSTM |
| Rain probability | Brier score | 0.19048 | 0.10006 | 0.08608 | 0.10190 | SARIMAX |
| Relative humidity | RMSE, percentage points | 0.10000 | 1.01826 | 0.09507 | 0.67015 | SARIMAX |
| UV index | RMSE | 0.00000 | 0.18458 | 0.00025 | 0.28602 | Persistence |
| Wind speed | RMSE, m/s | 0.20119 | 0.09355 | 0.22616 | 0.15854 | Random Forest |
| Wind direction | Circular RMSE, degrees | 98.00000 | 0.69963 | 108.82215 | 17.14639 | Random Forest |

A candidate must strictly beat daily persistence and the saved model, if one
exists. The workflow checks the saved model's schema, city, mode, horizon,
rain threshold and fit cutoff, then regenerates predictions on the current
window. It ignores historical aggregate scores. A tie or an unverifiable
comparison keeps the previous reference. Without a previous model or a
qualifying candidate, persistence remains the fallback.

Speed and direction must improve together from the same model version.
Eligible wind candidates rank by speed RMSE and then circular direction RMSE.
This preserves the speed condition used when scoring direction.

## Training from saved data

Use the target dataset ID from a complete [Module 5](05-feature-store.md)
snapshot. For an offline registry and a local feature store, substitute the
actual paths and ID.

```powershell
.\.venv\Scripts\python.exe -m agentweather train-models --mode fixtures --backend local --database PATH_TO_FEATURE_STORE --dataset-id TARGET_DATASET_ID --registry-backend local --registry-database artifacts/registry.sqlite3 --json
```

For linked feature and target exports, use their actual filenames. The
feature file must include all history used to compute the features.

```powershell
.\.venv\Scripts\python.exe -m agentweather train-models --mode live --feature-file data/features/live/features.json --target-file data/targets/live/targets.json --registry-backend local --json
```

Use `train-lstm` with the same source options and omit registry options to
evaluate only the deep model. Set architecture, training options, validation
fraction or aware hourly validation start before inspecting results. The
combined command accepts `--min-pairs` and separate training minima for each
family. See `train-models --help` for the full list.

Exit code 0 indicates complete fit and scoring coverage. Code 1 covers partial
training or scoring, missing dependencies and service failures. A stale
registry revision requires a fresh comparison. Code 2 covers invalid settings,
inputs and integrity conflicts. Inspect the JSON status and selection record
for individual decisions, including partial runs.

## Registry and artifacts

The local verifier uses `artifacts/registry.sqlite3` by default. It stores
verified artifact bytes and a chain of immutable champion revisions by city
and mode. SQLite checks the previous revision and writes the new revision
inside a transaction. Identical references do not advance the revision.

The family artifact trees are `artifacts/{classical,statistical,lstm}/<mode>/<training_id>/`.
Each includes the Joblib bundle, configuration and fit metadata, split, baseline,
prediction ledger, HTML report, plot and checksum manifest. The LSTM stores
NumPy weight arrays and reconstructs the network for inference. Only load
Joblib bundles from a trusted source. Checksums alone cannot establish trust.

The comparison tree is `artifacts/promotion/<mode>/<promotion_id>/`. It holds
`report.html`, `promotion.json` and `manifest.json`. The JSON records the exact
pair IDs, candidate and previous-model predictions, exclusions, scores,
references, decisions and revision. The audit records a comparison even when
no revision changes.

### Hopsworks setup

Install the optional SDK in a compatible runtime. Set `HOPSWORKS_API_KEY` and
`HOPSWORKS_PROJECT` through protected configuration. The readiness command
checks configuration without authenticating.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[training,hopsworks]'
.\.venv\Scripts\python.exe -m agentweather doctor --services hopsworks --json
```

The Hopsworks SDK lacks an atomic compare-and-swap operation for registry
updates. Arrange a single writer for the city and mode before using
`--serialized-writes`. This flag records that guarantee and provides no lock.
With that coordination in place, a live run uses the following command.

```powershell
.\.venv\Scripts\python.exe -m agentweather train-models --mode live --backend hopsworks --dataset-id TARGET_DATASET_ID --registry-backend hopsworks --serialized-writes --json
```

The adapter writes model files under immutable content-based names, exposes
numeric validation metrics to the registry and checks downloaded files. It
records champion revisions separately and verifies their parent chain. The
live check still needs credentials and resolution of the native dependency
issue documented in [Module 5](05-feature-store.md).

## Verification

All **520 tests passed** across three disjoint groups of 363, 78 and 79 tests.
The checks cover sequence leakage, missing history, deterministic fitting,
trusted reloads, fixed comparison pairs, incomplete coverage, ties, stale
revisions, concurrent local writers, artifact corruption, credential redaction
and the simulated Hopsworks SDK. `pip check` found no broken requirements.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

An independent run through a temporary local feature store and a fresh
registry reproduced the demo training IDs, predictions and seven promotions.
Reloading the registered LSTM reproduced all 504 validation predictions
(63 origins × eight outputs). Two Python processes using different hash seeds
reused the same three artifacts and left the existing revision unchanged.
This check caught an ordering difference in empty statsmodels parameter
arrays. The fit now orders those empty fields consistently before serialization.

**Next module · Forecast Agent and LangGraph.** Load the saved selection and
latest features, then persist the 24-hour forecast, decisions and shared state.
