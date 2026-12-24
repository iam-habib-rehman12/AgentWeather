# Module 7 checkpoint: Classical ML model

**Implemented and verified offline.** Random Forest is the first fitted model
family. It reads the complete Module 5 feature-store snapshot or linked
feature/target files, uses Module 6's purged chronological split, compares all
eight outputs against daily persistence and saves reproducible local models.
Real Karachi training and validation still require real historical observations.
Hopsworks Model Registry promotion belongs to Module 9.

## Run this module

From the project folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[analytics]'
.\.venv\Scripts\python.exe -m agentweather train-classical-demo --json
```

The demonstration reuses Module 6's 336 artificial hourly observations, with
explicit instantaneous publication. It trains eight models on 225 origins,
purges 24 origins, validates on 63 origins and excludes the newest 24
forecasting-only origins from fitting and scoring. All eight outputs have
63 full validation pairs and 63 common baseline pairs. These synthetic values
verify implementation; they are not real Karachi model performance.

For a complete real dataset persisted in Hopsworks:

```powershell
.\.venv\Scripts\python.exe -m agentweather train-classical --backend hopsworks --mode live --dataset-id YOUR_TARGET_DATASET_ID --json
```

`--dataset-id` is the target dataset identity printed by the earlier backfill,
target and storage commands. The repository reconstructs its linked FeatureRun
and checks complete manifests before training. The existing SDK/runtime and
credential requirements from Module 5 still apply. Offline integration checks
exercise the same repository path through `--backend local --database PATH`.

Validated files can also be supplied:

```powershell
.\.venv\Scripts\python.exe -m agentweather train-classical --mode live --feature-file data/features/live/features.json --target-file data/targets/live/targets.json --json
```

Use actual exported filenames. Both files must describe the same city, mode and
cutoff with exact label lineage. Features must retain their complete rolling
context. Feature exports that removed earlier rows after computing rolling
statistics are rejected; rebuild/export the full FeatureRun and select the
target range separately. No target can enter an arbitrary extra feature column.

Optional controls are `--validation-fraction` (default 0.2), an aware hourly
`--validation-start`, `--n-estimators`, `--max-depth`, `--min-samples-leaf`,
`--random-state`, `--min-training-rows` and `--output-dir`. Choose parameters
before examining the holdout. Repeatedly choosing settings from this validation
report would turn it into a tuning set and require a fresh final evaluation.

Exit code `0` means every output trained and scored, including an explicitly
labelled successful demo. Code `1` means partial model/label coverage or a
service/dependency failure. Code `2` means invalid input, split, configuration or
artifact conflict. Missing outputs remain missing; no forecast fallback silently
replaces an unfitted model. Short histories save diagnostic reports when valid,
without claiming a fitted model for outputs below the minimum label count.

## Model decisions

Each output has its own training rows and median imputer. Only measured labels
in the purged training window enter fitting; missing labels are never imputed.
The default minimum is 48 eligible training labels per output, an implementation
guard rather than evidence that a dataset is scientifically sufficient.

The default forest configuration is 64 trees, maximum depth 8, minimum leaf size
2, seed 42 and one worker. Settings remain fixed through evaluation. The saved
model retains the training fit; it is not refitted using validation labels.

- AQI, temperature, accumulation, humidity, UV and wind speed use regressors.
  Predictions obey canonical bounds.
- Rain probability uses a classifier on the observed rain/no-rain event derived
  from accumulation and the dataset's recorded threshold. Its class-1 vote
  probability is continuous in [0, 1]. Single-class histories produce the
  corresponding constant probability. Calibration is not fitted or claimed.
- Wind direction learns sine/cosine targets, then reconstructs a heading in
  [0, 360). Circular rolling input means are also encoded as sine/cosine. Missing
  or calm target speed excludes a direction training label. Missing/calm
  predicted speed or a cancelling direction vector produces a missing heading.

All 446 version-one input columns are fixed before validation. Training-only
medians fill missing inputs; missingness indicators are learned from the same
rows. An entirely absent training column retains a zero placeholder and an
indicator. Models record original/encoded/transformed columns, medians,
all-missing columns and fitted row IDs. Calendar inputs remain available even
when a provider has gaps.

Training revalidates city/mode/cutoff, exact target lineage and source, measurement,
receipt, age and carry provenance. It recomputes the complete engineered
FeatureRun and rejects mismatched values or arbitrary columns. Validation and
forecasting-only labels cannot affect fitting or preprocessing.

## Validation and baseline comparison

The common Module 6 split purges origins whose target time or any available
label's receipt reaches the validation boundary. Per-output label missingness
does not move that boundary. Daily persistence uses a measured value available
at the exact origin hour for its target 24 hours later; carried, missing or
late values cannot become baseline predictions.

Every output reports RMSE, MAE and R² on all eligible measured validation labels
with model predictions. Undefined R² remains null with a reason. Rain also
reports Brier score; wind direction reports circular RMSE and MAE alongside
scalar scores. Direction requires positive target and predicted speed.

For model/baseline comparison, both predictors are rescored on exactly the
intersection of their available pair IDs. Full validation coverage and this
common coverage are reported separately. The comparison criterion is RMSE for
scalar outputs, Brier score for probability, and circular RMSE for direction.
Strictly smaller criterion values count as an improvement; ties do not.

The default synthetic demonstration produces:

| Output | Common-pair criterion | Random Forest | Persistence | Improved |
|---|---|---:|---:|---|
| AQI | RMSE | 0.81114 | 0.70000 | No |
| Temperature | RMSE, °C | 0.10415 | 0.08000 | No |
| Precipitation | RMSE, mm | 0.59667 | 0.74706 | Yes |
| Rain probability | Brier score | 0.10006 | 0.19048 | Yes |
| Humidity | RMSE, percentage points | 1.01826 | 0.10000 | No |
| UV | RMSE | 0.18458 | 0.00000 | No |
| Wind speed | RMSE, m/s | 0.09355 | 0.20119 | Yes |
| Wind direction | Circular RMSE, degrees | 0.69963 | 98.00000 | Yes |

All entries use 63 pairs. Four artificial outputs beat persistence; four do not.
No aggregate champion is declared and no model is promoted. The report includes
full RMSE/MAE/R², comparison counts, exclusions and a scientific comparison plot.
The UV ratio is explicitly undefined because baseline error is zero.

## Saved artifacts and inference interface

Artifacts are separated by mode under
`artifacts/classical/<live-or-fixtures>/<training-content-id>/`:

```text
training.json          Configuration, versions, source hashes, schema and preprocessing
split.json             Exact common train/purge/validation/forecast-only origin IDs
baseline.json          Original Module 6 persistence scores and provenance
evaluation.json        Full/common scores, predictions, missing reasons and label provenance
model.joblib           Fitted per-output models and preprocessing, with no validation refit
model_vs_baseline.png   Exportable scientific comparison figure
report.html            Standalone report with the figure embedded
manifest.json          SHA-256 checksums for the complete artifact set
```

Publishing uses a staging directory and a complete verified manifest. Repeating
the same inputs/configuration/runtime reuses identical content. Incomplete,
changed or conflicting artifacts are rejected without overwriting them. Model
hashes remain tied to the evaluated document, even if another file's checksum is
changed. Saved metadata, input schema and fitted model counts are cross-checked
on loading, with city, mode and exact runtime version checks.

`load_classical(path, expected_city="Karachi", expected_mode="fixtures",
trusted=True)` returns a `ClassicalBundle`. Its `predict(rows)` accepts FeatureRow
or TargetRow inputs in the fitted schema and city and returns a list for each
of the eight outputs, preserving origin order. It rejects changed columns and
represents unfitted outputs as `None`. This low-level interface is ready for
later model comparison and forecasting; scheduling and forecast ledgers arrive
in Module 10.

Joblib deserialization executes Python objects. `trusted=True` is an explicit
caller assertion for a known artifact source; checksums establish integrity,
not trust in an unknown downloaded model. Fixture models are rejected when
loading for live mode.

## Verification and next module

The first seven modules have **363 passing tests**, including **68 Module 7
tests**. Checks cover train-only imputation, empty columns, circular wind,
single-class rain, purged row selection, future-feature injection, malformed
lineage, missing outputs, full/common score coverage, artifact tampering,
trusted loading, round-trip predictions, local feature-store/file command paths
and four-service secret redaction. The actual default demo and scientific plot
were also checked; repeated publishing reuses its verified artifact.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Dependencies are installed and `pip check` reports no broken requirements. No
live API, Hopsworks round-trip, real model score or model-registry promotion is
claimed at this checkpoint.

**Next: Module 8 — Statistical model (SARIMAX).**
