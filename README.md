# AgentWeather

An incremental weather and air-quality forecasting project for **Karachi, Pakistan**.
The final system will forecast the next 24 hours, run four LangGraph agents,
persist features/models/logs in Hopsworks, and display results in Streamlit.

**Module 9 is complete offline.** The pipeline trains Random Forest, SARIMAX
and PyTorch LSTM models, compares each with daily persistence, and saves the
best qualifying model for each output. The local feature store and registry
round-trip passed on synthetic data. All 520 tests pass.

Real Karachi accuracy and live forecasts remain unverified. The Hopsworks
integration still needs credentials and a runtime that supports the SDK's
native dependencies. See the Module 5 checkpoint for the Windows issue.

## Work one module at a time

The project has 14 small modules. Each module has a concrete completion check;
we implement and verify one module per response before proceeding.
See [the module roadmap](docs/ROADMAP.md) and
[the Module 1 checkpoint](docs/modules/01-foundation.md) and
[the Module 2 checkpoint](docs/modules/02-data-collection.md) and
[the Module 3 checkpoint](docs/modules/03-feature-engineering.md) and
[the Module 4 checkpoint](docs/modules/04-backfill-targets.md) and
[the Module 5 checkpoint](docs/modules/05-feature-store.md) and
[the Module 6 checkpoint](docs/modules/06-eda-baseline.md) and
[the Module 7 checkpoint](docs/modules/07-classical-model.md) and
[the Module 8 checkpoint](docs/modules/08-statistical-model.md) and
[the Module 9 checkpoint](docs/modules/09-lstm-promotion.md).

**Next module · Forecast Agent and LangGraph (Module 10).**

## Run the completed foundation

Requires Python 3.11–3.13 and Git. Commands below are for PowerShell, run from
the project directory. A virtual environment has already been created in this
workspace; these commands also work for a fresh checkout.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[training]'
.\.venv\Scripts\python.exe -m agentweather doctor
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Activation is optional. The commands use the environment's executable directly
so PowerShell execution-policy changes are unnecessary.

## Configure Karachi and external services

Defaults are Karachi at latitude `24.8607`, longitude `67.0011`, with display
timezone `Asia/Karachi`. Persisted timestamps are UTC. Changing the city requires
setting both coordinates; a renamed city with the default Karachi coordinate
pair is rejected. Timezone is configured independently: update it as well when
moving to a city in another timezone. City names are labels; no geocoding runs
during this offline configuration check.

Copy `.env.example` to `.env` if you need to change settings or add API keys.
Do this only when you do not already have a `.env` file.

```powershell
Copy-Item .env.example .env
```

Environment variables override `.env`, which overrides defaults. `.env` and
Streamlit secrets are ignored by Git. Do not commit credentials. Later cloud
modules will use GitHub Actions secrets and host-managed application secrets.

```powershell
# Offline readiness check; no provider requests or credential values are printed.
.\.venv\Scripts\python.exe -m agentweather doctor --services ingestion hopsworks
.\.venv\Scripts\python.exe -m agentweather doctor --json
```

`doctor` returns `0` for valid settings with requested credentials configured,
`1` for missing requested credentials, and `2` for invalid settings. A successful
offline check does not confirm authentication, API entitlement or a working
integration. Without `--services`, no external credentials are required.

## Run Module 2: data collection

Replay the included synthetic provider responses without keys or HTTP calls:

```powershell
.\.venv\Scripts\python.exe -m agentweather collect --fixtures tests/fixtures --json
```

The fixtures use a fixed, labelled replay clock. They are not current Karachi
weather and must never be used as real training data.

After configuring `OPENWEATHER_API_KEY` and `AQICN_API_TOKEN` in `.env`, collect
live records with:

```powershell
.\.venv\Scripts\python.exe -m agentweather collect --json
```

This calls OpenWeather current weather, OpenWeather air pollution and AQICN's
coordinate-based station feed. Responses, exact source/receipt timestamps,
attempt history, parsed values and failures are saved under
`data/raw/live/YYYY/MM/DD/`. Fixture output uses `data/raw/fixtures/` separately.
The JSON summary gives the output filename, source status, age, station distance,
available metrics and warnings. A source's `ok` status means its response passed
parsing, location and freshness checks; it does not mean every metric is present.

`collect` returns `0` when all three source records pass, `1` for partial or total
source failure, and `2` for invalid settings/fixture metadata or storage failure.
Successful responses survive another source's failure; failed runs are also saved.
No credentials means a recorded configuration failure without making HTTP calls.

The initial age limit is three hours and the city radius is 50 km, both configurable.
After a live inspection confirms the returned station, pin
`AGENTWEATHER_AQICN_STATION_ID`. Set `AGENTWEATHER_AQICN_AQI_STANDARD=US_EPA` only
after verifying the station's scale. The default `UNVERIFIED` preserves its
reported AQI as auxiliary data while leaving canonical AQI unknown.

OpenWeather pollutant concentrations remain separate from AQICN pollutant AQIs.
Current-weather UV/rain probability are unavailable, and its documented rain rate
is retained separately from an observed hourly accumulation. These coverage gaps
are visible in the checkpoint and must be resolved before training those outputs.
See [collection details and source references](docs/modules/02-data-collection.md).

## Run Module 3: hourly fusion and features

Run a synthetic demonstration with an explicit replay cutoff:

```powershell
.\.venv\Scripts\python.exe -m agentweather features --fixtures tests/fixtures --as-of 2026-11-16T10:00:00Z --json
```

This produces four hourly rows and 446 numeric feature columns, with expected
`partial` coverage and exit code `1`: the fixtures have no verified canonical AQI,
hourly accumulation, rain probability or UV. The 07:00 UTC measurement arrived
at 07:05; it therefore cannot enter 07:00 inputs. It enters 08:00 and 09:00 as a
bounded carry, then expires at 10:00. Measured observations remain separate and
are never imputed. These synthetic outputs must not be used for real training.

Process saved live collection snapshots with:

```powershell
.\.venv\Scripts\python.exe -m agentweather features --input-dir data/raw/live --mode live --json
```

By default, the cutoff is the latest input run's finish time. Use aware ISO
`--as-of`, `--start` and `--end` arguments to select a reproducible window; start
and end must be UTC hour boundaries and end cannot exceed the cutoff hour.

Features use samples observed and received by each row hour. Fusion applies
per-metric source priority, preserves availability/age/provenance, handles up to
two hours of carry from the original measurement time, and keeps pollutant
concentrations, AQI subindices and rain rates separate. Derived values include
Karachi calendar cycles, lags, hourly changes, rolling means/standard deviations
and coverage counts, plus circular wind statistics.

Outputs are saved under `data/features/<mode>/YYYY/MM/DD/`. The command returns
`0` when every metric has some input coverage, `1` for missing coverage or an empty
result, and `2` for invalid input or storage failure. Coverage is not a training
readiness assessment. See [the complete feature policy](docs/modules/03-feature-engineering.md).

## Run Module 4: historical backfill and targets

Run the clearly labelled synthetic 72-hour archive:

```powershell
.\.venv\Scripts\python.exe -m agentweather backfill --archive tests/fixtures/history --json
```

It imports 72 unique hourly events, reuses the feature pipeline, creates 48 rows
with exact `t + 24h` labels and retains the newest 24 rows as `forecast_only`.
These values are artificial format checks, not real Karachi training data.
Repeating the command reuses raw events, features and targets while recording
another import audit.

Real archives need `manifest.json` with provenance, units and an explicit
availability policy, plus `records.jsonl`. The importer supports original provider
payloads and validated canonical hourly measurements. Recorded availability is
preserved; unknown historical publication times require an explicit, recorded
delay assumption. Store real archives under the ignored `data/archives/` folder.

```powershell
.\.venv\Scripts\python.exe -m agentweather backfill --archive data/archives/karachi --json
.\.venv\Scripts\python.exe -m agentweather targets --input-dir data/raw/live --mode live --json
```

The optional `backfill-air` command downloads OpenWeather historical pollutants
in daily chunks. It requires an API key and an explicit publication-delay
assumption. This endpoint provides concentrations and ordinal AQI; additional
real sources are needed for the complete target set. See
[the historical API and archive instructions](docs/modules/04-backfill-targets.md).

Targets come only from measured observations available by the cutoff. Gaps,
unavailable labels and imputed inputs do not become truth. Rain-probability models
learn a binary rain/no-rain event derived from observed accumulation. Range exports
retain later target observations and prior rolling context.

Artifacts use separate `data/raw`, `data/features`, `data/targets` and
`data/backfills` trees, with fixture/live mode isolation and stable IDs.
The first four modules have 184 checks; no real model performance has been
measured yet.

## Run Module 5: feature-store persistence

Verify durable storage and reconstruction without contacting Hopsworks:

```powershell
.\.venv\Scripts\python.exe -m agentweather store-demo --archive tests/fixtures/history --json
.\.venv\Scripts\python.exe -m agentweather store-read --backend local --mode fixtures --json
```

The separate SQLite verification backend retains 72 raw events, 72 feature rows
and 72 target rows, with 48 labelled and 24 forecasting-only origins. A repeat
reuses all rows and manifests. This remains synthetic data, with the backend and
mode explicitly reported; it does not establish a cloud connection.

Install the optional SDK in an approved runtime, configure `HOPSWORKS_API_KEY`
and `HOPSWORKS_PROJECT`, then validate the real groups:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[hopsworks]'
.\.venv\Scripts\python.exe -m agentweather store-init --json
```

`store-sync` persists existing raw/feature/target artifacts and verifies offline
remote readback. `store-read` reconstructs a complete snapshot for the next
modules. Versioned groups have explicit primary keys and event times, separate
fixture/live names, typed numerical columns, JSON provenance and content hashes.
Manifests protect readers from incomplete imports; revisions preserve earlier
cutoffs and matured-label history. The SDK uses managed HUDI ingestion jobs and
Arrow Flight reads, whose account and network access need a live check.

Forecast, decision, LLM-call, failure, drift and shared graph-state contracts are
also established, with UTC timestamps, secret redaction and graph parent checks.
See [the Module 5 commands, schemas and verification limits](docs/modules/05-feature-store.md).
The first five modules have 242 checks. Live integration remains unverified.

## Run Module 6: EDA and naive baseline

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[analytics]'
.\.venv\Scripts\python.exe -m agentweather analyze-demo --json
```

This separate synthetic two-week demonstration generates a standalone HTML
report and five scientific plots, plus machine-readable EDA, split IDs,
baseline scores and prediction/label provenance. Its 336 rows yield 225 training
origins, 24 purged origins, 63 validation origins and 24 forecasting-only origins.
All eight outputs have 63 baseline pairs; these artificial scores do not measure
real Karachi performance.

`analyze` reads a complete feature-store dataset by ID or paired validated
feature/target files. EDA covers measured distributions, input/label missingness,
source coverage, calendar profiles, exact daily/weekly lag correlations and
circular wind. Baseline predictions use exact daily persistence available at
issuance; missing/carried/late inputs do not become scoring pairs. Training
labels crossing the validation boundary or received too late are purged.

The original 72-hour fixture has five-minute publication delay and correctly
produces no exact-hour baseline predictions. Its timing policy is preserved.
See [the Module 6 source commands and evaluation protocol](docs/modules/06-eda-baseline.md).
**295 tests pass** across the first six modules. The analytics dependencies are
installed and `pip check` reports no broken requirements.

## Run Module 7: Classical ML model

```powershell
.\.venv\Scripts\python.exe -m agentweather train-classical-demo --json
```

The synthetic demonstration fits eight Random Forest outputs on the same
225 training origins and 63 validation origins as Module 6. It preserves
24 purged and 24 forecasting-only origins. Median imputation and missingness
indicators are fitted only on each output's eligible training rows; rain uses a
binary classifier and wind uses circular components. All input features are
recomputed from complete causal context before fitting.

The standalone HTML report, scientific plot, saved Joblib models and JSON
training/split/evaluation records are written under `artifacts/classical/fixtures/`.
Full RMSE/MAE/R² and comparisons rescored on identical baseline pairs are separate.
Four artificial outputs beat persistence; these are implementation checks,
with no real Karachi performance or registry promotion claimed.

`train-classical` accepts a complete feature-store `--dataset-id`, or paired
`--feature-file` and `--target-file`. Saved models include a fixed schema,
configuration, fitted medians, row IDs, source hashes and runtime versions.
Missing outputs remain missing, and immutable artifacts verify on repeat and
trusted loading. See [Module 7 commands and results](docs/modules/07-classical-model.md).
**363 tests pass**, including 68 classical-model checks; `pip check` is clean.

## Run Module 8: Statistical model (SARIMAX)

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[statistical]'
.\.venv\Scripts\python.exe -m agentweather train-statistical-demo --json
```

The synthetic demo fits eight SARIMAX outputs on regular hourly series using
the same 225 training origins and 63 validation origins as Modules 6 and 7.
Fitted label times and receipts precede validation. Missing series hours remain
NaN; parameters stay frozen while copied states replay only measurements
available at each origin, then forecast exactly 24 steps. Rain uses an
uncalibrated statistical probability proxy; wind uses sine/cosine components.

Full RMSE/MAE/R² and common-pair persistence comparisons remain separate. Five
artificial outputs beat persistence; three do not. A standalone report, scientific
plot, fit diagnostics and verified model artifacts are saved under
`artifacts/statistical/fixtures/`. Repeated runs reuse the artifact, and trusted
reloads reproduce the saved validation predictions.

`train-statistical` accepts the same complete feature-store dataset or paired
snapshots as Module 7. See [Module 8 commands and protocol](docs/modules/08-statistical-model.md).
The first eight modules passed 401 tests, including 38 statistical-model checks.

## Run Module 9 · LSTM and model promotion

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[training]'
.\.venv\Scripts\python.exe -m agentweather train-lstm-demo --json
.\.venv\Scripts\python.exe -m agentweather train-demo --json
```

The LSTM uses 24 consecutive feature hours ending at each origin. The synthetic
demo yields 202 complete training sequences per output after the 23-hour warmup.
The combined command evaluates all three families on the same 63 validation
hours, registers their artifacts locally and writes a linked comparison report.
Open the returned `report_file` or inspect `selection_file` for the predictions,
checks and decisions behind each selection.

On the synthetic demo, SARIMAX won AQI, temperature, rain probability and
humidity. LSTM won precipitation amount. Random Forest won wind speed and
direction together. Daily persistence retained UV with zero error. Repeating
the comparison kept revision 1. Real Karachi accuracy remains unmeasured.

Use `train-lstm` or `train-models` for complete stored datasets or linked
snapshots. The feature store and model registry have separate backend options.
See [the Module 9 checkpoint](docs/modules/09-lstm-promotion.md) for the
comparison table, command examples and Hopsworks single-writer requirement.

## The six public metrics

| Public metric | Model outputs | Canonical units |
|---|---|---|
| Air quality | `aqi` | US EPA AQI, provider scale must be verified |
| Temperature | `temperature_c` | °C |
| Precipitation | `precipitation_mm`, `rain_probability` | Total mm for the hour ending at the timestamp; probability 0–1 |
| Humidity | `humidity_pct` | % |
| UV | `uv_index` | UV index |
| Wind | `wind_speed_mps`, `wind_direction_deg` | m/s; direction from which wind blows, degrees [0, 360) |

The six groups contain eight numerical outputs. Unknown observations remain
`null`; they are not turned into zero. OpenWeather's categorical air-quality
index (1–5) cannot be used as a US AQI value. Raw provider values must be retained.

The forecast contract distinguishes the feature timestamp, issue time and valid
time. The planned supervised target is the observation **exactly 24 hours after**
the feature timestamp. Predictions from the latest 24 hourly feature rows then
cover the next 24 valid hours; the ledger exposes how old each input row is.
See [the data and model decisions](docs/ARCHITECTURE.md) for coverage and leakage
constraints that subsequent modules must handle.

## Files at this checkpoint

```text
src/agentweather/
  config.py       Environment settings and credential readiness
  metrics.py      Six metric groups, eight outputs and canonical units
  contracts.py    Validated observations and forecast ledger records
  cli.py          Offline setup diagnostics
  ingestion/      HTTP transport, provider parsers, collection records and storage
  features/       Causal fusion, feature derivation and versioned feature snapshots
  backfill/       Historical archives/API adapter, exact targets and idempotent artifacts
  storage/        Hopsworks adapter, local verifier, complete snapshots and ledger contracts
  analytics/      EDA, purged split, daily baseline and reproducible HTML/plot reports
  training/       Random Forest, SARIMAX, PyTorch LSTM, shared scoring and saved models
  registry/       Local and Hopsworks registries, model selection and comparison reports
tests/
  test_foundation.py
  test_transport.py
  test_parsers.py
  test_collection.py
  test_fusion.py
  test_engineering.py
  test_feature_pipeline.py
  test_archives.py
  test_air_history.py
  test_targets.py
  test_backfill_pipeline.py
  test_hopsworks_backend.py
  test_store_repository.py
  test_store_ledger.py
  test_store_cli.py
  test_eda.py
  test_baseline_evaluation.py
  test_analytics_validation.py
  test_analytics_pipeline.py
  test_classical_estimator.py
  test_classical_scoring.py
  test_classical_pipeline.py
  test_sarimax_estimator.py
  test_statistical_pipeline.py
  test_lstm_estimator.py
  test_lstm_training.py
  test_promotion_policy.py
  test_model_registry.py
  test_model_promotion_workflow.py
  fixtures/       Clearly labelled synthetic API response formats
docs/
  ROADMAP.md
  ARCHITECTURE.md
  modules/01-foundation.md
  modules/02-data-collection.md
  modules/03-feature-engineering.md
  modules/04-backfill-targets.md
  modules/05-feature-store.md
  modules/06-eda-baseline.md
  modules/07-classical-model.md
  modules/08-statistical-model.md
  modules/09-lstm-promotion.md
.env.example
pyproject.toml
```

The required GitHub repository URL, public dashboard URL and performance report
will be added after the respective implementation and deployment modules have
been completed and verified.

