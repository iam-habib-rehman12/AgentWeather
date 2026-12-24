# Implementation decisions

Foundation, provider collection and causal hourly features are implemented in
Modules 1–3; archive backfill and exact 24-hour targets are implemented in Module 4.
Module 5 adds persistence schemas, complete snapshot reconstruction, ledger/state
contracts and a Hopsworks SDK adapter with a separate local verifier. Live cloud
verification remains pending credentials and an approved SDK runtime. Module 6
adds measured EDA, a purged chronological split and causal daily persistence,
with real data/performance checks still pending. Module 7 adds independently fitted
Random Forest outputs and verified local model artifacts. Module 8 adds SARIMAX
with causal rolling-origin state updates and the same evaluation protocol.
Module 9 adds a PyTorch LSTM, three-family validation and a versioned champion
per city and mode. Agent execution begins in Module 10.

## Planned flow

```text
OpenWeather + AQICN / real historical archive
    -> raw records -> hourly fusion -> causal features and +24h targets
    -> Hopsworks Feature Store
    -> baseline + Random Forest + SARIMAX + PyTorch LSTM
    -> validation-based champion in Hopsworks Model Registry
    -> LangGraph: Forecast -> Alert -> Weather Report -> Drift
    -> forecasts, shared state, decisions, call logs, failures, drift events
    -> Hopsworks -> Streamlit dashboard
```

GitHub Actions will run ingestion followed by forecasting hourly, training daily,
and extra training on a persisted drift request. A low-risk scheduled dispatcher
can consume the request rather than requiring an agent to hold a GitHub write
token. Temporary runner files cannot be the authoritative store.

## Time and target contracts

- Persist timezone-aware UTC timestamps. Display Karachi time only at the UI/report
  boundary. Preserve original provider timestamps in raw records.
- `observed_at` identifies a canonical UTC hour boundary. Normalize provider data
  to this boundary in the collection/fusion pipeline and retain source age and
  availability time; never place later information in an earlier feature row.
- `feature_timestamp` is when input measurements are valid; `issued_at` is when
  the forecast was produced; `valid_at` is the forecast's target hour.
- Join observations at `t + 24h` by exact timestamp, never by shifting row position
  across a series that may contain gaps.
- Apply the +24h model to the latest 24 available consecutive hourly feature rows
  to cover the next 24 target hours. Earlier target hours therefore use older
  inputs; preserve this age in the ledger and verify the full horizon is covered.
- Latest feature rows without matured targets are forecasting inputs, not training
  examples. Models must not infer labels from an imputed future observation.
- Purge train rows whose targets reach the validation period. Fit imputation,
  scaling and transformations on training data only. Evaluate all families on
  the same issued/valid times with the same information cutoff.

## Source coverage and missingness

OpenWeather current weather provides temperature, humidity, wind and some
rain/snow rate fields. UV, rain probability and history require appropriate
endpoints and plan entitlement. AQICN station/pollutant coverage must be checked
for the selected Karachi station.

Unavailable values remain `None` in canonical observations. An absent rain field
can mean zero only when the endpoint explicitly documents that meaning. An absent
UV field cannot be treated as nighttime zero without independent evidence.
Track source availability, raw values, quality flags and imputation decisions.

Module 2 retains exact native timestamps in ProviderObservation; it does not
round later measurements into earlier hourly feature rows. Receipt time is the
conservative availability cutoff. It rejects future-dated observations, marks
readings older than three hours stale, and verifies returned coordinates against
a configurable 50 km radius. AQICN can be pinned to a station ID. Partial failures
and stale/out-of-area responses remain in the raw run snapshot for audit, with
their status exposed for the fusion pipeline to filter.

Canonical `aqi` uses the US EPA scale. Verify AQICN's applicable scale and preserve
its metadata. Preserve OpenWeather's ordinal category separately; a pollutant-based
conversion requires documented units, thresholds and averaging periods.

## Implemented hourly feature policy

Module 3 creates two views in each UTC hour row. `observed` contains the latest
measured sample in `(t-1h, t]`, received by the run's `as_of` cutoff, for later
target construction. `feature_values` contains only samples observed and received
by hour `t`; it cannot use late receipts from the retrospective observed view.
Precipitation and probability observations additionally require exact timestamp
matching because their intervals cannot be reassigned to another hour.

Within an hour, OpenWeather weather has priority over AQICN for weather fields;
AQICN supplies canonical AQI only with a verified US EPA scale. If no same-hour
input exists, choose the freshest eligible older sample, with priority breaking
ties. Carry is bounded by two hours from the original source timestamp and the
configured source age limit; precipitation and probability are never carried.
Measured target observations are never filled. Calm/unknown-speed direction is
undefined. Completely unavailable fields remain null.

Identical events at the same measurement/receipt time are deduplicated. Distinct
revision events are retained, including value reversions, and selected under the
appropriate receipt cutoff. Fixed auxiliary columns preserve source units and
prevent future coverage from changing the old feature schema. Each input retains
source, run ID, measurement time, receipt time, age and observed/carried/missing
status. See [Module 3](modules/03-feature-engineering.md) for derivations and checks.

## Modelling the output fields

Six display groups map to eight scalar outputs. Hourly precipitation is total mm
for the hour ending at the observation/forecast valid timestamp, measured over
`(t - 1h, t]`. This interval keeps observed rain causal when used as a feature.
A provider precipitation accumulation must match that interval; do
not reinterpret a three-hour total as a measured one-hour value. Rain probability
is represented internally as 0–1 and displayed as a percentage.

Provider forecast probability may be retained as a timestamped input with its
issuance time. It is not an observed truth label. Learned rain probability should
use observed rain/no-rain outcomes, with a classifier/calibrated estimator and
probability-quality checks alongside the required RMSE, MAE and R² reporting.

The current OpenWeather documentation describes `rain.1h` and `snow.1h` as
mm/h rates. Module 2 stores them as auxiliary rate fields and leaves canonical
`precipitation_mm` unknown until a suitable accumulation source/interval has been
verified. Missing rain is not silently converted to a measured zero.

Wind direction uses the meteorological convention: degrees from which the wind
blows, clockwise from north. Encode it as sine/cosine or wind components, reconstruct
degrees after inference and score wraparound-aware angular error. Direction can
be missing/undefined during calm conditions. Standard scalar R² alone is misleading
near 0°/360° and must be accompanied by circular error.

## Implemented historical target policy

Module 4 imports documented provider payload archives through the existing
parsers, or canonical hourly measurements with explicit units, geographic
coverage and AQI scale. It distinguishes original publication availability from
today's download/import time. Unknown publication times require a declared delay
assumption preserved in raw provenance and dataset metadata.

Archived canonical data uses a distinct `historical_archive` source as a fallback
after direct provider sources. Historical publication delays do not invalidate
an otherwise valid measured label; input availability and source-age rules still
prevent late old measurements entering an earlier feature row.

Targets join measured `observed` rows by exact city and `t+24h`. The builder checks
measurement interval, source identity, measured status and receipt cutoff. It
never shifts across missing row positions or uses carried features as labels.
Rain probability uses an observed rain/no-rain event based on hourly accumulation,
with a configurable nonnegative threshold. A provider forecast probability is
never shifted into ground truth.

Rows distinguish fully labelled, partially labelled, matured but unlabelled and
unmatured `forecast_only` origins. Requested ranges preserve 23 hours of earlier
feature context and up to 24 hours of later target observations. Raw events and
semantic artifacts have stable IDs; changing download metadata stays in import
audits. See [Module 4](modules/04-backfill-targets.md).

## Implemented classical training policy

Module 7 uses Module 6's unchanged split and daily persistence report. It verifies
complete feature context, causal quality/provenance and the fixed feature schema,
then recomputes every engineered value before fitting. Per-output training excludes
missing labels; direction additionally requires positive measured target speed.
Median imputers and missing indicators fit only on these purged training rows.
The forest settings are fixed before validation, and saved models retain the
training fit without refitting on validation labels.

Rain uses a binary event classifier with uncalibrated class-1 vote probabilities.
Wind uses sine/cosine targets and circular rolling inputs; missing/calm predicted
speed or a cancelling component vector leaves its heading undefined. Scalar
regressions obey canonical ranges. Unfitted output models remain missing.

Full measured validation scores are distinct from baseline comparison scores.
Comparison rescoring uses the exact intersection of both predictors' pair IDs;
RMSE, Brier score and circular RMSE are the respective scalar, probability and
direction criteria. No per-output coverage difference creates an artificial
improvement. Models, source/configuration/preprocessing metadata, predictions,
provenance, split IDs and reports publish as immutable, checksummed artifacts
separated by fixture/live mode. Trusted loading checks city, mode and runtime
versions. Module 9 compares registered candidates for promotion. See
[Module 7](modules/07-classical-model.md).

## Implemented statistical training policy

Module 8 fits each SARIMAX on measured target values at the valid times of the
same purged training origins. It reindexes a regular hourly series, leaving
missing rows/labels as NaN. The last fitted valid time and all fitted label
receipts precede validation. Fixed orders and optimizer settings are chosen
before evaluating the holdout; unavailable or nonconverged outputs have explicit
diagnostics and no silent fallback.

During rolling-origin evaluation, copied states advance through every intervening
hour using only causal measured inputs available in that hour. Carried values
and retrospective observations do not enter replay. The model forecasts exactly
24 steps after reaching the origin. Parameters stay frozen, even when later
origins condition on measurements that were outcomes for earlier forecasts.
Replays preserve gaps and a cumulative offset for linear trends.

Rain uses the bounded Gaussian conditional mean of an observed binary rain event,
explicitly an uncalibrated statistical probability proxy. Direction uses separate
sine/cosine series, vector-norm checks and positive predicted speed. Full and
common-pair scores use the same scorer as the classical family. Statistical
models/reports have their own artifact tree; shared immutable publication and
trusted loading check family, runtime, city, mode and fit metadata. See
[Module 8](modules/08-statistical-model.md).

## Sequence training and registry decisions

For each LSTM output, the default sequence ends at the origin and starts 23
hours earlier. A gap disqualifies that sequence. Only unique hours in eligible
training sequences contribute to input medians, missingness indicators and
scaling. The exact +24-hour measured label and its receipt must both precede
validation. The saved weights and preprocessing stay fixed during evaluation.

The registry stores each evaluated family with its fitted model, input schema,
training configuration, source hashes, split, baseline, predictions and report.
For each output, promotion uses the entire set of measured validation pairs
eligible for daily persistence. Candidates must cover every pair and beat
persistence and the previous model on that set. Previous models are loaded
from the trusted registry and scored again on the current window after fit
time and compatibility checks. An unavailable comparison retains the previous
reference. With no previous winner, daily persistence remains the fallback.

A champion revision maps the eight outputs to immutable models or persistence.
Wind speed and direction move together. SQLite checks the expected revision in
a write transaction. Hopsworks requires an externally serialized writer because
its SDK cannot atomically compare and update revisions. A repeat with unchanged
references creates no new revision. See [Module 9](modules/09-lstm-promotion.md)
for the scoring rules, registry interface and synthetic verification results.

## Agents and persistence

Module 6 establishes the common evaluation protocol. Validation begins at an
existing matured origin hour, independently of per-metric missingness. Training
rows are purged when their targets or label publication times reach that
boundary. Daily persistence uses causal observed inputs in the exact origin
hour; late retrospective revisions and carried samples cannot substitute for
them. Saved split/pair IDs let every later family compare the same measured
examples. Descriptive full-period EDA does not fit preprocessing or feature
selection. See [Module 6](modules/06-eda-baseline.md) for scoring and coverage.

The graph must contain all four real agent nodes, share state across runs, and
persist every decision. Forecast ledger rows identify run, city, metric, model
version, issue time, feature time, valid time and numeric output. Model and
feature-group versions are tied together so inference uses the trained schema.

Alert decisions use fixed, documented rules for the public, sensitive groups and
outdoor workers. LLMs may phrase alerts and reports but must not alter numeric
forecasts or rule outcomes. Record every call's prompt, response, latency and
status, including a failure record and a deterministic fallback on API failures.
Refresh reports daily in Karachi time and after a newly activated alert.

Data drift compares recent live inputs with the champion's training reference.
Model drift compares matured forecasts with real observations against usual
validation error. Do not score unmatured predictions, missing observations or
duplicate revisions. Log insufficient-sample decisions, scores, thresholds and
actions. Persist a retraining cooldown/request and last report state in Hopsworks.

## Required technology mapping

| Required technology | Planned module |
|---|---|
| Python and Git | 1 onward |
| OpenWeather and AQICN | 2, 4 |
| Hopsworks Feature Store | 5 onward |
| Scikit-learn | 6, 7, 9 |
| SARIMAX / statsmodels | 8 |
| PyTorch LSTM | 9 |
| Hopsworks Model Registry | 9, 10 |
| LangGraph | 10–12 |
| Groq or another LLM API | 11 |
| SHAP or LIME | 13 |
| Streamlit | 13, 14 |
| GitHub Actions | 14 |

Dependencies are added as modules are implemented and checked. The base package
uses configuration/schema dependencies and requests; Module 5 adds an optional
Hopsworks SDK extra and Module 6 adds Scikit-learn/Matplotlib for scoring and
reports; Module 7 explicitly adds Joblib model serialization to that extra.
Module 8 adds optional statsmodels and its recorded numerical runtime dependencies.
Module 9 adds PyTorch to the optional training extra. Dashboard dependencies
arrive in a later module.
The local persistence backend verifies storage contracts; real Hopsworks access
still requires credentials and an approved runtime. Synthetic outputs remain
separate from live data and cannot establish real model performance.

