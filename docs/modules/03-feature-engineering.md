# Module 3 checkpoint: hourly fusion and feature engineering

**Completed and verified offline. No models or historical targets are trained yet.**

## Interfaces and output

- `features.fusion.fuse_records(records, settings=..., mode=..., as_of=..., start=..., end=...)`
  returns hourly fused records and exclusion counts.
- `features.engineering.engineer_hours(hours, timezone_name=..., rolling_windows=(3,6,24))`
  derives numeric features from causal inputs.
- `features.pipeline.load_collection_runs(...)`, `build_feature_run(...)` and
  `save_feature_run(...)` connect saved Module 2 collection records to an atomic,
  versioned feature artifact.
- `python -m agentweather features` exposes the module independently.

Each FeatureRow contains its UTC hour, measured `observed` values, eligible
`feature_values`, per-value quality/provenance, source-separated auxiliary inputs
and a numeric `features` dictionary. The default schema has **446 feature columns**.
FeatureRun stores city, mode, display timezone, cutoff, policy and exclusions.

## Causality and labels

At hour `t`, an input can use only a measurement whose source timestamp and
availability are both no later than `t`. Availability is the later of the
CollectionRecord receipt and ProviderObservation receipt. A reading received
at 07:05 cannot enter 07:00 inputs, even when its measurement timestamp is 07:00.
No backward fill, future interpolation, full-dataset mean or retrospective label
is used to create inputs.

Measured hourly observations are computed separately from samples in `(t-1h,t]`
received by the run's `as_of` cutoff. This allows a late-arriving real observation
to become a future training target without inserting it into earlier inputs.
They are hourly last-sample observations, not an assertion that every sensor
measured precisely at the boundary. Exact interval-specific precipitation and
probability require a source timestamp exactly at the grid hour. Module 4 must
join the `observed` values at `t+24h` by timestamp and inspect their provenance;
it must never use carried input values as ground truth.

The included synthetic sample is measured at 07:00 UTC and received at 07:05:

| UTC hour | Measured temperature observation | Temperature input | Input status |
|---|---|---|---|
| 07:00 | 29.5 °C | null | unavailable at hour cutoff |
| 08:00 | null | 29.5 °C | carried, age 1 hour |
| 09:00 | null | 29.5 °C | carried, age 2 hours |
| 10:00 | null | null | original sample expired |

The fixed cutoff and measurement age make replay reproducible. By default, the
cutoff is the latest loaded collection run's finish time, rather than the wall
clock. A lone newly collected sample can therefore leave current-hour inputs
empty until a later hour; this is an intentional availability rule.

## Source priority, duplicates and gaps

1. Exclude stale/error records, missing observations, other cities/modes,
   inconsistent source identity, future timestamps and receipts after `as_of`.
2. Within the current hour, prefer OpenWeather weather over AQICN per field;
   use AQICN canonical AQI only with a verified US EPA scale. Missing primary
   fields can fall back to the secondary source.
3. With no same-hour input, choose the freshest eligible older sample; provider
   priority breaks measurement-time ties. Fill only up to
   `AGENTWEATHER_FEATURE_MAX_CARRY_HOURS=2`, also capped by the source age limit.
   Age never resets when an input is carried again.
4. Never carry precipitation or probability across hours. Never impute measured
   target observations. UV and other entirely absent fields stay null; nighttime
   zeros and hourly accumulation are not fabricated.
5. Preserve exact duplicate events only once, choosing a deterministic run ID.
   Retain distinct receipt/content revisions, including `20 -> 30 -> 20` reversions.
   Select the newest eligible revision within the relevant source/measurement time.

Selection is per metric: a later null/corrupt field does not retract an earlier
valid value. The pipeline has no explicit provider retraction signal; if one is
introduced later, it must invalidate the appropriate earlier event explicitly.

Source-separated auxiliary columns cover OpenWeather pollutant concentrations
in µg/m³, AQICN individual pollutant AQIs, rainfall/snowfall rates, pressure and
apparent temperature. Unsupported arbitrary payload fields never enter the
numeric feature schema. Pollutant values do not become canonical AQI, and rates
do not become observed precipitation totals.

## Derived features

| Family | Derivations |
|---|---|
| Calendar | Karachi-local hour, day, month, weekday, day-of-year; cyclic hour/day-of-year sine/cosine with leap-year handling. |
| Quality | Missing/carried indicators and original measurement age for primary and auxiliary inputs. |
| Temporal | Exact one-hour lag and change; a missing current or previous value yields null change. |
| Rolling | Trailing 3-, 6- and 24-hour means, population standard deviations and usable counts, including the current hour. |
| Wind | Direction sine/cosine and their lags; shortest signed angular change; circular rolling mean, resultant length and counts. |

Range exports first compute 23 earlier hours of context, then trim to the requested
start. Available prior readings therefore supply lag/rolling inputs consistently
with a full-history export; no future readings enter the context.

Rolling statistics skip null values, expose partial-window counts and include
carried values when present. Counts are usable input counts, not independent
new sensor measurements. Standard deviation is zero for one usable sample and
null for no usable samples. Adding a future row cannot alter earlier values.

Wind is undefined when speed is zero or unknown. Across 359° and 1°, the signed
change is 2° and the circular mean is north; opposing headings have an undefined
mean when their resultant cancels. Raw direction degrees remain available for
inspection in `feature_values`; direct angular degree fields are not used as the
base numeric input. Circular mean degrees are diagnostic values that must be
encoded or excluded when selecting inputs for linear/neural models later.

## Commands and artifact policy

```powershell
# Four-hour synthetic demonstration, with expected partial coverage/exit 1.
.\.venv\Scripts\python.exe -m agentweather features --fixtures tests/fixtures --as-of 2026-11-16T10:00:00Z --json

# Process saved live snapshots (requires prior live collection).
.\.venv\Scripts\python.exe -m agentweather features --input-dir data/raw/live --mode live --json

# Checks.
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe -m pip check
```

Use aware ISO `--as-of`, `--start` and `--end` to choose a reproducible interval.
Start/end must be UTC hour boundaries; the grid is inclusive and cannot extend
beyond the cutoff hour. The default start is the earliest eligible sample's
ceiling hour. `AGENTWEATHER_FEATURE_MAX_GRID_HOURS=8784` guards oversized requests.
With explicit bounds, empty hours are represented as missing; without eligible
samples or bounds, the result is empty.

The input reader validates Module 2 schema and status, rejects corrupt input and
mixed fixture/live snapshots, and fails before publication on invalid ranges.
Snapshots publish atomically without overwriting a prior run. Fixture output is
isolated under `data/features/fixtures/`; live output uses `data/features/live/`.
These local artifacts precede Hopsworks persistence in Module 5.

Exit codes: `0` every metric has some input coverage, `1` partial coverage/empty
result, `2` invalid input/configuration or storage failure. Some coverage is not
proof of sufficient data, accuracy or training readiness.

## Verification and limitations

**123 tests passed:** 74 earlier-module checks, 19 fusion checks, 18 engineering
checks and 12 snapshot/CLI pipeline checks. The fixture CLI saved four rows with
446 columns and correctly reported missing canonical AQI, accumulation,
probability and UV. No live requests were made by feature engineering.

Checks include parent/observation receipt cutoffs, source priority/fallback,
revision reversions, expiry without chaining, zero/null preservation, no label
imputation, exact precipitation intervals, future-data invariance, calendar
timezones, circular wind, fixed auxiliary units/schema, snapshot round-trips,
mode isolation, bad timestamps and safe output publication.

Live provider credentials/coverage remain pending. Entirely absent metrics need
real sources before target creation and training. No real EDA, training performance,
forecast quality or Hopsworks deployment is claimed at this checkpoint.

## Next module

**Module 4 — historical backfill and 24-hour targets.** Reuse the normalization
and fusion contracts for supported historical observations or real archives,
preserve historical availability/provenance, join exact `t+24h` targets and keep
the newest unlabelled rows for forecasting.
