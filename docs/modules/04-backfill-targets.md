# Module 4 checkpoint: historical backfill and 24-hour targets

**Completed and verified offline. Real archive coverage and API authentication remain pending.**

## What this module adds

- Validated provider-payload and canonical-observation archive import.
- Explicit historical availability, units, city/station coverage and provenance.
- Reuse of the existing provider parsers, hourly fusion and 446-column features.
- Optional OpenWeather historical pollutant download in daily UTC chunks.
- Exact timestamp `t + 24h` labels, missing-label reasons and forecast-only rows.
- Stable raw event/row/artifact IDs, retry reuse, atomic output and import audits.

## Run the checkpoint

```powershell
.\.venv\Scripts\python.exe -m agentweather backfill --archive tests/fixtures/history --json
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe -m pip check
```

The synthetic archive covers **12 November 2026 07:00 UTC through 15 November
2026 06:00 UTC**, with publication five minutes after each measurement. It has
73 input lines and **72 unique hourly events**. The final cutoff is 15 November
06:05 UTC, yielding **48 fully labelled origins and 24 forecast-only origins**.
Every numeric value is artificial; this dataset must not be used for real model
training, evaluation, reports or public dashboard claims.

Repeating the command creates zero new raw events, reuses its feature and target
snapshots and writes a separate import audit. Row keys are stable city/hour/horizon
identities. Different actual observations or policies produce new versions.

## Archive formats

An archive directory contains `manifest.json` and a declared JSONL records file.
The records path must resolve inside that directory. All lines are validated
before any raw records are published. Empty/malformed input, non-finite values,
wrong city/location, invalid units/timestamps or unsupported sources fail clearly.

Common manifest fields:

| Field | Meaning |
|---|---|
| `schema_version` | `1` |
| `kind` | `historical_archive` for real data, `synthetic_test_archive` for test data |
| `format` | `provider_payloads` or `canonical_observations` |
| `city`, `description`, `origin` | Required location and provenance description/reference |
| `records_file` | Relative path inside the archive, default `records.jsonl` |
| `availability_policy` | `recorded` or explicitly declared `assumed_delay` |
| `assumed_delay_seconds` | Required only for assumed delay; finite and nonnegative |
| `aqi_standard` | `US_EPA` only for verified canonical AQI; otherwise `UNVERIFIED` |
| `units` | Required canonical unit per supplied metric in a canonical archive |
| `downloaded_at` | Optional actual download time, separate from historical publication |

For `provider_payloads`, each record declares `source` and original `payload`.
Supported sources are `openweather_weather`, `openweather_air` and `aqicn`; their
Module 2 parsers are reused. No canonical measurement overrides are accepted.
Coordinates and pinned station IDs are checked. Provider rates/categories retain
their original meaning and do not become measured accumulation or US AQI.

For `canonical_observations`, each record declares `source=historical_archive`,
an aware hour-aligned `observed_at`, coordinates, optional station ID, and a
`measurements` object. Its manifest must declare the exact canonical unit for
every supplied field: US AQI, °C, mm, fraction, %, index, m/s or degrees. Physical
bounds and a verified AQI scale are enforced. The measurement source must supply
real observed hourly totals/UV/etc.; the importer does not invent missing metrics.
See the synthetic fixture for a complete format example, not real values.

```powershell
# Place an actual, documented archive under ignored local data storage.
.\.venv\Scripts\python.exe -m agentweather backfill --archive data/archives/karachi --json

# Multiple archives of the same real/fixture mode can be combined.
.\.venv\Scripts\python.exe -m agentweather backfill --archive data/archives/june data/archives/july --json
```

## Historical availability

`recorded` requires a valid `available_at` for each record. Preserve the actual
original publication/receipt time if known. Downloading an old archive today
does not establish that it was available at the time of measurement.

`assumed_delay` requires an explicit delay and forbids simultaneous recorded
availability. Reconstructed availability is `observed_at + delay`. This is an
assumption, not verified history; the raw records, dataset and import audit expose
it. Import and download times do not change a stable observation event's identity.

Measured labels received late can remain valid historical observations once known
by the dataset cutoff. They cannot enter inputs for hours before their availability.
The feature pipeline's original source-age carry limit remains active. Unknown
historical availability can therefore leave past input columns missing; never
silently backdate receipts to improve training coverage.

## Optional historical API download

```powershell
.\.venv\Scripts\python.exe -m agentweather backfill-air --start 2026-11-12T00:00:00Z --end 2026-11-15T00:00:00Z --assume-delay-seconds 300 --json
```

This requires `OPENWEATHER_API_KEY` and actual account access to the history
endpoint. Dates are aware UTC hour boundaries; start is inclusive and end is
exclusive. Requests use at-most-24-hour chunks and enforce end exclusivity locally.
The adapter preserves source timestamps, concentrations, ordinal categories,
complete sanitized responses and every request attempt. A failed chunk publishes
no complete archive. Repeated identical downloads reuse the archive and retain
new audit records. Historical publication time is not returned, so the explicit
delay assumption is mandatory.

The documented endpoint supplies pollutant history from **27 November 2020**.
It supplies concentrations and OpenWeather's ordinal AQI, so it cannot by itself
provide verified US AQI or the full weather target set. Availability, quotas and
plan entitlement must be verified with the user's account; no free-plan guarantee
is made. See [OpenWeather's Air Pollution documentation](https://openweathermap.org/api/air-pollution).

AQICN/provider archives retain source attribution and scale. Store real raw data
privately under `data/`; do not publish cached/archived API responses in Git.
See [AQICN's API and data-use information](https://aqicn.org/api/).

## Exact targets and row partitions

TargetDataset rows contain a stable row ID, city, feature timestamp, exact valid
timestamp, unchanged numeric inputs, per-metric targets and label provenance.
The lookup is by `(city, feature_timestamp + 24h)`, not row position. A gap never
shifts another hour's measurement into its place.

Labels require measured `observed` values with matching city/hour/source,
measurement time in the target hour and publication no later than the dataset
cutoff. Precipitation also requires exact interval matching. Carried inputs,
missing values, invalid provenance and unknown labels are never truth.

`rain_probability` learns `1.0` when observed hourly accumulation exceeds
`AGENTWEATHER_RAIN_EVENT_THRESHOLD_MM` (default zero), otherwise `0.0`. It does
not learn the provider's stored probability as a target. Later model modules
must produce/calibrate a probability from these binary events.

| Partition | Meaning |
|---|---|
| `labelled` | All eight target fields are measured/derived and known |
| `partial` | Matured target time, with some target fields missing |
| `unlabelled` | Matured target time, with no eligible target fields |
| `forecast_only` | Target valid time is after the cutoff; all labels remain null |

On a current, continuous hourly dataset, the newest 24 origin hours fall into
`forecast_only`. Older gaps remain distinguishable from not-yet-matured targets.
Per-metric label counts describe coverage, not sufficient sample size or model
accuracy. Cold-start/missing input features remain exposed even in a labelled row.

```powershell
# Target creation from normalized live collection snapshots.
.\.venv\Scripts\python.exe -m agentweather targets --input-dir data/raw/live --mode live --json

# Select origin hours; later observations are retained for their +24h targets.
.\.venv\Scripts\python.exe -m agentweather backfill --archive tests/fixtures/history --start 2026-11-12T19:00:00Z --end 2026-11-13T07:00:00Z --json
```

`--start`/`--end` select inclusive origin hour boundaries. The archive backfill
retains prior rolling context and up to 24 hours of later target observations.
Explicitly requested hours with no measurements are retained. `--as-of` controls
label availability, defaulting to the latest archived availability; default
origin end is clipped to the latest source hour so importing old data today does
not create years of artificial empty rows. The configured grid limit still applies.

## Persistence and verification

Outputs are separated by fixture/live mode:

- `data/raw/`: stable one-event Module 2 collection snapshots.
- `data/features/`: stable feature artifacts, including target-context hours.
- `data/targets/`: exact-horizon datasets linked to their feature artifact.
- `data/backfills/`: stable source provenance plus per-import audit records.
- `data/archives/`: downloaded/supplied private archives.

Identical existing artifacts are reused; conflicting content is rejected without
overwrite. Atomic publication permits a retry to recover from a partial local
write without duplicating observations. Download time, records filename and
input/duplicate line counts are retained in the import audit, separate from
semantic archive identity. Adding an exact duplicate line therefore reuses the
same dataset. Existing provenance files that include legacy import counts can
also be reused without rewriting them; other conflicting content is rejected.

**184 checks passed:** 123 prior-module checks, 16 archive checks, 13 historical
API checks, 18 target checks and 14 backfill pipeline/CLI checks. The synthetic
CLI demonstrated 72 unique events, 48 fully labelled rows, 24 forecast-only rows
and retry reuse. Tests cover gaps, late/imputed/invalid labels, exact ranges,
future-label exclusion, binary rain labels, mode isolation, explicit availability,
unit/time/path validation, revisions, idempotency, lineage and safe publication.

No live API authentication, real archive coverage or training performance is
claimed. Provider gaps must be resolved using verified real observations before
the modelling modules. Hopsworks persistence comes next.

## Next module

**Module 5 — Hopsworks feature-store persistence.** Store raw observations,
features and targets with stable primary keys and versioned schemas, and establish
forecast, agent-call, failure, drift and shared-state storage contracts.
