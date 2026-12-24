# Module 2 checkpoint: provider data collection

**Implemented and verified offline. Live verification is pending API credentials.**

## Scope and interfaces

Collect separate, auditable records from three HTTPS endpoints:

| Source | Endpoint | Parsed fields |
|---|---|---|
| `openweather_weather` | OpenWeather `/data/2.5/weather`, with `units=metric` | Temperature °C, humidity %, wind m/s and direction; auxiliary pressure, apparent temperature and rainfall/snowfall rates. |
| `openweather_air` | OpenWeather `/data/2.5/air_pollution` | Pollutant concentrations in µg/m³; native ordinal air category 1–5. |
| `aqicn` | WAQI `/feed/geo:lat;lon/` or pinned `/feed/@id/` | Reported AQI, individual pollutant AQIs, temperature/humidity when supplied, explicit station timestamps, location and attribution. |

`ingestion.collector.collect(settings, ...)` returns a CollectionRun containing
one record per source. A record preserves the full sanitized parsed JSON response,
exact provider time, receipt/availability time, parsed observation, source age,
distance, status and error. Successful HTTP response text and every retry's body
are retained in attempt records. Only credential redaction changes raw responses.

`ProviderObservation` is separate from the hourly contract: no timestamps are
rounded and sources are not averaged here. Module 3 will fuse them causally.

## Run this module

```powershell
# Install the added requests dependency.
.\.venv\Scripts\python.exe -m pip install -e .

# No credentials or network calls: synthetic format replay.
.\.venv\Scripts\python.exe -m agentweather collect --fixtures tests/fixtures --json

# Live collection after configuring keys in .env.
.\.venv\Scripts\python.exe -m agentweather collect --json

# Verification.
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Snapshots go to `data/raw/<live-or-fixtures>/YYYY/MM/DD/<UTC-time>_<run-id>.json`.
Use `--output-dir` to select another raw snapshot root. Publication is atomic and
refuses an existing run filename. Temporary files are cleaned after a failed write.
Each collection receives a new run ID; repeated provider observations are kept
as revisions for later deduplication, not silently discarded.

Fixtures use `manifest.json` with `kind=synthetic_test_fixtures` and a fixed aware
`received_at`. The included weather and station values are artificial examples,
not live Karachi readings, historical observations or model evaluation data.

## Failure and freshness policy

- Request timeout defaults to 10 seconds, with three total attempts.
- Retry timeout/connection errors, HTTP 429 and HTTP 5xx using bounded exponential
  backoff. Honor numeric and HTTP-date Retry-After values. A delay above the cap
  defers collection rather than retrying before the provider allows it.
- Reject redirects and permanent HTTP errors without retries. Treat provider
  application errors inside HTTP 200 JSON as failed source records.
- Preserve status, body, receipt time, error and retry delay for every attempt.
  Invalid JSON remains available as sanitized raw text. Non-finite JSON values
  are rejected. Never expose request exception URLs or credential values.
- Require explicit source time. AQICN accepts an aware ISO time or local time
  with a valid offset; ambiguous bare numeric `time.v` is not used.
- Mark a reading older than `AGENTWEATHER_SOURCE_MAX_AGE_SECONDS=10800` stale.
  Reject source time after receipt time. All persisted collection timestamps are UTC.
- Require returned coordinates within `AGENTWEATHER_MAX_STATION_DISTANCE_KM=50`
  of the configured city. AQICN must provide a station ID; a pinned ID must match.
- Preserve useful optional fields when another optional value is corrupt; flag
  the invalid field. Zero remains zero and unknown remains null.

A source marked `ok` passed parsing, freshness and location checks. It may still
have missing metrics or an unverified AQI scale. `available_metrics`, warnings
and raw auxiliary fields expose this distinction. Failed/stale observations are
retained for audit and must be filtered before feature creation.

Exit codes: `0` all source records passed; `1` partial/total source failure; `2`
invalid configuration/fixture metadata or failed output storage. Missing keys
cause explicit, saved failure records with no HTTP request for that provider.

## Source semantics and coverage gaps

OpenWeather weather uses Celsius and m/s when requested with metric units.
Its current endpoint does not provide UV or observed rain probability. Its
documented `rain.1h`/`snow.1h` rates are preserved separately; they do not populate
the canonical one-hour accumulation. Three-hour values are not divided into
invented hourly readings. See [OpenWeather current weather](https://openweathermap.org/api/current).

OpenWeather's ordinal air category remains auxiliary. Pollutant concentrations
are stored with µg/m³ units. See [the Air Pollution API](https://openweathermap.org/api/air-pollution).

AQICN's individual pollutant values are pollutant AQIs, not concentrations. Its
reported AQI remains auxiliary while `AGENTWEATHER_AQICN_AQI_STANDARD=UNVERIFIED`.
After verifying the selected station's scale, `US_EPA` permits canonical AQI.
Station identity, coordinates and originating attribution are retained. See
[AQICN's API overview](https://aqicn.org/api/) and
[its AQI calculation discussion](https://aqicn.org/faq/2015-03-15/air-quality-nowcast-a-beginners-guide/).

Real observed hourly accumulation, UV and rain/no-rain labels must be sourced and
verified before training the corresponding outputs. An entirely missing metric
cannot be repaired by imputation alone. Provider forecast probability is an
input with an issuance time, not observed truth.

Raw AQICN archives belong in private storage; do not publish live cached/archive
responses in the Git repository. Preserve provider/agency attribution for the
later dashboard, and check the provider's current data-use terms before public
deployment. Synthetic fixtures are safe format examples, clearly labelled.

## Verification results

**74 tests passed:** 14 foundation, 18 transport, 23 provider parsing and 19
collection/storage/CLI integration checks. Dependency validation found no broken
requirements. The CLI replay successfully saved three fixture records with
`mode=fixtures`, `status=ok` and `live_requests_attempted=false`.

Checks cover malformed/sparse fields, UTC timestamps and offsets, metric units,
AQI scales, timeout/rate-limit retries, partial outages, stale/future readings,
out-of-area and pinned stations, redaction in nested raw records, atomic storage,
session cleanup and actionable CLI exits. All HTTP verification used simulated
responses. No real Karachi station, provider authentication or plan entitlement
has been verified yet.

## Next checkpoint

**Module 3: hourly fusion and feature engineering.** Select eligible source rows
with a receipt-time cutoff, apply documented priority, causal gap handling,
quality flags, calendar/rolling/rate features and circular wind encoding.
