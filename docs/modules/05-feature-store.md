# Module 5 checkpoint: Hopsworks feature-store persistence

**Implemented and verified offline. A live Hopsworks round-trip remains pending.**

This module persists the outputs of Modules 2–4 through one repository interface.
It provides a real Hopsworks SDK adapter and a separate SQLite verification backend.
It also establishes the storage contracts for the later agent modules; it does
not run agents, train models or create forecasts.

## Run the offline checkpoint

```powershell
.\.venv\Scripts\python.exe -m agentweather store-demo --archive tests/fixtures/history --json
.\.venv\Scripts\python.exe -m agentweather store-read --backend local --mode fixtures --json
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe -m pip check
```

The demonstration stores and reconstructs 72 synthetic raw events, 72 hourly
feature rows with 446 numeric features and 72 target rows. Targets contain
48 fully labelled origins and 24 forecasting-only origins. A repeated command
creates no new rows and reuses its manifests. The database is
`data/store/verification.sqlite`; override it with `--database`.

`backend=local`, `synthetic=true`, `mode=fixtures` and
`external_connections_tested=false` make its limitations explicit. These are
artificial format checks, not Karachi training data or cloud verification.

## Configure and verify Hopsworks

The optional dependency is pinned to the published
[Hopsworks 5.2.3 SDK](https://pypi.org/project/hopsworks/5.2.3/).
It includes `hsfs`; do not install a separate legacy `hsfs` package.
The SDK supports the project's Python 3.11–3.13 range. The implementation was
checked against its published and installed source in the
[official repository](https://github.com/logicalclocks/hopsworks-api).

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[hopsworks]'
.\.venv\Scripts\python.exe -m agentweather doctor --services hopsworks --json
```

Set `HOPSWORKS_API_KEY` and `HOPSWORKS_PROJECT` in the existing `.env` or managed
secrets. The default host is `c.app.hopsworks.ai`. The SDK uses noninteractive
Python-engine login with TLS hostname verification. Credentials, raw SDK
exceptions and SDK console output do not enter the command summary.

**This workspace has neither required credential.** Optional dependency
installation and `pip check` succeeded, but an actual `hsfs` import on this
Windows machine failed because Application Control blocked the
`confluent_kafka.cimpl` native dependency. The OS policy was not changed.
Use an approved SDK environment, such as the intended Linux runner, or resolve
that dependency through the machine's normal administration process. An offline
mock test or successful package installation does not establish SDK runtime or
remote account access.

```powershell
# Defaults to the real Hopsworks backend and live tables.
.\.venv\Scripts\python.exe -m agentweather store-init --json

# Use the paths returned by features/backfill/targets for these two files.
.\.venv\Scripts\python.exe -m agentweather store-sync --mode live --raw-dir data/raw/live --feature-file <feature-snapshot.json> --target-file <target-dataset.json> --json

# Select explicit immutable snapshots when several share a cutoff.
.\.venv\Scripts\python.exe -m agentweather store-read --mode live --kind features --snapshot-id <feature-run-id> --json
.\.venv\Scripts\python.exe -m agentweather store-read --mode live --kind targets --snapshot-id <dataset-id> --json
```

Replace angle-bracket placeholders with actual paths/IDs; they are not literal
PowerShell arguments. Raw, feature and target imports can run separately. A target
import requires its linked complete feature snapshot, supplied in the same sync
or already present in the store. `store-read --output-file PATH` exports a
reconstructed JSON snapshot and refuses to overwrite an existing file.

For a genuine live check, `store-init` must validate the groups, then `store-sync`
must complete ingestion and reconstruct the original data via remote offline
reads. Only the latter reports `verified=true`. A subsequent process should use
`store-read` to verify durability. No live result is claimed at this checkpoint.

## Versioned groups and primary keys

Physical names are `<prefix>_<table>_<mode>`, for example
`agentweather_hourly_features_live`. Every group has an explicit version,
primary key, event-time column and typed schema. Change
`AGENTWEATHER_FEATURE_STORE_PREFIX` to use another namespace and
`AGENTWEATHER_FEATURE_STORE_VERSION` for a new physical version; mismatched
existing schemas are rejected instead of altered or recreated.

All primary keys below additionally include `content_hash`, a revision digest.
Every row includes city, mode and lossless canonical JSON. Stored query columns
and reconstructed JSON must agree. Missing measurements/labels stay null;
measured zero stays zero.

| Group | Natural identity | Event time | Contents |
|---|---|---|---|
| `raw_runs` | run ID, city | start | Collection metadata, exact child revisions and original source order |
| `raw_events` | run ID, record ID, city | receipt | Original sanitized source record, native measurement time, eight nullable measurements |
| `feature_runs` | feature run ID, city | cutoff | Feature policy, provenance/counts and exact hourly child revisions |
| `hourly_features` | feature run ID, city, feature hour | feature hour | 446 typed numeric features and full measured/input quality JSON |
| `target_datasets` | dataset ID, city | cutoff | Horizon, rain threshold, availability assumptions, linked feature run and child revisions |
| `hourly_targets` | dataset ID, target row ID, city | feature hour | Exact valid hour, partition, eight nullable labels and unchanged inputs/provenance |
| `forecasts` | run ID, city, metric, valid hour | issuance | Existing ForecastRecord ledger contract |
| `decisions` | event ID, city | occurrence | Agent, action, reason and details |
| `llm_calls` | call ID, city | occurrence | Provider/model, exact prompt/response, latency, status and error code |
| `failures` | event ID, city | occurrence | Component, error code, message and details |
| `drift_events` | event ID, city | occurrence | Metric, data/model drift, score, threshold, sample count and action |
| `graph_states` | graph ID, revision, city | occurrence | State ID, parent state ID, run ID and shared JSON state |

Fixture and live modes use separate groups. Imports check nested city, mode,
source/run identity, ordered unique feature hours and availability cutoffs.
Target imports recompute eligibility from the linked measured feature snapshot,
rejecting altered labels, wrong horizons or imputed truth. Different feature
cutoffs and target datasets coexist; maturation does not overwrite older history.

## Backend and retry policy

Groups use offline HUDI storage, `online_enabled=false`, `stream=false` and no
automatic statistics. HUDI uses a managed ingestion job, avoiding the SDK's
default Delta writer whose native dependency is unavailable on Windows. No local
Spark/JVM is required. The account must support these managed jobs and remote
Arrow Flight reads; service availability, quotas and network access need live
verification.

Inserts explicitly disable overwrite and wait for the managed job. A verified
empty ingestion timeline represents an empty group before its first write;
metadata or query failures never become an assumed empty result. Committed
groups are read through the SDK's Python Arrow Flight path. The read timeout is
bounded by `AGENTWEATHER_HOPSWORKS_READ_TIMEOUT_SECONDS` (default 60 seconds).

Batches preflight natural-key conflicts, publish child rows, verify readback and
then publish a complete manifest. Manifests pin exact child content revisions.
An interrupted batch leaves recoverable orphan rows without exposing an
incomplete snapshot or invalidating a previous complete snapshot. Retrying
reuses matching rows. Readers reject missing, altered or duplicated committed
children. Hopsworks has no cross-group transaction; this is a manifest protocol,
not an atomic multi-table commit.

Content hashes in primary keys prevent concurrent differing writes from
overwriting each other. Read-before-write conflict checks cannot provide a
distributed lock: concurrent conflicting manifests cause a visible ambiguity.
Use one writer for each logical snapshot or graph revision. This module does not
implement distributed coordination. Import `created` counts describe new rows
submitted after preflight, not a service-level concurrent insert counter.

Graph revisions require their persisted immediate parent; forks at the same
revision are rejected. `latest_graph_state` verifies a complete parent chain.
`latest_feature_run` chooses a complete manifest by its parsed UTC cutoff and
rejects ties; it never assembles an input from independent newest hourly revisions.

All four service credential values and common credential fields are redacted at
the storage boundary, including nested ledger text/JSON. Forecasts and logs are
not synthesized by the real ingestion commands. Later LangGraph modules call
`FeatureRepository.put_events` with validated records.

## Verification and next module

**242 tests pass:** 184 checks from prior modules, 18 Hopsworks adapter checks,
21 repository checks, 12 ledger contract checks and seven CLI checks.
`pip check` reports no broken requirements. The optional installed pandas/pyarrow
test verifies the actual Parquet upload format preserves fractional doubles,
nulls, measured zero, UTC microseconds and Unicode JSON/content hashes. It does
not import the blocked `hsfs` native dependency or contact Hopsworks.

Offline tests cover SDK calls/configuration, UTC/null conversion, schema mismatch,
complete round-trips, retries, corrupt readback, interrupted writes, input/label
integrity, copied-model validation, ledger redaction and graph lineage. The
synthetic CLI demonstrates original source order, 446 numeric features, stable
snapshot reuse and reconstructable labels. Required live checks remain explicit.

**Next: Module 6 — EDA and naive baseline.** Read a complete real dataset through
the repository, inspect coverage and seasonality, create a chronological split
purged for the 24-hour horizon and evaluate the naive baseline.
