# Module 6 checkpoint: EDA and naive baseline

**Implemented and verified offline. Real Karachi EDA and baseline performance remain pending real observations.**

This module reads one complete feature/target dataset, describes measured data
and input/label coverage, exports a reproducible chronological split and scores
exact daily persistence. It uses Scikit-learn metrics and Matplotlib scientific
plots. Training a fitted model begins in Module 7.

## Run the checkpoint

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[analytics]'
.\.venv\Scripts\python.exe -m agentweather analyze-demo --json
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe -m pip check
```

The separate two-week demonstration contains **336 artificial hourly rows**,
covering 1 November 2026 00:00 UTC through 14 November 2026 23:00 UTC. Its
instantaneous publication policy is explicitly artificial. The generator adds
deterministic daily cycles, trends, intermittent rain and rotating wind so the
scoring and plotting paths can be checked. It is tagged in mode, feature policy,
JSON, HTML and each exported figure. It must not be used as real training data.

The default split produces **225 training origins, 24 purged origins, 63
validation origins and 24 forecasting-only origins**. All eight outputs have
63 scored baseline pairs. The synthetic UV pattern repeats exactly each day,
so its baseline RMSE is zero by construction; that says nothing about real
forecasting skill. No real baseline performance is claimed here.

The JSON summary prints the HTML report and machine-readable artifact paths.
Artifacts are under `data/analysis/<mode>/<analysis_id>/`:

| File | Contents |
|---|---|
| `report.html` | Readable report with embedded charts and synthetic/coverage limitations |
| `analysis.json` | EDA, split, baseline scores/pairs, data fingerprints, dependency versions and warnings |
| `split.json` | Exact training, validation, purged, unlabelled and forecasting-only row IDs |
| `baseline.json` | Scores, eligible/missing counts, scored row IDs and prediction/label provenance |
| `observations.png` | Measured time series with visible missing-hour breaks |
| `distributions.png` | Histograms, binary rain outcomes and a wind direction polar histogram |
| `hourly_profiles.png` | Local-hour measured means; circular means for wind |
| `correlations.png` | Pairwise measured correlations with wind sine/cosine columns |
| `baseline.png` | Measured validation truth and daily persistence on scored pairs |
| `manifest.json` | Published file hashes for integrity/retry verification |

Identical reruns reuse verified artifacts. Different input content, split choices,
protocol/report versions or dependency versions produce another fingerprint.
The complete directory publishes after rendering; conflicting or incomplete
existing content is rejected without overwrite. Manifests also verify exported
split/baseline JSON against the full analysis, not just file hashes.

## Read complete stored datasets or paired files

```powershell
# Read the Module 5 local synthetic dataset through the same repository interface.
$storeDemo = .\.venv\Scripts\python.exe -m agentweather store-demo --archive tests/fixtures/history --json | ConvertFrom-Json
.\.venv\Scripts\python.exe -m agentweather analyze --backend local --mode fixtures --dataset-id $storeDemo.dataset_id --json
```

The original **72-hour archive publishes at t + 5 minutes**. Its measured view
has 48 matured labelled origins, but its exact-hour readings were not available
at issuance t. Its daily baseline correctly has **zero eligible prediction
pairs**. Those missing predictions stay missing; the publication times are not
backdated and carried t-1 values do not masquerade as exact daily persistence.
The new 336-hour generator exists to exercise scoring while retaining that
original timing test.

For real Hopsworks data, configure the Module 5 project/key and approved SDK
runtime, then supply the complete real dataset ID returned by `store-sync`:

```powershell
# Set this variable to an actual live TargetDataset ID.
$datasetId = 'replace-with-real-dataset-id'
.\.venv\Scripts\python.exe -m agentweather analyze --mode live --dataset-id $datasetId --json
```

The default backend is Hopsworks. No Hopsworks connection was verified in this
module because credentials remain missing and the Windows native SDK issue
documented in [Module 5](05-feature-store.md) remains unresolved.

Validated local files can also be used:

```powershell
$featureFile = 'replace-with-feature-snapshot.json'
$targetFile = 'replace-with-target-dataset.json'
.\.venv\Scripts\python.exe -m agentweather analyze --mode live --feature-file $featureFile --target-file $targetFile --json
```

Both files are required. The analysis revalidates model copies, nested finite
metadata, canonical causal bounds, city/mode/cutoff, feature lineage, unique
hourly origins and every exact measured target against the linked feature
snapshot. It does not splice independent newest revisions together. Fixture
data requires explicit fixture mode; the known synthetic demo policy is rejected
if relabelled live.

`analyze` returns 0 for a completed synthetic demonstration or a real dataset
with a ready split and usable scores for every output, 1 for partial real
coverage or an unavailable external dependency/connection, and 2 for invalid
input/split, missing snapshots or artifact conflicts. Sample counts and warnings
remain visible; success is not a sample-size or model-quality guarantee.

## EDA definitions

EDA keeps three views separate:

- **Measured observations:** values known by the snapshot cutoff with eligible
  measured source/interval provenance. Carries are excluded from distributions.
- **Causal inputs:** values available by each feature hour, with counts for
  observed/carried/missing status and sources.
- **Targets:** measured +24-hour labels, with missing reasons and unmatured
  origins counted separately.

Each output has count, mean, population standard deviation, min/max and
interpolated quartiles. Missing values do not become zeros; genuine dry hours
remain zero. Rain probability's measured series is the binary outcome derived
from accumulation above the dataset's rain threshold. Stored provider
probability remains a separate input with its own coverage.

Wind distributions use circular means, resultant length, circular standard
deviation and angular spread. Raw-degree percentiles remain labelled linear
summaries because their interpretation depends on the 0° seam. Calm or
unknown-speed direction is excluded. Correlations use wind sine/cosine rather
than raw-degree Pearson values.

The report includes pairwise correlation counts/status, UTC grid gaps and
longest missing runs, all 446 feature-column missingness/constant flags,
local-hour/day-of-week/month summaries in the snapshot timezone, and exact
24-hour/168-hour lag correlations. Lag pairs join timestamps across gaps.
Constant/insufficient correlations are null with reasons.

Seasonality support uses actual measured hours, local days, hour-of-day and
month-of-year coverage. Sparse multi-year spans or twelve observations all in
January do not establish a year of seasonality. The two-week fixture does not
establish annual patterns. Full-period EDA is descriptive; later preprocessing
and feature selection must be fitted only on training rows.

## Shared chronological evaluation protocol

The default validation fraction is 20% of **matured origin hours**, independent
of per-metric missing labels. Set `--validation-fraction` or an aware hourly
`--validation-start` to choose another boundary. A requested start inside a grid
gap selects the next existing matured origin, recorded in the split.

Training rows must satisfy both:

1. `valid_at < first_validation_feature_timestamp`.
2. Every available training label was published strictly before that boundary.

The first condition purges the 24-hour target horizon; the second removes late
labels that would not be known when training finished. Equality is purged.
Newest unmatured origins are excluded from both training and validation.
Partial and matured unlabelled origins keep their positions in the common
window; each model selects eligible measured labels per metric inside it.

For valid hour t + 24, the naive prediction is the measured **causal same-hour
input at t**. It requires observed quality, native measurement in `(t - 1h, t]`
and receipt no later than t. Accumulation must end exactly at t. Carried, missing,
out-of-hour or late inputs are excluded. A later revision in the retrospective
observed view cannot replace the earlier same-hour input known at t.

Scikit-learn computes RMSE, MAE and R² for each output. R² is null with a reason
for fewer than two pairs or constant truth. Numeric overflow is exposed rather
than serialized as NaN/infinity. Wind also reports shortest-angle MAE/RMSE;
scalar errors alone are misleading across 0°/360°. Rain event persistence is
binary, so Brier score equals its mean squared error. It is not a calibrated
probability model.

`baseline.json` retains every scored row ID and source/label provenance. Later
families must reuse the fixed validation window and the same per-metric pair
IDs for their baseline comparison, while reporting prediction coverage. This
module fits no imputer, scaler or predictive model and promotes no model.

## Next module

**295 tests pass:** 242 previous checks, 17 EDA checks, 22 baseline/split checks,
six shared-validation checks and eight pipeline/CLI/artifact checks.
Analytics installation and `pip check` succeeded. The actual CLI rendered all
five scientific plots and an HTML report; plots were visually inspected.
The real Hopsworks/real-data path remains pending the previously documented
credentials/runtime requirements and actual observations.

**Module 7 — Classical ML model.** Fit a Ridge/Random Forest family with
preprocessing learned only from purged training rows, compare each output on
the saved baseline pairs and save reproducible model artifacts.
