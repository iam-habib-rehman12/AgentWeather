# AgentWeather module roadmap

City: **Karachi**. Cadence: **one completed module per response**, followed by a
checkpoint. Modules 1–9 are implemented and verified with synthetic fixtures,
simulated services and local persistence, with live checks pending credentials
and an approved Hopsworks SDK runtime. The remaining
completion checks define work for later responses.

| # | Module | Status | Completion check |
|---|---|---|---|
| 1 | Foundation and configuration | Complete | Installable Python package; validated Karachi settings; UTC and unit contracts; secret-safe setup checker; Git initialized; foundation checks pass. |
| 2 | API data collection | Complete offline | OpenWeather/AQICN adapters preserve raw payloads and timestamps; fixtures verify parsing, missing fields, timeout, rate-limit and partial-source failure handling. Live checks follow when keys are available. |
| 3 | Feature engineering | Complete offline | Fuse to one city/hour; documented source priority and causal carry; calendar, rate-of-change and rolling features; missingness/source age/provenance; circular wind; 123 total checks pass. |
| 4 | Historical backfill and targets | Complete offline | Provider/canonical archives with explicit availability; optional OpenWeather historical pollutant API; shared features; stable raw/target IDs; exact +24h joins; latest unlabelled rows retained; 184 total checks pass. |
| 5 | Hopsworks feature store | Complete offline; live pending | Explicit versioned schemas, immutable raw/features/targets and complete-manifest reconstruction; real SDK adapter and durable local round-trip; six ledger/state contracts. Hopsworks credentials and an approved native SDK runtime are still needed for remote job/Arrow verification. |
| 6 | EDA and naive baseline | Complete offline; real data pending | Measured/input/label EDA, circular wind and exact lag correlations; shared chronological split purged for horizon/late labels; causal daily baseline RMSE/MAE/R² with Brier/circular errors; HTML/JSON/plot artifacts; 295 total tests pass. Synthetic336-hour scores are format checks. |
| 7 | Classical ML model | Complete offline; real data pending | Eight Random Forest outputs, train-only median/indicators, binary rain and circular wind; causal feature recomputation; full versus common-pair baseline scores; immutable models/report and verified reloads. 363 total tests pass; fixture scores establish no real performance. |
| 8 | Statistical model | Complete offline; real data pending | Eight SARIMAX outputs on regular measured hourly training series; NaN gaps and frozen-parameter causal state replay; exact +24 forecasts; same split/common baseline pairs; diagnostics, immutable models and reloads. 401 total tests pass; fixture scores establish no real performance. |
| 9 | [LSTM and model promotion](modules/09-lstm-promotion.md) | Complete offline, live pending | PyTorch LSTM on causal windows, three-family validation against persistence and saved models, local registry round-trip and Hopsworks adapter tests. Seven synthetic outputs improved, with UV on persistence. All 520 tests pass. |
| 10 | Forecast Agent and LangGraph | Next | Real shared-state LangGraph orchestration; load champion model and newest features; persist next-24h forecasts and graph state; log decisions and feature freshness. |
| 11 | Alert and Weather Report agents | Pending | Fixed hazard rules across all six groups and three audiences; daily/new-alert news reports; optional Groq calls with deterministic fallbacks; prompt/response/latency/status and failures stored. |
| 12 | Drift Agent and retraining | Pending | Detect data drift and matured prediction-error drift separately; persist scores, thresholds, sample counts and actions; request extra training with cooldown; team notification hookup is configurable. |
| 13 | Streamlit dashboard and explanations | Pending | All forecast outputs, news report, alerts/activity, EDA, SHAP/LIME, drift and failed calls; useful empty/stale/error states. |
| 14 | Automation, deployment and report | Pending | Hourly ingestion/forecast and daily/on-drift training in GitHub Actions; public dashboard verified; deployment URL and measured technical/agent-performance report committed to the repository. |

## Checkpoint rules

1. Implement the current module in its own files with explicit interfaces.
2. Verify failure cases that could corrupt data, forecasts or persisted state.
3. Record commands, results, decisions and external dependencies in a checkpoint.
4. Update this status table only after the completion checks actually pass.
5. Stop at the module checkpoint and continue with the next module when requested.

## External inputs needed later

- **Module 2:** OpenWeather key, AQICN token, verified station identity/location and
  endpoint coverage for Karachi. Configure secrets locally or in service secrets.
- **Module 4:** Historical access or real hourly archives with provenance. Many
  standard API plans do not include historical observations or every metric.
- **Modules 5/9:** Hopsworks project and API key, compatible SDK and verified
  feature-store/model-registry access.
- **Module 11:** Optional Groq key. Rules and fallback narration must work without
  it. The selected model must be available to the account when integrated.
- **Module 14:** GitHub repository destination and a configured free hosting
  account. Free plans, API quotas and runtime limits must be checked at deployment.

Local fixture checks can proceed before credentials are present. They cannot
substitute for live integration checks or establish real model performance.

