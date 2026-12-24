# Module 1 checkpoint: foundation and configuration

## Scope

Establish an installable, configured Python project for Karachi with explicit
contracts for the later data and forecasting modules.

## Implemented

- `src/agentweather` package, `pyproject.toml` and a verified CLI entry point:
  `python -m agentweather`. A console entry point is also registered in package
  metadata, but its generated Windows launcher is blocked on this machine.
- Validated city, coordinates, IANA timezone, local paths and secret settings.
- Karachi defaults; environment-over-dotenv precedence; empty credentials treated
  as missing; separate offline checks for ingestion, Hopsworks and optional LLM.
- Canonical units and six display groups containing eight numerical outputs.
- Observation contracts preserving missing values and accepting only aware,
  UTC-hour-aligned timestamps. Forecast records distinguish feature, issuance
  and target times and enforce the exact 24-hour horizon.
- Git initialization and ignore rules for credentials and generated files.
- Numbered roadmap and implementation decisions for the remaining modules.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m agentweather doctor
.\.venv\Scripts\python.exe -m agentweather doctor --json
```

Results: editable package installation succeeded; `pip check` found no broken
requirements; **14 tests passed**; text and JSON setup diagnostics succeeded for
Karachi. Git ignore checks confirmed that credentials, the virtual environment
and generated data/model paths are excluded while `.env.example` remains tracked.

Foundation tests cover defaults and settings precedence, missing secrets, secret
redaction, coordinate/timezone validation, six-group/eight-output mapping,
missing-versus-zero preservation, UTC normalization, naive/unaligned time
rejection, metric bounds and invalid forecast timing. No live provider or cloud
checks are included in this module.

Windows Application Control blocked execution of the generated
`.venv/Scripts/agentweather.exe` launcher. Use the verified `python -m agentweather`
command shown above. No system security settings were changed.

## Next module

**Module 2: API data collection.** Build provider clients with raw payload
preservation, fixture-based parsing checks, timeouts/retries, quota handling,
source freshness and explicit handling of unavailable UV/probability fields.
Live verification will need configured API keys and endpoint entitlement.
