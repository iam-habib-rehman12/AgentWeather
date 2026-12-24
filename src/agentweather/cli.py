"""Run independently verifiable AgentWeather modules."""

import argparse
import json
import sys
from pathlib import Path

from pydantic import AwareDatetime, TypeAdapter, ValidationError

from agentweather import __version__
from agentweather.config import Settings
from agentweather.metrics import FORECAST_HORIZON_HOURS, METRIC_SPECS, PUBLIC_METRIC_GROUPS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentweather", description="AgentWeather module tools")
    parser.add_argument("--version", action="version", version=f"AgentWeather {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Validate local settings without calling external APIs")
    doctor.add_argument("--env-file", default=".env", help="Settings file (default: .env)")
    doctor.add_argument("--services", nargs="+", choices=("ingestion", "hopsworks", "llm"), default=[])
    doctor.add_argument("--json", action="store_true", help="Print a machine-readable, secret-free result")
    collection = commands.add_parser("collect", help="Collect provider records, or replay labelled test fixtures")
    collection.add_argument("--env-file", default=".env", help="Settings file (default: .env)")
    collection.add_argument("--fixtures", type=Path, help="Replay a synthetic fixture directory without making HTTP calls")
    collection.add_argument("--output-dir", type=Path, help="Raw snapshot root (default: configured data_dir/raw)")
    collection.add_argument("--json", action="store_true", help="Print a secret-free collection summary")
    features = commands.add_parser("features", help="Fuse hourly records and derive causal model inputs")
    features.add_argument("--env-file", default=".env", help="Settings file (default: .env)")
    feature_input = features.add_mutually_exclusive_group()
    feature_input.add_argument("--fixtures", type=Path, help="Replay synthetic provider fixtures without HTTP")
    feature_input.add_argument("--input-dir", type=Path, help="Collection snapshot directory (default: data_dir/raw/<mode>)")
    features.add_argument("--mode", choices=("live", "fixtures"), default="live", help="Input snapshot mode; --fixtures selects fixtures automatically")
    features.add_argument("--as-of", help="Aware ISO timestamp cutoff (default: latest input run finish time)")
    features.add_argument("--start", help="Inclusive UTC hour boundary, ISO timestamp")
    features.add_argument("--end", help="Inclusive UTC hour boundary no later than as_of, ISO timestamp")
    features.add_argument("--output-dir", type=Path, help="Feature snapshot root (default: configured data_dir/features)")
    features.add_argument("--json", action="store_true", help="Print feature and missingness summary")
    backfill = commands.add_parser("backfill", help="Import historical archives, reuse features and join 24-hour targets")
    backfill.add_argument("--archive", type=Path, nargs="+", required=True, help="Archive folder(s) with manifest.json and records.jsonl")
    targets = commands.add_parser("targets", help="Join targets from saved Module 2 collection snapshots")
    targets.add_argument("--input-dir", type=Path, help="Snapshot input (default: data_dir/raw/<mode>)")
    targets.add_argument("--mode", choices=("live", "fixtures"), default="live")
    for command in (backfill, targets):
        command.add_argument("--env-file", default=".env")
        command.add_argument("--as-of", help="Aware ISO label availability cutoff (default: latest historical availability)")
        command.add_argument("--start", help="Inclusive origin start, UTC hour boundary")
        command.add_argument("--end", help="Inclusive origin end, UTC hour boundary; target context is retained")
        command.add_argument("--output-dir", type=Path, help="Artifact root (default: configured data_dir)")
        command.add_argument("--json", action="store_true")
    air_history = commands.add_parser("backfill-air", help="Download historical OpenWeather pollutants and run backfill")
    air_history.add_argument("--env-file", default=".env")
    air_history.add_argument("--start", required=True, help="Inclusive UTC hour boundary")
    air_history.add_argument("--end", required=True, help="Exclusive UTC hour boundary")
    air_history.add_argument("--assume-delay-seconds", type=float, required=True,
                             help="Explicit assumption for historical publication delay; not verified availability")
    air_history.add_argument("--archive-dir", type=Path, help="Download root (default: data_dir/archives)")
    air_history.add_argument("--output-dir", type=Path, help="Artifact root (default: data_dir)")
    air_history.add_argument("--json", action="store_true")
    store_init = commands.add_parser("store-init", help="Create or validate versioned feature-store groups")
    store_sync = commands.add_parser("store-sync", help="Persist snapshots and verify complete offline readback")
    store_demo = commands.add_parser("store-demo", help="Verify storage using an explicitly synthetic historical archive")
    store_read = commands.add_parser("store-read", help="Reconstruct a complete stored snapshot")
    for command in (store_init, store_sync, store_demo, store_read):
        command.add_argument("--env-file", default=".env")
        command.add_argument("--backend", choices=("local", "hopsworks"), default="local" if command is store_demo else "hopsworks")
        command.add_argument("--database", type=Path, help="SQLite verification database; used only by --backend local")
        command.add_argument("--mode", choices=("live", "fixtures"), default="live")
        command.add_argument("--json", action="store_true")
    store_sync.add_argument("--raw-dir", type=Path, help="Directory of Module 2 collection snapshots")
    store_sync.add_argument("--feature-file", type=Path, help="Saved Module 3/4 FeatureRun JSON")
    store_sync.add_argument("--target-file", type=Path, help="Saved Module 4 TargetDataset JSON")
    store_demo.add_argument("--archive", type=Path, required=True, help="Explicitly synthetic history archive")
    store_read.add_argument("--kind", choices=("raw", "features", "targets"), default="features")
    store_read.add_argument("--snapshot-id", help="Explicit run/dataset ID; omitted only for the newest feature snapshot")
    store_read.add_argument("--output-file", type=Path, help="Optional JSON export; never overwrites an existing file")
    analyze = commands.add_parser("analyze", help="Inspect a complete dataset and score the purged daily baseline")
    analyze_demo = commands.add_parser("analyze-demo", help="Run a labelled artificial two-week EDA/baseline demonstration")
    for command in (analyze, analyze_demo):
        command.add_argument("--env-file", default=".env")
        command.add_argument("--mode", choices=("live", "fixtures"), default="live")
        command.add_argument("--validation-fraction", type=float, default=.2)
        command.add_argument("--validation-start", help="Optional aware ISO validation origin hour")
        command.add_argument("--output-dir", type=Path, help="Analysis root (default: data_dir/analysis)")
        command.add_argument("--json", action="store_true")
    source = analyze.add_mutually_exclusive_group()
    source.add_argument("--dataset-id", help="Complete feature-store TargetDataset ID")
    source.add_argument("--target-file", type=Path, help="Saved TargetDataset JSON; requires --feature-file")
    analyze.add_argument("--feature-file", type=Path, help="Saved linked FeatureRun JSON")
    analyze.add_argument("--backend", choices=("hopsworks", "local"), default="hopsworks")
    analyze.add_argument("--database", type=Path, help="Local verification database")
    train = commands.add_parser("train-classical", help="Train random forests from a complete stored dataset or linked files")
    train_demo = commands.add_parser("train-classical-demo", help="Verify classical training on labelled artificial data")
    for command in (train, train_demo):
        command.add_argument("--env-file", default=".env")
        command.add_argument("--mode", choices=("live", "fixtures"), default="live")
        command.add_argument("--validation-fraction", type=float, default=.2)
        command.add_argument("--validation-start", help="Optional aware ISO validation origin hour")
        command.add_argument("--n-estimators", type=int, default=64)
        command.add_argument("--max-depth", type=int, default=8)
        command.add_argument("--min-samples-leaf", type=int, default=2)
        command.add_argument("--random-state", type=int, default=42)
        command.add_argument("--min-training-rows", type=int, default=48)
        command.add_argument("--output-dir", type=Path, help="Model artifact root (default: artifact_dir/classical)")
        command.add_argument("--json", action="store_true")
    source = train.add_mutually_exclusive_group()
    source.add_argument("--dataset-id", help="Complete feature-store TargetDataset ID")
    source.add_argument("--target-file", type=Path, help="Saved TargetDataset JSON; requires --feature-file")
    train.add_argument("--feature-file", type=Path, help="Saved linked FeatureRun JSON with full rolling context")
    train.add_argument("--backend", choices=("hopsworks", "local"), default="hopsworks")
    train.add_argument("--database", type=Path, help="Local verification database")
    statistical = commands.add_parser("train-statistical", help="Fit SARIMAX with causal rolling-origin validation")
    statistical_demo = commands.add_parser("train-statistical-demo", help="Verify SARIMAX on labelled artificial hourly data")
    for command in (statistical, statistical_demo):
        command.add_argument("--env-file", default=".env")
        command.add_argument("--mode", choices=("live", "fixtures"), default="live")
        command.add_argument("--validation-fraction", type=float, default=.2)
        command.add_argument("--validation-start", help="Optional aware ISO validation origin hour")
        command.add_argument("--order", type=int, nargs=3, default=(1, 0, 0), metavar=("P", "D", "Q"))
        command.add_argument("--seasonal-order", type=int, nargs=4, default=(1, 0, 0, 24), metavar=("P", "D", "Q", "HOURS"))
        command.add_argument("--trend", choices=("n", "c", "t", "ct"), default="c")
        command.add_argument("--maxiter", type=int, default=100)
        command.add_argument("--min-training-rows", type=int, default=72)
        command.add_argument("--output-dir", type=Path, help="Artifact root (default: artifact_dir/statistical)")
        command.add_argument("--json", action="store_true")
    source = statistical.add_mutually_exclusive_group()
    source.add_argument("--dataset-id", help="Complete feature-store TargetDataset ID")
    source.add_argument("--target-file", type=Path, help="Saved TargetDataset JSON; requires --feature-file")
    statistical.add_argument("--feature-file", type=Path, help="Saved linked full-context FeatureRun JSON")
    statistical.add_argument("--backend", choices=("hopsworks", "local"), default="hopsworks")
    statistical.add_argument("--database", type=Path, help="Local verification database")
    lstm = commands.add_parser("train-lstm", help="Fit CPU LSTMs from exact causal hourly sequences")
    lstm_demo = commands.add_parser("train-lstm-demo", help="Verify LSTM fitting on labelled artificial observations")
    models = commands.add_parser("train-models", help="Train three model families and select registered champions")
    models_demo = commands.add_parser("train-demo", help="Verify three-family training and registry promotion on artificial data")
    for command in (lstm, lstm_demo, models, models_demo):
        command.add_argument("--env-file", default=".env")
        command.add_argument("--mode", choices=("live", "fixtures"), default="live")
        command.add_argument("--validation-fraction", type=float, default=.2)
        command.add_argument("--validation-start", help="Optional aware ISO validation origin hour")
        command.add_argument("--lookback-hours", type=int, default=24)
        command.add_argument("--hidden-size", type=int, default=32)
        command.add_argument("--num-layers", type=int, default=1)
        command.add_argument("--epochs", type=int, default=40)
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--learning-rate", type=float, default=.001)
        command.add_argument("--gradient-clip", type=float, default=1.0)
        command.add_argument("--random-state", type=int, default=42)
        command.add_argument("--min-training-rows", type=int, default=48, help="Minimum complete LSTM training sequences")
        command.add_argument("--output-dir", type=Path, help="Artifact root (default: artifact_dir/lstm or artifact_dir)")
        command.add_argument("--json", action="store_true")
    for command in (lstm, models):
        source = command.add_mutually_exclusive_group()
        source.add_argument("--dataset-id", help="Complete feature-store TargetDataset ID")
        source.add_argument("--target-file", type=Path, help="Saved TargetDataset JSON; requires --feature-file")
        command.add_argument("--feature-file", type=Path, help="Saved linked FeatureRun JSON with complete hourly history")
        command.add_argument("--backend", choices=("hopsworks", "local"), default="hopsworks", help="Feature-store source backend")
        command.add_argument("--database", type=Path, help="Local feature-store verification database")
    for command in (models, models_demo):
        command.add_argument("--n-estimators", type=int, default=64)
        command.add_argument("--max-depth", type=int, default=8)
        command.add_argument("--min-samples-leaf", type=int, default=2)
        command.add_argument("--classical-min-training-rows", type=int, default=48)
        command.add_argument("--order", type=int, nargs=3, default=(1, 0, 0), metavar=("P", "D", "Q"))
        command.add_argument("--seasonal-order", type=int, nargs=4, default=(1, 0, 0, 24), metavar=("P", "D", "Q", "HOURS"))
        command.add_argument("--trend", choices=("n", "c", "t", "ct"), default="c")
        command.add_argument("--maxiter", type=int, default=100)
        command.add_argument("--statistical-min-training-rows", type=int, default=72)
        command.add_argument("--registry-backend", choices=("local", "hopsworks"), default="local" if command is models_demo else "hopsworks")
        command.add_argument("--registry-database", type=Path, help="Local registry SQLite file")
        command.add_argument("--min-pairs", type=int, default=24, help="Minimum fixed baseline-eligible validation cohort per output")
        command.add_argument("--serialized-writes", action="store_true", help="Assert externally enforced single-writer coordination for Hopsworks")
    args = parser.parse_args(argv)

    try:
        settings = Settings(_env_file=args.env_file)
    except ValidationError as exc:
        # Avoid printing input_value, which could contain credentials.
        errors = [f"{'.'.join(map(str, item['loc'])) or 'settings'}: {item['msg']}" for item in exc.errors()]
        if args.json:
            print(json.dumps({"configuration_valid": False, "errors": errors}))
        else:
            print("Configuration invalid:\n" + "\n".join(errors), file=sys.stderr)
        return 2

    if args.command in {"train-lstm", "train-lstm-demo", "train-models", "train-demo"}:
        from agentweather.registry.backend import RegistryError
        from agentweather.registry.pipeline import run_models_command
        from agentweather.storage.schema import StorageError
        from agentweather.training.lstm_pipeline import run_lstm_command
        from agentweather.training.models import TrainingError

        try:
            result = (run_models_command(args, settings) if args.command in {"train-models", "train-demo"}
                      else run_lstm_command(args, settings))
        except (TrainingError, RegistryError, StorageError) as exc:
            print(json.dumps({"status": "failed", "error_code": exc.code, "error": exc.message}) if args.json
                  else f"Training failed ({exc.code}): {exc.message}")
            return 1 if exc.code in {"missing_credentials", "missing_dependency", "missing_statistical_dependency",
                                    "missing_lstm_dependency", "lstm_dependency_failure",
                                    "dependency_failure", "connection_failed", "registry_connection_failed", "registry_write_failed",
                                    "registry_read_failed", "registry_close_failed", "registry_download_failed", "registry_export_failed",
                                    "registry_readback_mismatch", "stale_revision", "read_failed", "close_failed",
                                    "prediction_failed", "lstm_fit_failed"} else 2
        except (OSError, ValueError, ValidationError):
            error = "Training input or artifact output is invalid. Check linked snapshots, hourly history, configuration and output access."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Training {result['status']}: {result['city']} | mode={result['mode']}")
            print(f"Purged chronological split: {result['split_counts']}")
            if "champion_revision" in result:
                print(f"Champion revision: {result['champion_revision']} | changed={result['champion_changed']}")
                print(f"Selected families: {result['selected_families']}")
            else:
                print(f"Fitted sequences per output: {result['training_counts']}")
                print(f"Model: {result['model_file']}")
            print(f"Report: {result['report_file']}")
            if result["synthetic"]:
                print("Artificial demonstration; these scores do not measure real Karachi forecasting performance.")
            for warning in result.get("warnings", []):
                print(warning)
        return 1 if result["status"] == "partial" else 0

    if args.command in {"train-statistical", "train-statistical-demo"}:
        from agentweather.training.models import TrainingError
        from agentweather.training.statistical_pipeline import run_statistical_command
        from agentweather.storage.schema import StorageError

        try:
            result = run_statistical_command(args, settings)
        except (TrainingError, StorageError) as exc:
            print(json.dumps({"status": "failed", "error_code": exc.code, "error": exc.message}) if args.json else f"Statistical training failed ({exc.code}): {exc.message}")
            return 1 if exc.code in {"missing_credentials", "missing_dependency", "missing_statistical_dependency", "dependency_failure",
                                    "connection_failed", "read_failed", "close_failed", "prediction_failed", "statistical_fit_failed",
                                    "statistical_filter_failed", "statistical_prediction_failed"} else 2
        except (OSError, ValueError, ValidationError):
            error = "Statistical input or artifact output is invalid. Check linked snapshots, city/mode, complete feature history, hourly split and output access."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Statistical training {result['status']}: {result['city']} | mode={result['mode']} | rows={result['row_count']}")
            print(f"Purged chronological split: {result['split_counts']}")
            print(f"Outputs beating baseline on common pairs: {result['readiness']['outputs_beating_baseline']}")
            print(f"Report: {result['report_file']}")
            print(f"Model: {result['model_file']}")
            for warning in result["warnings"]:
                print(warning)
        return 1 if result["status"] == "partial" else 0

    if args.command in {"train-classical", "train-classical-demo"}:
        from agentweather.training.models import TrainingError
        from agentweather.training.pipeline import run_classical_command
        from agentweather.storage.schema import StorageError

        try:
            result = run_classical_command(args, settings)
        except (TrainingError, StorageError) as exc:
            print(json.dumps({"status": "failed", "error_code": exc.code, "error": exc.message}) if args.json else f"Classical training failed ({exc.code}): {exc.message}")
            return 1 if exc.code in {"missing_credentials", "missing_dependency", "ml_dependency_missing", "dependency_failure",
                                    "connection_failed", "read_failed", "close_failed", "model_fit_failed", "prediction_failed"} else 2
        except (OSError, ValueError, ValidationError):
            error = "Classical input or artifact output is invalid. Check snapshot paths, city/mode, complete feature context, validation window and output access."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Classical training {result['status']}: {result['city']} | mode={result['mode']} | rows={result['row_count']}")
            print(f"Purged chronological split: {result['split_counts']}")
            print(f"Training labels per output: {result['training_counts']}")
            print(f"Matched outputs beating baseline: {result['readiness']['outputs_beating_baseline']}")
            print(f"Report: {result['report_file']}")
            print(f"Model: {result['model_file']}")
            for warning in result["warnings"]:
                print(warning)
        return 1 if result["status"] == "partial" else 0

    if args.command in {"analyze", "analyze-demo"}:
        from agentweather.analytics.models import AnalyticsError
        from agentweather.analytics.pipeline import run_analysis_command
        from agentweather.storage.schema import StorageError

        try:
            result = run_analysis_command(args, settings)
        except (AnalyticsError, StorageError) as exc:
            print(json.dumps({"status": "failed", "error_code": exc.code, "error": exc.message}) if args.json else f"Analysis failed ({exc.code}): {exc.message}")
            return 1 if exc.code in {"missing_credentials", "missing_dependency", "dependency_failure", "connection_failed", "read_failed", "close_failed"} else 2
        except (OSError, ValueError, ValidationError):
            error = "Analysis input or artifact output is invalid. Check snapshot paths, city/mode, validation window and output-directory access."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Analysis {result['status']}: {result['city']} | mode={result['mode']} | rows={result['row_count']}")
            print(f"Purged chronological split: {result['split_counts']}")
            print(f"Report: {result['report_file']}")
            if result["synthetic"]:
                print("Artificial demonstration; these scores do not measure real forecasting performance.")
            for warning in result["warnings"]:
                print(warning)
        return 1 if result["status"] == "partial" else 0

    if args.command.startswith("store-"):
        from agentweather.storage.pipeline import run_store_command
        from agentweather.storage.schema import StorageError

        try:
            result = run_store_command(args, settings)
        except StorageError as exc:
            result = {"status": "failed", "error_code": exc.code, "error": exc.message, "backend": args.backend}
            print(json.dumps(result) if args.json else f"Storage failed ({exc.code}): {exc.message}")
            return 1 if exc.code in {"missing_credentials", "missing_dependency", "dependency_failure", "connection_failed",
                                    "schema_setup_failed", "read_failed", "write_failed", "close_failed", "invalid_remote_data"} else 2
        except (OSError, ValueError, ValidationError):
            error = "Storage input or local output is invalid. Check paths, city/mode, snapshot schemas and output-file availability."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Storage {result['status']}: {result['city']} | backend={result['backend']} | mode={result['mode']}")
            print("Snapshot round-trip verified." if result["verified"] else "Group schemas validated; row round-trip has not been tested.")
            if result["backend"] == "local":
                print("Local SQLite verification only; Hopsworks has not been contacted.")
            if result["mode"] == "fixtures":
                print("Synthetic data; exclude it from real training and evaluation.")
        return 0

    if args.command in {"backfill", "targets", "backfill-air"}:
        from agentweather.backfill.pipeline import run_backfill, targets_from_snapshots
        from agentweather.ingestion.errors import FetchError

        try:
            timestamps = {key: TypeAdapter(AwareDatetime).validate_python(value) if value else None
                          for key, value in {"as_of": getattr(args, "as_of", None),
                                             "start": args.start, "end": args.end}.items()}
            if args.command == "backfill-air":
                from agentweather.backfill.air_history import fetch_air_history
                archive = fetch_air_history(settings, start=timestamps["start"], end=timestamps["end"],
                                            output_dir=args.archive_dir or settings.data_dir / "archives",
                                            assumed_delay_seconds=args.assume_delay_seconds)
                result = run_backfill([archive], settings=settings, output_dir=args.output_dir)
                result["downloaded_archive"] = str(archive.resolve())
            elif args.command == "backfill":
                result = run_backfill(args.archive, settings=settings, output_dir=args.output_dir, **timestamps)
            else:
                dataset, target_file, feature_file = targets_from_snapshots(
                    args.input_dir or settings.data_dir / "raw" / args.mode,
                    settings=settings, mode=args.mode, output_dir=args.output_dir, **timestamps,
                )
                summary = dataset.summary()
                status = "ok" if summary["row_count"] and all(summary["label_counts"].values()) else "partial"
                result = {"status": status, **summary, "target_file": str(target_file.resolve()),
                          "feature_file": str(feature_file.resolve())}
        except FetchError as exc:
            error = {"status": "failed", "error_code": exc.code, "error": exc.message,
                     "attempt_count": len(exc.attempts)}
            print(json.dumps(error) if args.json else f"Historical download failed: {exc.message}")
            return 1
        except (ValueError, ValidationError, OverflowError):
            error = "Backfill input is invalid. Check archive provenance, units, recorded availability or an explicit delay assumption, matching city/mode and aware hourly bounds. Historical API download also requires OPENWEATHER_API_KEY and a supported date range."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        except OSError:
            error = "Backfill artifacts could not be read or saved. Check input/output paths and disk space."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Historical target run {result['status']}: {result['city']} | mode={result['mode']}")
            print(f"Origin rows: {result['row_count']}; partitions: {result['partition_counts']}")
            print(f"Saved exact 24-hour targets: {result['target_file']}")
            if result["availability_assumptions"]:
                print("Historical availability includes declared assumptions; inspect the dataset provenance.")
            if result["mode"] == "fixtures":
                print("Synthetic format demonstration; exclude it from real training and evaluation.")
        return 0 if result["status"] == "ok" else 1

    if args.command == "features":
        from agentweather.features.pipeline import build_feature_run, load_collection_runs, save_feature_run
        from agentweather.ingestion.collector import collect, credential_values
        from agentweather.ingestion.redaction import redact

        try:
            if args.fixtures is not None:
                runs = [collect(settings, fixture_dir=args.fixtures)]
            else:
                runs = load_collection_runs(args.input_dir or settings.data_dir / "raw" / args.mode, mode=args.mode)
            timestamps = {key: TypeAdapter(AwareDatetime).validate_python(value) if value else None
                          for key, value in {"as_of": args.as_of, "start": args.start, "end": args.end}.items()}
            run = build_feature_run(runs, settings=settings, **timestamps)
            output_file = save_feature_run(run, args.output_dir or settings.data_dir / "features",
                                           secrets=credential_values(settings))
        except (ValueError, ValidationError):
            error = "Feature input is invalid. Use Module 2 snapshots of one mode and aware timestamps; start/end must be UTC hour boundaries with start <= end <= as_of. Check the fixture manifest and configured grid limit."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        except OSError:
            error = "Feature files could not be read or saved. Check the input/output paths and available disk space."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        summary = run.summary()
        status = "empty" if not run.rows else "ok" if summary["all_metrics_have_some_coverage"] else "partial"
        result = redact({"status": status, **summary, "output_file": str(output_file.resolve())}, credential_values(settings))
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Feature run {status}: {run.city} | mode={run.mode} | {len(run.rows)} hourly rows")
            print(f"Saved features, observed values and provenance: {output_file.resolve()}")
            missing = [metric for metric, count in summary["missing_input_counts"].items() if count == len(run.rows)]
            if missing:
                print("No eligible inputs for: " + ", ".join(missing))
            if run.mode == "fixtures":
                print("Synthetic replay only; exclude these rows from real training and evaluation.")
        return 0 if status == "ok" else 1

    if args.command == "collect":
        from agentweather.ingestion.collector import collect, credential_values
        from agentweather.ingestion.redaction import redact
        from agentweather.ingestion.storage import save_run

        try:
            run = collect(settings, fixture_dir=args.fixtures)
            output_file = save_run(run, args.output_dir or settings.data_dir / "raw",
                                   secrets=credential_values(settings))
        except ValueError:
            error = "Invalid fixture manifest. It must label synthetic_test_fixtures and specify an aware received_at."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        except OSError:
            error = "Collection snapshot could not be saved. Check the output directory and available disk space."
            print(json.dumps({"status": "failed", "error": error}) if args.json else error)
            return 2
        result = redact({**run.summary(), "output_file": str(output_file.resolve())}, credential_values(settings))
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Collection {run.status}: {run.city} | mode={run.mode}")
            for record in run.records:
                detail = record.error_code or "provider response parsed"
                print(f"{record.source}: {record.status} ({detail})")
                if record.message:
                    print(f"  {record.message}")
                if record.observation:
                    for warning in record.observation.warnings:
                        print(f"  {warning}")
            print(f"Saved raw responses and audit records: {output_file.resolve()}")
            if run.mode == "fixtures":
                print("Synthetic fixture replay only; these records are not live weather or training data.")
        return 0 if run.status == "ok" else 1

    missing = {service: settings.missing_credentials(service) for service in args.services}
    result = {
        "configuration_valid": True,
        "version": __version__,
        "city": settings.city,
        "latitude": settings.latitude,
        "longitude": settings.longitude,
        "timezone": settings.timezone,
        "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
        "public_metric_groups": list(PUBLIC_METRIC_GROUPS),
        "output_fields": [metric.value for metric in METRIC_SPECS],
        "data_dir": str(settings.data_dir.resolve()),
        "artifact_dir": str(settings.artifact_dir.resolve()),
        "missing_credentials": missing,
        "external_connections_tested": False,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"AgentWeather {__version__} | configuration diagnostics")
        print(f"Configuration valid: {settings.city} ({settings.latitude}, {settings.longitude})")
        print(f"Display timezone: {settings.timezone}; stored timestamps: UTC")
        print(f"Forecast horizon: {FORECAST_HORIZON_HOURS} hours; 6 groups, 8 output fields")
        for service, names in missing.items():
            print(f"{service}: " + ("missing " + ", ".join(names) if names else "credentials configured"))
        print("Offline check only. This command does not test external connections.")
    return 1 if any(missing.values()) else 0

