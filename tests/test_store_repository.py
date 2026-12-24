"""Persisted snapshots must remain complete, isolated, reproducible and auditable."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentweather.backfill.archive import load_archive
from agentweather.backfill.targets import build_targets
from agentweather.config import Settings
from agentweather.contracts import ForecastRecord
from agentweather.features.pipeline import build_feature_run
from agentweather.ingestion.collector import collect
from agentweather.ingestion.redaction import redact
from agentweather.metrics import Metric
from agentweather.storage.ledger import (
    AgentDecision, DriftLog, EVENT_CONTRACTS, FailureLog, GraphStateSnapshot, LLMCallLog,
)
from agentweather.storage.local import LocalBackend
from agentweather.storage.repository import FeatureRepository
from agentweather.storage.schema import Column, StorageError, canonical_json, digest
from agentweather.storage.schemas import schema_for


FIXTURES = Path(__file__).parent / "fixtures"
IMPORTED_AT = datetime(2026, 11, 16, 12, tzinfo=timezone.utc)
EVENT_TIME = datetime(2026, 11, 16, 7, 5, tzinfo=timezone.utc)


class DropOnceBackend:
    """Model a successful-looking write whose final row never reaches storage."""

    def __init__(self, backend, group_name):
        self.backend, self.group_name = backend, group_name
        self.drop = True

    def ensure(self, schema):
        return self.backend.ensure(schema)

    def read(self, schema, filters):
        return self.backend.read(schema, filters)

    def write(self, schema, rows):
        if self.drop and schema.name == self.group_name:
            self.drop = False
            rows = rows[:-1]
        return self.backend.write(schema, rows)

    def close(self):
        self.backend.close()


class StoreRepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings(_env_file=None)
            cls.runs = load_archive(FIXTURES / "history", settings=settings, clock=lambda: IMPORTED_AT).runs
            cls.features = build_feature_run(cls.runs, settings=settings)
            cls.targets = build_targets(cls.features)

    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.settings = Settings(_env_file=None)
        self.backend = LocalBackend(self.directory / "store.sqlite")
        self.addCleanup(self.backend.close)
        self.repo = FeatureRepository(self.backend, settings=self.settings, mode="fixtures")

    def small_features(self, **updates):
        return self.features.model_copy(deep=True, update={"rows": self.features.rows[:2], **updates})

    def assert_storage_error(self, codes, operation, *args, **kwargs):
        with self.assertRaises(StorageError) as caught:
            operation(*args, **kwargs)
        self.assertIn(caught.exception.code, {codes} if isinstance(codes, str) else set(codes))

    def stored_rows(self, kind):
        return self.backend.read(self.repo.schemas[kind], {})

    def mutate_first_row(self, kind, change, *, rehash=False):
        schema = self.repo.schemas[kind]
        key, text = self.backend.connection.execute(
            "SELECT row_key,document FROM records WHERE name=? AND version=? ORDER BY row_key LIMIT 1",
            (schema.name, schema.version),
        ).fetchone()
        row = json.loads(text)
        change(row)
        if rehash:
            row["content_hash"] = digest({name: value for name, value in row.items() if name != "content_hash"})
        new_key = canonical_json([row[name] for name in schema.primary_key])
        with self.backend.connection:
            self.backend.connection.execute(
                "UPDATE records SET row_key=?,document=? WHERE name=? AND version=? AND row_key=?",
                (new_key, canonical_json(row), schema.name, schema.version, key),
            )

    def decision(self, **updates):
        return AgentDecision(event_id="decision-1", run_id="run-1", city="Karachi", occurred_at=EVENT_TIME,
                             agent="forecast", action="use_champion", reason="validation improved", **updates)

    def llm_call(self):
        return LLMCallLog(call_id="call-1", run_id="run-1", city="Karachi", occurred_at=EVENT_TIME,
                          agent="report", provider="groq", model="test-model", prompt="Weather report:\n",
                          response="Karachi is warm.\n", latency_ms=12.5, status="success")

    def graph_state(self, revision=0, **updates):
        values = {"state_id": f"state-{revision}", "graph_id": "weather", "run_id": f"run-{revision}",
                  "city": "Karachi", "occurred_at": EVENT_TIME + timedelta(minutes=revision),
                  "revision": revision, "parent_state_id": f"state-{revision - 1}" if revision else None,
                  "state": {"latest_run": f"run-{revision}"}, **updates}
        return GraphStateSnapshot(**values)

    def test_full_history_roundtrip_preserves_truth_nulls_and_forecasting_rows(self):
        raw = self.repo.put_raw_runs(self.runs)
        self.assertEqual(raw["rows"]["created"], 72)
        self.assertEqual([self.repo.get_raw_run(run.run_id) for run in self.runs], self.runs)
        self.repo.put_feature_run(self.features)
        self.repo.put_target_dataset(self.targets)
        self.assertEqual(self.repo.get_feature_run(self.features.run_id), self.features)
        restored = self.repo.get_target_dataset(self.targets.dataset_id)
        self.assertEqual(restored, self.targets)
        self.assertEqual(len(restored.rows[0].features), 446)
        self.assertEqual(restored.summary()["partition_counts"], {
            "labelled": 48, "partial": 0, "unlabelled": 0, "forecast_only": 24,
        })
        zero = next(row for row in restored.rows[:48] if row.targets[Metric.PRECIPITATION] == 0)
        self.assertEqual(zero.targets[Metric.RAIN_PROBABILITY], 0)
        self.assertTrue(all(value is None for row in restored.rows[-24:] for value in row.targets.values()))
        self.assertTrue(any(row["target_precipitation_mm"] == 0 for row in self.stored_rows("hourly_targets")))
        self.assertTrue(any(row["target_precipitation_mm"] is None for row in self.stored_rows("hourly_targets")))

    def test_multiple_provider_records_keep_original_collection_order(self):
        run = collect(self.settings, fixture_dir=FIXTURES)
        run = run.model_copy(update={"records": list(reversed(run.records))})
        self.repo.put_raw_run(run)
        restored = self.repo.get_raw_run(run.run_id)
        self.assertEqual(restored, run)
        self.assertEqual([record.source for record in restored.records], [record.source for record in run.records])
        self.assertEqual(len(restored.records), 3)

    def test_identical_snapshot_retries_reuse_rows_and_manifests(self):
        features = self.small_features()
        targets = build_targets(features)
        self.repo.put_raw_runs(self.runs[:2])
        self.repo.put_feature_run(features)
        self.repo.put_target_dataset(targets)
        for result, count in ((self.repo.put_raw_runs(self.runs[:2]), 2),
                              (self.repo.put_feature_run(features), 2),
                              (self.repo.put_target_dataset(targets), 2)):
            self.assertEqual(result["rows"], {"created": 0, "reused": count})
            self.assertEqual(result["manifest"]["created"], 0)
            self.assertGreater(result["manifest"]["reused"], 0)

    def test_snapshot_revisions_coexist_with_separate_cutoffs_and_lineage(self):
        original = self.small_features()
        revised = original.model_copy(update={"run_id": "feature-revision-2", "as_of": original.as_of + timedelta(seconds=1)})
        for features in (original, revised):
            self.repo.put_feature_run(features)
            self.repo.put_target_dataset(build_targets(features))
        self.assertEqual(self.repo.get_feature_run(original.run_id), original)
        self.assertEqual(self.repo.get_feature_run(revised.run_id), revised)
        self.assertEqual(self.repo.latest_feature_run(), revised)
        self.assertEqual(len(self.stored_rows("feature_runs")), 2)
        self.assertEqual(len(self.stored_rows("target_datasets")), 2)

    def test_live_and_fixture_groups_are_isolated_and_snapshots_cannot_cross(self):
        live = FeatureRepository(self.backend, settings=self.settings, mode="live")
        self.repo.put_raw_run(self.runs[0])
        self.repo.put_feature_run(self.small_features())
        self.assertNotEqual(live.schemas["hourly_features"].name, self.repo.schemas["hourly_features"].name)
        self.assert_storage_error("scope_mismatch", live.put_raw_run, self.runs[0])
        self.assert_storage_error("scope_mismatch", live.put_feature_run, self.small_features())
        self.assert_storage_error("snapshot_not_found", live.latest_feature_run)
        self.repo.put_events("decisions", [self.decision()])
        self.assertEqual(live.get_events("decisions"), [])

    def test_city_primary_keys_and_queries_keep_ledger_cities_separate(self):
        lahore_settings = Settings(_env_file=None, city="Lahore", latitude=31.52, longitude=74.35)
        lahore = FeatureRepository(self.backend, settings=lahore_settings, mode="fixtures")
        self.repo.put_events("decisions", [self.decision()])
        self.assertEqual(lahore.get_events("decisions"), [])
        decision = self.decision().model_copy(update={"city": "Lahore"})
        lahore.put_events("decisions", [decision])
        self.assertEqual(lahore.get_events("decisions"), [decision])
        self.assertEqual(self.repo.get_events("decisions"), [self.decision()])
        self.assert_storage_error("scope_mismatch", lahore.put_raw_run, self.runs[0])

    def test_incompatible_existing_schema_is_rejected_without_replacement(self):
        schema = schema_for("decisions", settings=self.settings, mode="fixtures")
        self.backend.ensure(schema)
        altered = replace(schema, columns=tuple(Column(column.name, "bigint", column.nullable)
                                                if column.name == "city" else column for column in schema.columns))
        self.assert_storage_error("schema_mismatch", self.backend.ensure, altered)
        self.backend.ensure(schema)
        self.backend.ensure(replace(schema, version=schema.version + 1))

    def test_raw_nested_source_city_and_receipt_identity_are_checked_before_writes(self):
        source = self.runs[0]
        for updates in ({"source": "openweather_air"}, {"city": "Lahore"},
                        {"received_at": source.records[0].received_at + timedelta(seconds=1)}):
            run = source.model_copy(deep=True)
            record = run.records[0]
            observation = record.observation.model_copy(update=updates)
            bad = run.model_copy(update={"records": [record.model_copy(update={"observation": observation})]})
            with self.subTest(updates=updates):
                self.assert_storage_error("invalid_snapshot", self.repo.put_raw_run, bad)
        self.assertEqual(self.stored_rows("raw_events"), [])
        self.assertEqual(self.stored_rows("raw_runs"), [])

    def test_future_feature_receipts_and_numeric_schema_changes_are_rejected(self):
        features = self.small_features()
        row = features.rows[1].model_copy(deep=True)
        metric = next(metric for metric, value in row.feature_values.items() if value is not None)
        row.quality[metric] = row.quality[metric].model_copy(update={"received_at": row.hour + timedelta(seconds=1)})
        future = features.model_copy(update={"rows": [features.rows[0], row]})
        self.assert_storage_error("invalid_snapshot", self.repo.put_feature_run, future)
        row = features.rows[0].model_copy(deep=True)
        row.features.pop(next(iter(row.features)))
        drifted = features.model_copy(update={"rows": [row, features.rows[1]]})
        self.assert_storage_error("schema_mismatch", self.repo.put_feature_run, drifted)
        self.assertEqual(self.stored_rows("hourly_features"), [])
        self.assertEqual(self.stored_rows("feature_runs"), [])

    def test_target_truth_horizon_and_lineage_are_validated_before_writes(self):
        self.repo.put_feature_run(self.features)
        dataset = self.targets
        bad_label = dataset.rows[0].model_copy(deep=True)
        bad_label.targets[Metric.TEMPERATURE] += 1
        bad_horizon = dataset.rows[0].model_copy(update={"valid_at": dataset.rows[0].valid_at + timedelta(hours=1)})
        for row in (bad_label, bad_horizon):
            invalid = dataset.model_copy(update={"rows": [row, *dataset.rows[1:]]})
            self.assert_storage_error("invalid_snapshot", self.repo.put_target_dataset, invalid)
        self.assert_storage_error("lineage_mismatch", self.repo.put_target_dataset,
                                  dataset.model_copy(update={"as_of": dataset.as_of + timedelta(seconds=1)}))
        self.assert_storage_error("snapshot_not_found", self.repo.put_target_dataset,
                                  dataset.model_copy(update={"feature_run_id": "missing-feature-snapshot"}))
        self.assertEqual(self.stored_rows("hourly_targets"), [])
        self.assertEqual(self.stored_rows("target_datasets"), [])

    def test_existing_feature_identity_rejects_new_content_and_remains_readable(self):
        features = self.small_features()
        self.repo.put_feature_run(features)
        changed = features.model_copy(deep=True)
        changed.rows[0].features["hour"] += 1
        before = self.stored_rows("hourly_features")
        self.assert_storage_error("content_conflict", self.repo.put_feature_run, changed)
        self.assertEqual(self.stored_rows("hourly_features"), before)
        self.assertEqual(self.repo.get_feature_run(features.run_id), features)

    def test_existing_raw_run_identity_rejects_changed_record_without_orphans(self):
        source = self.runs[0]
        self.repo.put_raw_run(source)
        changed = source.model_copy(deep=True)
        changed.records[0].observation.measurements[Metric.TEMPERATURE] += 1
        before = self.stored_rows("raw_events")
        self.assert_storage_error("content_conflict", self.repo.put_raw_run, changed)
        self.assertEqual(self.stored_rows("raw_events"), before)
        self.assertEqual(self.repo.get_raw_run(source.run_id), source)

    def test_missing_committed_child_row_prevents_reconstruction(self):
        features = self.small_features()
        self.repo.put_feature_run(features)
        schema = self.repo.schemas["hourly_features"]
        with self.backend.connection:
            self.backend.connection.execute(
                "DELETE FROM records WHERE rowid=(SELECT rowid FROM records WHERE name=? AND version=? LIMIT 1)",
                (schema.name, schema.version),
            )
        self.assert_storage_error("incomplete_snapshot", self.repo.get_feature_run, features.run_id)

    def test_corrupt_json_and_stale_row_hash_are_rejected_on_read(self):
        self.repo.put_events("decisions", [self.decision()])
        self.mutate_first_row("decisions", lambda row: row.update(agent="modified"))
        self.assert_storage_error("readback_mismatch", self.repo.get_events, "decisions")
        schema = self.repo.schemas["decisions"]
        with self.backend.connection:
            self.backend.connection.execute("UPDATE records SET document=? WHERE name=? AND version=?",
                                            ("{invalid-json", schema.name, schema.version))
        self.assert_storage_error({"invalid_row", "invalid_snapshot", "readback_mismatch"}, self.repo.get_events, "decisions")

    def test_rehashed_query_column_cannot_override_original_ledger_payload(self):
        self.repo.put_events("llm_calls", [self.llm_call()])
        self.mutate_first_row("llm_calls", lambda row: row.update(latency_ms=99.0), rehash=True)
        self.assert_storage_error("invalid_snapshot", self.repo.get_events, "llm_calls")

    def test_incomplete_writes_hide_manifests_and_retry_completes_each_snapshot_type(self):
        features = self.small_features()
        targets = build_targets(features)
        for kind, header_kind in (("raw_events", "raw_runs"), ("hourly_features", "feature_runs"),
                                  ("hourly_targets", "target_datasets")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                backend = LocalBackend(Path(directory) / "store.sqlite")
                try:
                    name = schema_for(kind, settings=self.settings, mode="fixtures").name
                    faulty = FeatureRepository(DropOnceBackend(backend, name), settings=self.settings, mode="fixtures")
                    if kind == "raw_events":
                        put, value = faulty.put_raw_runs, self.runs[:2]
                        get, identity = faulty.get_raw_run, self.runs[0].run_id
                    elif kind == "hourly_features":
                        put, value = faulty.put_feature_run, features
                        get, identity = faulty.get_feature_run, features.run_id
                    else:
                        faulty.put_feature_run(features)
                        put, value = faulty.put_target_dataset, targets
                        get, identity = faulty.get_target_dataset, targets.dataset_id
                    self.assert_storage_error("readback_mismatch", put, value)
                    self.assertEqual(backend.read(faulty.schemas[header_kind], {}), [])
                    self.assert_storage_error("snapshot_not_found", get, identity)
                    put(value)
                    self.assertEqual(get(identity), self.runs[0] if kind == "raw_events" else value)
                finally:
                    backend.close()

    def test_all_six_ledger_tables_roundtrip_and_redact_all_service_secrets(self):
        secrets = ("weather-secret-123", "air-secret-456", "hops-secret-789", "groq-secret-012")
        settings = Settings(_env_file=None, openweather_api_key=secrets[0], aqicn_api_token=secrets[1],
                            hopsworks_api_key=secrets[2], groq_api_key=secrets[3])
        repo = FeatureRepository(self.backend, settings=settings, mode="fixtures")
        text = " ".join(secrets)
        common = {"run_id": "run-1", "city": "Karachi", "occurred_at": EVENT_TIME}
        events = {
            "forecasts": ForecastRecord(run_id="run-1", city="Karachi", issued_at=EVENT_TIME,
                                         feature_timestamp=EVENT_TIME.replace(minute=0),
                                         valid_at=EVENT_TIME.replace(minute=0) + timedelta(hours=24),
                                         metric="temperature_c", value=31.5, model_name=text, model_version="1"),
            "decisions": AgentDecision(**common, event_id="decision-1", agent="forecast", action="use_champion",
                                       reason=text, details={"tokens": list(secrets)}),
            "llm_calls": LLMCallLog(**common, call_id="call-1", agent="report", provider="groq", model="test-model",
                                   prompt=text, response=text, latency_ms=12.5, status="success"),
            "failures": FailureLog(**common, event_id="failure-1", component="llm", error_code="timeout",
                                   message=text, details={"tokens": list(secrets)}),
            "drift_events": DriftLog(**common, event_id="drift-1", metric="temperature_c", drift_type="data",
                                     score=0.3, threshold=0.2, action=text, sample_count=24),
            "graph_states": GraphStateSnapshot(**common, state_id="state-0", graph_id="weather", revision=0,
                                               state={"tokens": list(secrets)}),
        }
        for kind, event in events.items():
            with self.subTest(kind=kind):
                self.assertEqual(repo.put_events(kind, [event]), {"created": 1, "reused": 0})
                expected = EVENT_CONTRACTS[kind].model_validate(redact(event.model_dump(mode="json"), secrets))
                self.assertEqual(repo.get_events(kind), [expected])
                self.assertEqual(repo.put_events(kind, [event]), {"created": 0, "reused": 1})
        stored_text = "".join(row[0] for row in self.backend.connection.execute("SELECT document FROM records"))
        for secret in secrets:
            self.assertNotIn(secret, stored_text)

    def test_invalid_copied_ledger_contract_is_revalidated_before_write(self):
        invalid = self.llm_call().model_copy(update={"response": None})
        self.assert_storage_error("invalid_snapshot", self.repo.put_events, "llm_calls", [invalid])
        self.assertEqual(self.stored_rows("llm_calls"), [])

    def test_graph_states_require_persisted_parents_and_reject_competing_revisions(self):
        self.assert_storage_error("lineage_mismatch", self.repo.put_events, "graph_states", [self.graph_state(1)])
        first, second = self.graph_state(), self.graph_state(1)
        self.repo.put_events("graph_states", [first])
        self.repo.put_events("graph_states", [second])
        self.assertEqual(self.repo.latest_graph_state("weather"), second)
        alternate = self.graph_state(1, state_id="alternate-state")
        self.assert_storage_error("content_conflict", self.repo.put_events, "graph_states", [alternate])
        self.assert_storage_error("lineage_mismatch", self.repo.put_events, "graph_states",
                                  [self.graph_state(2, parent_state_id="state-0")])
        self.assertEqual(self.repo.latest_graph_state("weather"), second)

    def test_graph_latest_rejects_a_rehashed_broken_parent_chain(self):
        self.repo.put_events("graph_states", [self.graph_state()])
        self.repo.put_events("graph_states", [self.graph_state(1)])
        schema = self.repo.schemas["graph_states"]
        key, text = self.backend.connection.execute(
            "SELECT row_key,document FROM records WHERE name=? AND json_extract(document,'$.revision')=1",
            (schema.name,),
        ).fetchone()
        row = json.loads(text)
        payload = json.loads(row["payload_json"])
        payload["parent_state_id"] = "missing-parent"
        row.update(parent_state_id="missing-parent", payload_json=canonical_json(payload))
        row["content_hash"] = digest({name: value for name, value in row.items() if name != "content_hash"})
        with self.backend.connection:
            self.backend.connection.execute("UPDATE records SET row_key=?,document=? WHERE name=? AND row_key=?",
                                            (canonical_json([row[name] for name in schema.primary_key]),
                                             canonical_json(row), schema.name, key))
        self.assert_storage_error("lineage_mismatch", self.repo.latest_graph_state, "weather")

    def test_latest_feature_cutoffs_include_microseconds_and_equal_cutoffs_need_an_id(self):
        earlier = self.small_features(run_id="earlier", as_of=self.features.as_of.replace(microsecond=0))
        later = earlier.model_copy(update={"run_id": "later", "as_of": earlier.as_of + timedelta(microseconds=1)})
        self.repo.put_feature_run(later)
        self.repo.put_feature_run(earlier)
        self.assertEqual(self.repo.latest_feature_run(), later)
        ambiguous = later.model_copy(update={"run_id": "same-cutoff"})
        self.repo.put_feature_run(ambiguous)
        self.assert_storage_error("ambiguous_snapshot", self.repo.latest_feature_run)
        self.assertEqual(self.repo.get_feature_run(later.run_id), later)


if __name__ == "__main__":
    unittest.main()
