"""Immutable rows, complete snapshot manifests and verified reconstruction."""

from datetime import datetime
import json

from pydantic import ValidationError

from agentweather.backfill.models import TargetDataset
from agentweather.backfill.targets import build_targets
from agentweather.config import Settings
from agentweather.features.models import FeatureRun
from agentweather.ingestion.models import CollectionRun
from agentweather.ingestion.redaction import redact
from agentweather.metrics import Metric
from agentweather.storage.ledger import EVENT_CONTRACTS
from agentweather.storage.schema import Backend, StorageError, canonical_json, digest, normalize_row
from agentweather.storage.schemas import SPECS, feature_names, schema_for


class FeatureRepository:
    """A manifest becomes visible only after all of its rows verify on readback.

    Hopsworks tables have no cross-table transaction. Retrying an interrupted
    import reuses matching rows; readers only reconstruct committed manifests.
    Content revisions prevent a concurrent writer from overwriting an old row.
    """

    def __init__(self, backend: Backend, *, settings: Settings, mode: str):
        self.backend, self.settings, self.mode = backend, settings, mode
        self.schemas = {kind: schema_for(kind, settings=settings, mode=mode) for kind in SPECS}
        self.secrets = tuple(value.get_secret_value() for value in
                             (settings.openweather_api_key, settings.aqicn_api_token,
                              settings.hopsworks_api_key, settings.groq_api_key) if value is not None)

    def initialize(self) -> dict:
        for schema in self.schemas.values():
            self.backend.ensure(schema)
        return {"group_count": len(self.schemas), "groups": [schema.document() for schema in self.schemas.values()]}

    def _scope(self, item):
        if item.city != self.settings.city or getattr(item, "mode", self.mode) != self.mode:
            raise StorageError("scope_mismatch", "Snapshot city or mode differs from the selected repository.")

    @staticmethod
    def _contract(model, item):
        try:
            # Pydantic instances can have unchecked model_copy updates.
            return model.model_validate(item.model_dump(mode="json") if isinstance(item, model) else item)
        except (ValidationError, TypeError, ValueError):
            raise StorageError("invalid_snapshot", "Data does not satisfy its validated persistence contract.") from None

    def _row(self, kind: str, document: dict, **columns) -> dict:
        document = redact(document, self.secrets)
        row = redact({"city": self.settings.city, "mode": self.mode,
                      "payload_json": canonical_json(document), **columns}, self.secrets)
        schema = self.schemas[kind]
        row = normalize_row(schema, {**row, "content_hash": "0" * 64})
        row["content_hash"] = digest({name: value for name, value in row.items() if name != "content_hash"})
        return row

    def _check_row(self, kind: str, row: dict) -> dict:
        row = normalize_row(self.schemas[kind], row)
        if row["city"] != self.settings.city or row["mode"] != self.mode:
            raise StorageError("scope_mismatch", "Readback returned data from another city or mode.")
        if row["content_hash"] != digest({name: value for name, value in row.items() if name != "content_hash"}):
            raise StorageError("readback_mismatch", "Stored content does not match its revision hash.")
        return row

    def _read(self, kind: str, **filters) -> list[dict]:
        schema = self.schemas[kind]
        if filters.get("city", self.settings.city) != self.settings.city or filters.get("mode", self.mode) != self.mode:
            raise StorageError("scope_mismatch", "Read filters must match the repository city and mode.")
        self.backend.ensure(schema)
        predicates = {"city": self.settings.city, "mode": self.mode, **filters}
        rows = [self._check_row(kind, row) for row in self.backend.read(schema, predicates)]
        if any(any(row[name] != value for name, value in predicates.items()) for row in rows):
            raise StorageError("readback_mismatch", "Storage returned rows outside the requested identity filters.")
        return rows

    def _put(self, kind: str, rows: list[dict], *, check_only: bool = False) -> dict:
        schema = self.schemas[kind]
        self.backend.ensure(schema)
        keys = tuple(name for name in schema.primary_key if name != "content_hash")
        unique = {}
        for row in rows:
            row = self._check_row(kind, row)
            key = tuple(row[name] for name in keys)
            if key in unique and unique[key] != row:
                raise StorageError("content_conflict", "This batch contains conflicting values for one storage key.")
            unique[key] = row
        missing, reused = [], 0
        if not unique:
            return {"created": 0, "reused": 0}
        common_filters = {name: next(iter(values)) for name in keys if name != "city"
                          if len(values := {row[name] for row in unique.values()}) == 1}
        def indexed_read():
            indexed = {}
            for row in self._read(kind, **common_filters):
                indexed.setdefault(tuple(row[name] for name in keys), []).append(row)
            return indexed
        # Preflight the complete batch before any writes. Revision keys protect
        # against overwrites if another writer races after this read.
        stored = indexed_read()
        for key, row in unique.items():
            existing = stored.get(key, [])
            if existing:
                if len(existing) != 1 or existing[0] != row:
                    raise StorageError("content_conflict", "Existing storage identity has different content; no overwrite was requested.")
                reused += 1
            else:
                missing.append(row)
        if check_only:
            return {"created": len(missing), "reused": reused}
        if missing:
            self.backend.write(schema, missing)
        stored = indexed_read()
        for key, row in unique.items():
            readback = stored.get(key, [])
            if len(readback) != 1 or readback[0] != row:
                raise StorageError("readback_mismatch", "An inserted row is missing, duplicated or changed on offline readback. Retry the import.")
        return {"created": len(missing), "reused": reused}

    @staticmethod
    def _payload(row):
        try:
            document = json.loads(row["payload_json"])
            if not isinstance(document, dict) or canonical_json(document) != row["payload_json"]:
                raise ValueError
            return document
        except (ValueError, TypeError):
            raise StorageError("invalid_snapshot", "Stored snapshot JSON is invalid or not canonical.") from None

    def _manifest(self, kind: str, rows: list[dict], metadata: dict) -> dict:
        keys = self.schemas[kind].primary_key
        return {"metadata": metadata,
                "row_keys": sorted([{name: row[name] for name in keys} for row in rows], key=canonical_json)}

    def _committed_rows(self, header_kind: str, row_kind: str, **filters):
        headers = self._read(header_kind, **filters)
        if len(headers) != 1:
            raise StorageError("snapshot_not_found" if not headers else "content_conflict", "A unique complete snapshot was not found.")
        header = headers[0]
        manifest = self._payload(header)
        if set(manifest) != {"metadata", "row_keys"} or not isinstance(manifest["metadata"], dict) or not isinstance(manifest["row_keys"], list):
            raise StorageError("invalid_snapshot", "Snapshot manifest has invalid metadata or row identities.")
        key_names = self.schemas[row_kind].primary_key
        if any(not isinstance(key, dict) or set(key) != set(key_names) for key in manifest["row_keys"]):
            raise StorageError("invalid_snapshot", "Snapshot manifest contains invalid row keys.")
        committed_keys = {canonical_json(key) for key in manifest["row_keys"]}
        if len(committed_keys) != len(manifest["row_keys"]):
            raise StorageError("invalid_snapshot", "Snapshot manifest contains duplicate row keys.")
        # Uncommitted orphan rows from interrupted imports cannot invalidate a
        # previously completed snapshot. Its manifest pins exact content revisions.
        rows = [row for row in self._read(row_kind, **filters)
                if canonical_json({name: row[name] for name in key_names}) in committed_keys]
        actual = sorted([{name: row[name] for name in self.schemas[row_kind].primary_key} for row in rows], key=canonical_json)
        if actual != manifest["row_keys"] or len(rows) != header["row_count"]:
            raise StorageError("incomplete_snapshot", "Snapshot rows do not match their committed manifest.")
        return header, manifest["metadata"], rows

    def _raw_rows(self, run: CollectionRun) -> list[dict]:
        self._scope(run)
        if run.finished_at < run.started_at:
            raise StorageError("invalid_snapshot", "Collection finish precedes its start.")
        for record in run.records:
            self._scope(record)
            if record.run_id != run.run_id or record.received_at > run.finished_at:
                raise StorageError("invalid_snapshot", "Collection records must match their run and receipt cutoff.")
            if record.observation is not None and (record.observation.source != record.source or record.observation.city != run.city or record.observation.received_at != record.received_at):
                raise StorageError("invalid_snapshot", "Raw observation identity differs from its source record.")
        rows = []
        for record in run.records:
            document = redact(record.model_dump(mode="json"), self.secrets)
            observation = record.observation
            measurements = {metric.value: observation.measurements.get(metric) if observation else None
                            for metric in Metric}
            rows.append(self._row("raw_events", document, run_id=run.run_id, record_id=digest(document), source=record.source,
                                  status=record.status, received_at=record.received_at,
                                  source_observed_at=observation.source_observed_at if observation else None, **measurements))
        if len({row["record_id"] for row in rows}) != len(rows):
            raise StorageError("invalid_snapshot", "A collection snapshot must not repeat an identical source record.")
        return rows

    def put_raw_runs(self, runs: list[CollectionRun]) -> dict:
        runs = [self._contract(CollectionRun, run) for run in runs]
        grouped = [(run, self._raw_rows(run)) for run in runs]
        headers = []
        for run, rows in grouped:
            metadata = redact(run.model_dump(mode="json", exclude={"records"}), self.secrets)
            metadata["record_order"] = [row["record_id"] for row in rows]
            headers.append(self._row("raw_runs", self._manifest("raw_events", rows, metadata), run_id=run.run_id,
                                     started_at=run.started_at, finished_at=run.finished_at, row_count=len(rows)))
        self._put("raw_runs", headers, check_only=True)
        stats = self._put("raw_events", [row for _, rows in grouped for row in rows])
        header_stats = self._put("raw_runs", headers)
        return {"rows": stats, "manifest": header_stats}

    def put_raw_run(self, run: CollectionRun) -> dict:
        return self.put_raw_runs([run])

    def get_raw_run(self, run_id: str) -> CollectionRun:
        header, metadata, rows = self._committed_rows("raw_runs", "raw_events", run_id=run_id)
        try:
            order = metadata.get("record_order")
            by_id = {row["record_id"]: row for row in rows}
            if not isinstance(order, list) or len(order) != len(rows) or set(order) != set(by_id):
                raise ValueError
            rows = [by_id[record_id] for record_id in order]
            run = CollectionRun.model_validate({**{key: value for key, value in metadata.items() if key != "record_order"},
                                                "records": [self._payload(row) for row in rows]})
            self._scope(run)
            expected = self._row("raw_runs", self._manifest("raw_events", rows, metadata), run_id=run.run_id,
                                 started_at=run.started_at, finished_at=run.finished_at, row_count=len(rows))
            if expected != header:
                raise ValueError
            if self._raw_rows(run) != rows:
                raise ValueError
            return run
        except (ValidationError, ValueError):
            raise StorageError("invalid_snapshot", "Raw snapshot metadata or typed fields disagree with their records.") from None

    def _validate_features(self, run: FeatureRun):
        self._scope(run)
        if run.schema_version != 1 or any(set(row.features) != set(feature_names()) for row in run.rows):
            raise StorageError("schema_mismatch", "Features must use the implemented default numeric schema; create a new schema version for changes.")
        try:
            build_targets(run)
        except (ValidationError, ValueError):
            raise StorageError("invalid_snapshot", "Features contain inconsistent identities, hours or future input provenance.") from None

    def _feature_rows(self, run: FeatureRun) -> list[dict]:
        return [self._row("hourly_features", row.model_dump(mode="json"), feature_run_id=run.run_id,
                          feature_timestamp=row.hour, as_of=run.as_of, **row.features) for row in run.rows]

    def put_feature_run(self, run: FeatureRun) -> dict:
        run = self._contract(FeatureRun, run)
        self._validate_features(run)
        rows = self._feature_rows(run)
        metadata = run.model_dump(mode="json", exclude={"rows"})
        header = self._row("feature_runs", self._manifest("hourly_features", rows, metadata),
                           feature_run_id=run.run_id, as_of=run.as_of, row_count=len(rows))
        self._put("feature_runs", [header], check_only=True)
        stats = self._put("hourly_features", rows)
        header_stats = self._put("feature_runs", [header])
        self.get_feature_run(run.run_id)
        return {"rows": stats, "manifest": header_stats}

    def get_feature_run(self, run_id: str) -> FeatureRun:
        header, metadata, rows = self._committed_rows("feature_runs", "hourly_features", feature_run_id=run_id)
        try:
            run = FeatureRun.model_validate({**metadata, "rows": [self._payload(row) for row in sorted(rows, key=lambda row: row["feature_timestamp"])]})
            self._validate_features(run)
            expected = self._feature_rows(run)
            if sorted(expected, key=canonical_json) != sorted(rows, key=canonical_json):
                raise ValueError
            if header != self._row("feature_runs", self._manifest("hourly_features", expected, metadata), feature_run_id=run.run_id, as_of=run.as_of, row_count=len(expected)):
                raise ValueError
            return run
        except (ValidationError, ValueError):
            raise StorageError("invalid_snapshot", "Feature JSON, typed columns or snapshot metadata disagree.") from None

    def _validate_targets(self, dataset: TargetDataset, features: FeatureRun):
        self._scope(dataset)
        if dataset.feature_run_id != features.run_id or dataset.as_of != features.as_of:
            raise StorageError("lineage_mismatch", "Targets must reference a complete feature snapshot with the same cutoff.")
        expected = build_targets(features, as_of=dataset.as_of, rain_event_threshold_mm=dataset.rain_event_threshold_mm)
        by_hour = {row.feature_timestamp: row for row in expected.rows}
        hours = [row.feature_timestamp for row in dataset.rows]
        if hours != sorted(set(hours)) or any(by_hour.get(row.feature_timestamp) != row for row in dataset.rows):
            raise StorageError("invalid_snapshot", "Targets must agree with measured exact +24-hour labels and their input features.")

    def _target_rows(self, dataset: TargetDataset) -> list[dict]:
        return [self._row("hourly_targets", row.model_dump(mode="json"), dataset_id=dataset.dataset_id,
                          row_id=row.row_id, feature_run_id=dataset.feature_run_id,
                          feature_timestamp=row.feature_timestamp, valid_at=row.valid_at, as_of=dataset.as_of,
                          partition=row.partition, **{"target_" + metric.value: value for metric, value in row.targets.items()})
                for row in dataset.rows]

    def put_target_dataset(self, dataset: TargetDataset) -> dict:
        dataset = self._contract(TargetDataset, dataset)
        features = self.get_feature_run(dataset.feature_run_id)
        self._validate_targets(dataset, features)
        rows = self._target_rows(dataset)
        header = self._row("target_datasets", self._manifest("hourly_targets", rows, dataset.model_dump(mode="json", exclude={"rows"})),
                           dataset_id=dataset.dataset_id, feature_run_id=dataset.feature_run_id,
                           as_of=dataset.as_of, row_count=len(rows))
        self._put("target_datasets", [header], check_only=True)
        stats = self._put("hourly_targets", rows)
        header_stats = self._put("target_datasets", [header])
        self.get_target_dataset(dataset.dataset_id)
        return {"rows": stats, "manifest": header_stats}

    def get_target_dataset(self, dataset_id: str) -> TargetDataset:
        header, metadata, rows = self._committed_rows("target_datasets", "hourly_targets", dataset_id=dataset_id)
        try:
            dataset = TargetDataset.model_validate({**metadata, "rows": [self._payload(row) for row in sorted(rows, key=lambda row: row["feature_timestamp"])]})
            self._validate_targets(dataset, self.get_feature_run(dataset.feature_run_id))
            expected = self._target_rows(dataset)
            if sorted(expected, key=canonical_json) != sorted(rows, key=canonical_json):
                raise ValueError
            if header != self._row("target_datasets", self._manifest("hourly_targets", expected, metadata), dataset_id=dataset.dataset_id,
                                    feature_run_id=dataset.feature_run_id, as_of=dataset.as_of, row_count=len(rows)):
                raise ValueError
            return dataset
        except (ValidationError, ValueError):
            raise StorageError("invalid_snapshot", "Target JSON, typed columns or manifest metadata disagree.") from None

    def latest_feature_run(self) -> FeatureRun:
        manifests = self._read("feature_runs")
        if not manifests:
            raise StorageError("snapshot_not_found", "No complete feature snapshot is stored for this city and mode.")
        latest = max(datetime.fromisoformat(row["as_of"]) for row in manifests)
        candidates = [row for row in manifests if datetime.fromisoformat(row["as_of"]) == latest]
        if len(candidates) != 1:
            raise StorageError("ambiguous_snapshot", "Several complete snapshots share the newest cutoff. Select an explicit feature run ID.")
        return self.get_feature_run(candidates[0]["feature_run_id"])

    def put_events(self, kind: str, events: list) -> dict:
        if kind not in EVENT_CONTRACTS:
            raise StorageError("invalid_schema", "Select an established agent ledger contract.")
        rows = []
        for event in events:
            event = self._contract(EVENT_CONTRACTS[kind], event)
            self._scope(event)
            document = event.model_dump(mode="json")
            columns = {column.name: document[column.name] for column in self.schemas[kind].columns
                       if column.name not in {"city", "mode", "content_hash", "payload_json"}}
            if kind == "graph_states" and event.revision:
                previous = self._read(kind, graph_id=event.graph_id, state_id=event.parent_state_id)
                if len(previous) != 1 or previous[0]["revision"] != event.revision - 1:
                    raise StorageError("lineage_mismatch", "Graph state must reference the previous persisted revision.")
            rows.append(self._row(kind, document, **columns))
        return self._put(kind, rows)

    def get_events(self, kind: str, **filters) -> list:
        if kind not in EVENT_CONTRACTS:
            raise StorageError("invalid_schema", "Select an established agent ledger contract.")
        result = []
        for row in self._read(kind, **filters):
            try:
                event = EVENT_CONTRACTS[kind].model_validate(self._payload(row))
                self._scope(event)
                document = event.model_dump(mode="json")
                columns = {column.name: document[column.name] for column in self.schemas[kind].columns
                           if column.name not in {"city", "mode", "content_hash", "payload_json"}}
                if row != self._row(kind, document, **columns):
                    raise ValueError
                result.append(event)
            except (ValidationError, ValueError):
                raise StorageError("invalid_snapshot", "Ledger JSON and query columns disagree.") from None
        keys = tuple(key for key in self.schemas[kind].primary_key if key != "content_hash")
        natural = [tuple(getattr(item, key) for key in keys) for item in result]
        if len(natural) != len(set(natural)):
            raise StorageError("content_conflict", "Ledger contains conflicting revisions of one identity.")
        return result

    def latest_graph_state(self, graph_id: str):
        states = sorted(self.get_events("graph_states", graph_id=graph_id), key=lambda state: state.revision)
        if not states:
            raise StorageError("snapshot_not_found", "No shared graph state exists for this graph and city.")
        for index, state in enumerate(states):
            if state.revision != index or (index and state.parent_state_id != states[index - 1].state_id):
                raise StorageError("lineage_mismatch", "Stored graph state has a missing or conflicting parent revision.")
        return states[-1]
