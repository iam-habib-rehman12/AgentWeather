"""SDK-contract checks without importing optional SDKs or contacting Hopsworks."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agentweather.config import Settings
from agentweather.storage.hopsworks import HopsworksBackend
from agentweather.storage.schema import Column, StorageError, TableSchema, canonical_json, digest


class Predicate:
    def __init__(self, conditions):
        self.conditions = conditions

    def __and__(self, other):
        return Predicate(self.conditions + other.conditions)


class FakeFeature:
    def __init__(self, name, type):
        self.name, self.type = name, type

    def __eq__(self, value):
        return Predicate([(self.name, value)])


class FakeSeries:
    def __init__(self, values, dtype):
        self.dtype = dtype
        self.values = [float("nan") if value is None and dtype == "float64" else value for value in values]


class FakeFrame:
    def __init__(self, data, columns=None):
        self.columns = columns if columns is not None else list(data)
        self.dtypes = {name: series.dtype for name, series in data.items()} if isinstance(data, dict) else {}
        if isinstance(data, dict):
            self.rows = [{name: data[name].values[index] for name in self.columns}
                         for index in range(len(next(iter(data.values())).values))]
        else:
            self.rows = data

    def to_dict(self, *, orient):
        assert orient == "records"
        return self.rows


class FakeQuery:
    def __init__(self, group):
        self.group = group
        self.expression = None

    def filter(self, expression):
        self.expression = expression
        return self

    def read(self, **kwargs):
        self.group.read_calls.append(kwargs)
        self.group.last_expression = self.expression
        if self.group.read_error:
            print("private-test-key should never reach output")
            raise RuntimeError("private-test-key in query failure")
        rows = self.group.rows
        if self.expression:
            rows = [row for row in rows if all(row[name] == value for name, value in self.expression.conditions)]
        columns = self.group.returned_columns or [feature.name for feature in self.group.features]
        return FakeFrame(rows, columns=columns)


class FakeGroup:
    def __init__(self, store, **kwargs):
        self.store = store
        self.name, self.version = kwargs["name"], kwargs["version"]
        self.features = kwargs["features"]
        self.primary_key = kwargs["primary_key"]
        self.event_time = kwargs["event_time"]
        self.online_enabled, self.stream = kwargs["online_enabled"], kwargs["stream"]
        self.time_travel_format = kwargs["time_travel_format"]
        self.save_calls, self.insert_calls, self.read_calls = [], [], []
        self.rows = []
        self.commits = {}
        self.commit_error = False
        self.read_error = self.write_error = False
        self.returned_columns = None
        self.select_calls = 0

    def save(self, **kwargs):
        self.save_calls.append(kwargs)
        self.store.groups[(self.name, self.version)] = self

    def commit_details(self, **kwargs):
        self.last_commit_options = kwargs
        if self.commit_error:
            raise RuntimeError("private-test-key in metadata failure")
        return self.commits

    def select_all(self):
        self.select_calls += 1
        return FakeQuery(self)

    def insert(self, frame, **kwargs):
        self.insert_calls.append((frame, kwargs))
        if self.write_error:
            print("private-test-key should never reach output")
            raise RuntimeError("private-test-key in ingestion failure")
        self.rows = frame.to_dict(orient="records")
        self.commits = {"20261116070000": {"rowsInserted": len(self.rows)}}

    def __getattr__(self, name):
        for feature in self.features:
            if feature.name == name:
                return feature
        raise AttributeError(name)


class FakeStore:
    def __init__(self):
        self.groups = {}
        self.create_calls, self.get_calls = [], []

    def get_feature_group(self, **kwargs):
        self.get_calls.append(kwargs)
        return self.groups.get((kwargs["name"], kwargs["version"]))

    def create_feature_group(self, **kwargs):
        self.create_calls.append(kwargs)
        return FakeGroup(self, **kwargs)


class HopsworksBackendTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = Settings(_env_file=None, hopsworks_api_key="private-test-key", hopsworks_project="karachi")
        self.schema = TableSchema(
            name="agentweather_test_fixtures", version=1,
            columns=(Column("row_id", "string"), Column("content_hash", "string"),
                     Column("city", "string"), Column("event_at", "timestamp"),
                     Column("value", "double", nullable=True)),
            primary_key=("row_id", "content_hash"), event_time="event_at",
        )
        self.store = FakeStore()
        self.sdk = SimpleNamespace(login=Mock(return_value=SimpleNamespace(get_feature_store=lambda: self.store)), logout=Mock())
        self.pd = SimpleNamespace(Series=FakeSeries, DataFrame=FakeFrame,
                                  isna=lambda value: value is None or isinstance(value, float) and math.isnan(value))
        modules = {"hopsworks": self.sdk, "pandas": self.pd, "hsfs": SimpleNamespace(Feature=FakeFeature)}
        self.importer = patch("agentweather.storage.hopsworks.import_module", side_effect=lambda name: modules[name])
        self.import_mock = self.importer.start()
        self.addCleanup(self.importer.stop)

    def backend(self):
        return HopsworksBackend(self.settings)

    def group(self, backend):
        backend.ensure(self.schema)
        return self.store.groups[(self.schema.name, self.schema.version)]

    def row(self, **changes):
        row = {"row_id": "row-1", "content_hash": "digest-1", "city": "Karachi",
               "event_at": "2026-11-16T07:00:00+00:00", "value": None}
        row.update(changes)
        return row

    def test_missing_credentials_fail_before_dependency_import_or_login(self):
        with self.assertRaises(StorageError) as error:
            HopsworksBackend(Settings(_env_file=None))
        self.assertEqual(error.exception.code, "missing_credentials")
        self.import_mock.assert_not_called()
        self.sdk.login.assert_not_called()

    def test_missing_optional_dependency_has_safe_installation_message(self):
        self.import_mock.side_effect = ModuleNotFoundError("private-test-key")
        with self.assertRaises(StorageError) as error:
            self.backend()
        self.assertEqual(error.exception.code, "missing_dependency")
        self.assertNotIn("private-test-key", str(error.exception))
        self.sdk.login.assert_not_called()

    def test_dependency_binary_failure_is_safe(self):
        self.import_mock.side_effect = OSError("private-test-key")
        with self.assertRaises(StorageError) as error:
            self.backend()
        self.assertEqual(error.exception.code, "dependency_failure")
        self.assertNotIn("private-test-key", str(error.exception))

    def test_installed_native_dependency_import_failure_is_not_a_missing_install(self):
        self.import_mock.side_effect = ImportError("DLL load blocked by application control: private-test-key")
        with self.assertRaises(StorageError) as error:
            self.backend()
        self.assertEqual(error.exception.code, "dependency_failure")
        self.assertIn("application-control", str(error.exception))
        self.assertNotIn("private-test-key", str(error.exception))
        self.sdk.login.assert_not_called()

    def test_login_is_noninteractive_and_checks_tls_hostnames(self):
        backend = self.backend()
        self.sdk.login.assert_called_once_with(host="c.app.hopsworks.ai", project="karachi",
                                               api_key_value="private-test-key", engine="python",
                                               hostname_verification=True)
        backend.close()
        backend.close()
        self.sdk.logout.assert_called_once()

    def test_login_failure_does_not_expose_sdk_output_or_exception(self):
        def fail(**kwargs):
            print("private-test-key")
            raise RuntimeError("private-test-key")
        self.sdk.login.side_effect = fail
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output), self.assertRaises(StorageError) as error:
            self.backend()
        self.assertEqual(error.exception.code, "connection_failed")
        self.assertNotIn("private-test-key", output.getvalue() + str(error.exception))

    def test_group_creation_uses_explicit_hudi_metadata_and_reuses_it(self):
        backend = self.backend()
        group = self.group(backend)
        backend.ensure(self.schema)
        creation = self.store.create_calls[0]
        self.assertEqual(len(self.store.get_calls), 1)
        self.assertEqual(creation["time_travel_format"], "HUDI")
        self.assertFalse(creation["online_enabled"])
        self.assertFalse(creation["stream"])
        self.assertFalse(creation["statistics_config"])
        self.assertEqual(creation["primary_key"], ["row_id", "content_hash"])
        self.assertEqual({feature.name: feature.type for feature in creation["features"]},
                         {column.name: column.dtype for column in self.schema.columns})
        self.assertEqual(group.save_calls, [{"features": None, "write_options": {"wait_for_job": True}, "wait": True}])

    def test_existing_schema_and_offline_policy_conflicts_are_never_recreated(self):
        mutations = {
            "features": [FakeFeature("row_id", "double")], "primary_key": ["row_id"],
            "event_time": "other_time", "online_enabled": True, "stream": True,
            "time_travel_format": "DELTA", "name": "unexpected", "version": 2,
        }
        for field, value in mutations.items():
            with self.subTest(field=field):
                self.store.groups = {}
                self.store.create_calls = []
                group = self.group(self.backend())
                setattr(group, field, value)
                self.store.create_calls = []
                with self.assertRaises(StorageError) as error:
                    self.backend().ensure(self.schema)
                self.assertEqual(error.exception.code, "schema_mismatch")
                self.assertEqual(self.store.create_calls, [])

    def test_cached_version_rejects_changed_nullability(self):
        backend = self.backend()
        self.group(backend)
        changed = TableSchema(name=self.schema.name, version=1,
                              columns=self.schema.columns[:-1] + (Column("value", "double"),),
                              primary_key=self.schema.primary_key, event_time=self.schema.event_time)
        with self.assertRaises(StorageError) as error:
            backend.ensure(changed)
        self.assertEqual(error.exception.code, "schema_mismatch")

    def test_empty_commit_timeline_is_verified_empty_without_arrow_query(self):
        backend = self.backend()
        group = self.group(backend)
        self.assertEqual(backend.read(self.schema, {"city": "Karachi"}), [])
        self.assertEqual(group.last_commit_options, {"limit": 1})
        self.assertEqual(group.select_calls, 0)

    def test_commit_metadata_failure_is_not_interpreted_as_empty(self):
        backend = self.backend()
        self.group(backend).commit_error = True
        with self.assertRaises(StorageError) as error:
            backend.read(self.schema, {})
        self.assertEqual(error.exception.code, "read_failed")
        self.assertNotIn("private-test-key", str(error.exception))

    def test_filtered_read_uses_offline_arrow_flight_and_preserves_utc_nulls(self):
        backend = self.backend()
        group = self.group(backend)
        group.commits = {"commit": {}}
        group.rows = [self.row(event_at=datetime(2026, 11, 16, 7), value=float("nan")),
                      self.row(row_id="other", city="Lahore", value=0.0)]
        result = backend.read(self.schema, {"city": "Karachi", "row_id": "row-1"})
        self.assertEqual(result, [self.row()])
        self.assertEqual(group.last_expression.conditions, [("city", "Karachi"), ("row_id", "row-1")])
        self.assertEqual(group.read_calls, [{"online": False, "dataframe_type": "pandas",
                                            "read_options": {"arrow_flight_config": {"timeout": self.settings.hopsworks_read_timeout_seconds}}}])

    def test_write_waits_for_offline_job_and_null_double_keeps_numeric_dtype(self):
        backend = self.backend()
        rows = [self.row(), self.row(row_id="zero", value=0)]
        backend.write(self.schema, rows)
        group = self.store.groups[(self.schema.name, 1)]
        frame, options = group.insert_calls[0]
        self.assertEqual(frame.dtypes["value"], "float64")
        self.assertEqual(frame.dtypes["event_at"], "datetime64[ns, UTC]")
        self.assertEqual(frame.dtypes["row_id"], "object")
        self.assertEqual(options, {"overwrite": False, "operation": "upsert", "storage": "offline",
                                   "write_options": {"wait_for_job": True}, "wait": True, "transform": False})
        self.assertEqual(backend.read(self.schema, {}), [self.row(), self.row(row_id="zero", value=0.0)])

    def test_real_parquet_upload_preserves_fractional_values_nulls_and_timestamp_precision(self):
        # Installed HUDI upload uses DataFrame.to_parquet(index=False). These
        # optional native libraries can be checked without importing hsfs/Kafka.
        try:
            import pandas as pd
            import pyarrow  # noqa: F401
        except (ImportError, OSError):
            self.skipTest("Optional pandas/pyarrow upload libraries are unavailable.")
        modules = {"hopsworks": self.sdk, "pandas": pd, "hsfs": SimpleNamespace(Feature=FakeFeature)}
        self.import_mock.side_effect = lambda name: modules[name]
        backend = self.backend()
        schema = TableSchema(name=self.schema.name, version=1,
                             columns=self.schema.columns + (Column("payload_json", "string"),),
                             primary_key=self.schema.primary_key, event_time=self.schema.event_time)
        rows = []
        for index, value in enumerate((None, 0.0, 1.2345678901234567, math.sin(math.radians(67.01)))):
            row = self.row(row_id=f"precision-{index}", value=value,
                           event_at="2026-11-16T07:00:00.123456+00:00")
            row["payload_json"] = canonical_json({"value": value, "label": "کراچی", "known_at": row["event_at"]})
            row["content_hash"] = digest({name: item for name, item in row.items() if name != "content_hash"})
            rows.append(row)
        backend.write(schema, rows)
        group = self.store.groups[(schema.name, schema.version)]
        frame = group.insert_calls[0][0]
        parquet = frame.to_parquet(index=False)
        from io import BytesIO
        uploaded = pd.read_parquet(BytesIO(parquet))
        self.assertTrue(pd.isna(uploaded.iloc[0]["value"]))
        self.assertEqual(uploaded.iloc[1]["value"], 0.0)
        self.assertEqual(uploaded.iloc[2]["value"], rows[2]["value"])
        self.assertEqual(uploaded.iloc[3]["value"], rows[3]["value"])
        self.assertEqual(uploaded.iloc[0]["event_at"].microsecond, 123456)
        group.rows = uploaded.to_dict(orient="records")
        self.assertEqual(backend.read(schema, {}), rows)
        for row in backend.read(schema, {}):
            self.assertEqual(row["content_hash"], digest({name: item for name, item in row.items() if name != "content_hash"}))

    def test_invalid_rows_and_filters_fail_before_remote_mutation(self):
        backend = self.backend()
        for row in (self.row(value=float("inf")), self.row(value=True), self.row(city=None), self.row(extra="bad")):
            with self.subTest(row=row), self.assertRaises(StorageError):
                backend.write(self.schema, [row])
        for filters in ({"unknown": "x"}, {"city": None}, {"event_at": "2026-11-16T07:00:00"}):
            with self.subTest(filters=filters), self.assertRaises(StorageError):
                backend.read(self.schema, filters)
        self.assertEqual(self.store.create_calls, [])

    def test_ingestion_failure_is_safe_and_does_not_claim_data_was_saved(self):
        backend = self.backend()
        group = self.group(backend)
        group.write_error = True
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output), self.assertRaises(StorageError) as error:
            backend.write(self.schema, [self.row()])
        self.assertEqual(error.exception.code, "write_failed")
        self.assertNotIn("private-test-key", output.getvalue() + str(error.exception))
        self.assertEqual(group.commits, {})

    def test_query_failure_and_bad_remote_columns_remain_explicit_errors(self):
        backend = self.backend()
        group = self.group(backend)
        group.commits = {"commit": {}}
        group.read_error = True
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(StorageError) as error:
            backend.read(self.schema, {})
        self.assertEqual(error.exception.code, "read_failed")
        self.assertNotIn("private-test-key", output.getvalue() + str(error.exception))
        group.read_error = False
        group.returned_columns = ["row_id"]
        with self.assertRaises(StorageError) as error:
            backend.read(self.schema, {})
        self.assertEqual(error.exception.code, "schema_mismatch")
        group.returned_columns = None
        group.commits = []
        with self.assertRaises(StorageError) as error:
            backend.read(self.schema, {})
        self.assertEqual(error.exception.code, "invalid_remote_data")

    def test_closed_backend_rejects_reads_writes_and_metadata_calls(self):
        backend = self.backend()
        backend.close()
        for action in (lambda: backend.ensure(self.schema), lambda: backend.read(self.schema, {}),
                       lambda: backend.write(self.schema, [self.row()])):
            with self.assertRaises(StorageError) as error:
                action()
            self.assertEqual(error.exception.code, "backend_closed")


if __name__ == "__main__":
    unittest.main()
