"""Explicit offline Hopsworks groups with synchronous ingestion and readback.

The optional hopsworks[python] 5.2.3 distribution includes hsfs. HUDI uses a
managed ingestion job rather than the Delta native writer unavailable on Windows.
Offline reads use the SDK's Python Arrow Flight path.
"""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib import import_module
from io import StringIO

from agentweather.config import Settings
from agentweather.storage.schema import StorageError, TableSchema, normalize_row, utc_iso


class HopsworksBackend:
    """A noninteractive adapter; optional imports occur only with credentials."""

    def __init__(self, settings: Settings):
        if settings.missing_credentials("hopsworks"):
            raise StorageError("missing_credentials", "Configure HOPSWORKS_API_KEY and HOPSWORKS_PROJECT before using Hopsworks.")
        self._groups = {}
        self._schemas = {}
        self._closed = False
        self._timeout = settings.hopsworks_read_timeout_seconds
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self._sdk = import_module("hopsworks")
                self._pd = import_module("pandas")
                self._feature = import_module("hsfs").Feature
        except ModuleNotFoundError:
            raise StorageError("missing_dependency", "Install the optional feature-store dependencies with pip install -e '.[hopsworks]'.") from None
        except Exception:
            raise StorageError("dependency_failure", "The Hopsworks SDK could not be loaded. Check compatible native dependencies and the host's application-control policy.") from None
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                project = self._sdk.login(
                    host=settings.hopsworks_host,
                    project=settings.hopsworks_project,
                    api_key_value=settings.hopsworks_api_key.get_secret_value(),
                    engine="python",
                    hostname_verification=True,
                )
                self._store = project.get_feature_store()
        except Exception:
            raise StorageError("connection_failed", "Hopsworks login failed. Check the project, host, API key and account access.") from None

    def _check_open(self):
        if self._closed:
            raise StorageError("backend_closed", "The Hopsworks connection is closed.")

    @staticmethod
    def _validate_group(schema, group):
        expected = {column.name: column.dtype for column in schema.columns}
        features = list(group.features)
        actual = {feature.name: str(feature.type).lower() for feature in features}
        if (
            len(features) != len(actual)
            or actual != expected
            or set(group.primary_key) != set(schema.primary_key)
            or group.event_time != schema.event_time
            or group.name != schema.name
            or group.version != schema.version
            or group.online_enabled is not False
            or group.stream is not False
            or str(group.time_travel_format).upper() != "HUDI"
        ):
            raise StorageError("schema_mismatch", "An existing Hopsworks feature group differs from the required versioned offline schema. It was not recreated.")

    def ensure(self, schema: TableSchema) -> None:
        self._check_open()
        identity = (schema.name, schema.version)
        if identity in self._groups:
            if self._schemas[identity].document() != schema.document():
                raise StorageError("schema_mismatch", "A feature-group version cannot be reused with a different schema.")
            return
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                group = self._store.get_feature_group(name=schema.name, version=schema.version)
                if group is None:
                    group = self._store.create_feature_group(
                        name=schema.name,
                        version=schema.version,
                        description=schema.description,
                        primary_key=list(schema.primary_key),
                        event_time=schema.event_time,
                        online_enabled=False,
                        stream=False,
                        time_travel_format="HUDI",
                        statistics_config=False,
                        features=[self._feature(name=column.name, type=column.dtype) for column in schema.columns],
                    )
                    group.save(features=None, write_options={"wait_for_job": True}, wait=True)
                self._validate_group(schema, group)
        except StorageError:
            raise
        except Exception:
            raise StorageError("schema_setup_failed", "Hopsworks feature-group metadata could not be read or created. Check schema permissions and service access.") from None
        self._groups[identity] = group
        self._schemas[identity] = schema

    @staticmethod
    def _filter_value(schema, name, value):
        if name not in {column.name for column in schema.columns} or value is None:
            raise StorageError("invalid_filter", "Storage equality filters require known columns and non-null values.")
        # Validate a partial predicate using the same type rules as complete rows.
        defaults = {"string": "_", "double": 0.0, "bigint": 0,
                    "boolean": False, "timestamp": "1970-01-01T00:00:00+00:00"}
        probe = {column.name: defaults[column.dtype] for column in schema.columns}
        probe[name] = value
        normalized = normalize_row(schema, probe)[name]
        column = next(column for column in schema.columns if column.name == name)
        return datetime.fromisoformat(normalized) if column.dtype == "timestamp" else normalized

    def _returned_value(self, column, value):
        if value is None or self._pd.isna(value):
            return None
        if column.dtype == "timestamp":
            if hasattr(value, "to_pydatetime"):
                value = value.to_pydatetime()
            if isinstance(value, datetime) and value.tzinfo is None:
                # Offline Spark/Arrow timestamps are UTC without a tz annotation.
                value = value.replace(tzinfo=timezone.utc)
            return utc_iso(value)
        if hasattr(value, "item"):
            value = value.item()
        return value

    def read(self, schema: TableSchema, filters: dict) -> list[dict]:
        self._check_open()
        predicates = {name: self._filter_value(schema, name, value) for name, value in filters.items()}
        self.ensure(schema)
        group = self._groups[(schema.name, schema.version)]
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                # Metadata-only groups may not yet have physical files. An empty
                # authoritative timeline proves no materialized data exists.
                commits = group.commit_details(limit=1)
                if not isinstance(commits, dict):
                    raise StorageError("invalid_remote_data", "Hopsworks returned an invalid ingestion commit timeline.")
                if not commits:
                    return []
                query = group.select_all()
                expression = None
                for name, value in predicates.items():
                    predicate = getattr(group, name) == value
                    expression = predicate if expression is None else expression & predicate
                if expression is not None:
                    query = query.filter(expression)
                frame = query.read(
                    online=False,
                    dataframe_type="pandas",
                    read_options={"arrow_flight_config": {"timeout": self._timeout}},
                )
                if len(frame.columns) != len(schema.columns) or set(frame.columns) != {column.name for column in schema.columns}:
                    raise StorageError("schema_mismatch", "Hopsworks query columns differ from the versioned schema.")
                return [normalize_row(schema, {column.name: self._returned_value(column, row[column.name])
                                               for column in schema.columns})
                        for row in frame.to_dict(orient="records")]
        except StorageError:
            raise
        except Exception:
            raise StorageError("read_failed", "Hopsworks offline data could not be read. Check Arrow Flight access and completed ingestion jobs.") from None

    def write(self, schema: TableSchema, rows: list[dict]) -> None:
        self._check_open()
        normalized = [normalize_row(schema, row) for row in rows]
        self.ensure(schema)
        if not normalized:
            return
        group = self._groups[(schema.name, schema.version)]
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                data = {}
                for column in schema.columns:
                    values = [row[column.name] for row in normalized]
                    if column.dtype == "timestamp":
                        values = [datetime.fromisoformat(value) if value is not None else None for value in values]
                        dtype = "datetime64[ns, UTC]"
                    elif column.dtype == "double":
                        dtype = "float64"
                    elif column.dtype == "bigint":
                        dtype = "Int64" if column.nullable else "int64"
                    elif column.dtype == "boolean":
                        dtype = "boolean" if column.nullable else "bool"
                    else:
                        dtype = "object"
                    data[column.name] = self._pd.Series(values, dtype=dtype)
                frame = self._pd.DataFrame(data, columns=[column.name for column in schema.columns])
                group.insert(
                    frame,
                    overwrite=False,
                    operation="upsert",
                    storage="offline",
                    write_options={"wait_for_job": True},
                    wait=True,
                    transform=False,
                )
        except StorageError:
            raise
        except Exception:
            raise StorageError("write_failed", "Hopsworks ingestion failed. Check managed-job permissions, service access and the declared schema.") from None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self._sdk.logout()
        except Exception:
            raise StorageError("close_failed", "The Hopsworks connection could not be closed cleanly.") from None
