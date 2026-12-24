"""SQLite verifier for persistence contracts; it does not emulate Hopsworks jobs."""

from pathlib import Path
from functools import wraps
import json
import sqlite3

from agentweather.storage.schema import StorageError, TableSchema, canonical_json, normalize_row


def _local_errors(method):
    @wraps(method)
    def guarded(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except sqlite3.Error:
            raise StorageError("local_storage_failed", "Local verification database could not be read or written. Check its path and integrity.") from None
    return guarded


class LocalBackend:
    """Durable local verification with atomic, immutable rows per table batch."""

    @_local_errors
    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        try:
            self.connection.execute("CREATE TABLE IF NOT EXISTS schemas (name TEXT, version INTEGER, document TEXT NOT NULL, PRIMARY KEY(name, version))")
            self.connection.execute("CREATE TABLE IF NOT EXISTS records (name TEXT, version INTEGER, row_key TEXT, document TEXT NOT NULL, PRIMARY KEY(name, version,row_key))")
            self.connection.commit()
        except sqlite3.Error:
            self.connection.close()
            raise

    @_local_errors
    def ensure(self, schema: TableSchema) -> None:
        document = canonical_json(schema.document())
        with self.connection:
            existing = self.connection.execute("SELECT document FROM schemas WHERE name=? AND version=?", (schema.name, schema.version)).fetchone()
            if existing is not None and existing[0] != document:
                raise StorageError("schema_mismatch", "Existing table differs from the requested versioned schema.")
            self.connection.execute("INSERT OR IGNORE INTO schemas VALUES (?,?,?)", (schema.name, schema.version, document))

    @_local_errors
    def read(self, schema: TableSchema, filters: dict) -> list[dict]:
        self.ensure(schema)
        if not set(filters).issubset(column.name for column in schema.columns):
            raise StorageError("invalid_filter", "Read filters must refer to schema columns.")
        stored = self.connection.execute("SELECT document FROM records WHERE name=? AND version=? ORDER BY row_key", (schema.name, schema.version)).fetchall()
        try:
            rows = [normalize_row(schema, json.loads(item[0])) for item in stored]
        except (ValueError, TypeError):
            raise StorageError("invalid_row", "Local stored data is unreadable; no overwrite occurred.") from None
        return [row for row in rows if all(row[name] == value for name, value in filters.items())]

    @_local_errors
    def write(self, schema: TableSchema, rows: list[dict]) -> None:
        self.ensure(schema)
        prepared = [normalize_row(schema, row) for row in rows]
        with self.connection:
            for row in prepared:
                key = canonical_json([row[name] for name in schema.primary_key])
                document = canonical_json(row)
                existing = self.connection.execute("SELECT document FROM records WHERE name=? AND version=? AND row_key=?", (schema.name, schema.version, key)).fetchone()
                if existing is not None and existing[0] != document:
                    raise StorageError("content_conflict", "Existing storage key has different content; no overwrite occurred.")
                self.connection.execute("INSERT OR IGNORE INTO records VALUES (?,?,?,?)", (schema.name, schema.version, key, document))

    @_local_errors
    def close(self) -> None:
        self.connection.close()
