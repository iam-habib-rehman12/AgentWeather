"""Explicit storage schemas shared by the local verifier and Hopsworks adapter."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import re
from typing import Protocol


class StorageError(Exception):
    """An actionable code and safe message; never expose an SDK exception."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str
    nullable: bool = False


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    event_time: str
    version: int = 1
    description: str = ""

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", self.name):
            raise StorageError("invalid_schema", "Feature-group names must be lowercase identifiers of at most 63 characters.")
        names = [column.name for column in self.columns]
        if len(set(names)) != len(names) or not self.primary_key or not set(self.primary_key).issubset(names):
            raise StorageError("invalid_schema", "Storage schema requires unique columns and valid primary keys.")
        if self.version < 1 or self.event_time not in names:
            raise StorageError("invalid_schema", "Storage schema requires a positive version and event-time column.")
        for column in self.columns:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", column.name) or column.dtype not in {"string", "double", "bigint", "timestamp", "boolean"}:
                raise StorageError("invalid_schema", "Storage columns use lowercase identifiers and supported explicit types.")
            if column.name in self.primary_key and column.nullable:
                raise StorageError("invalid_schema", "Primary key columns cannot be nullable.")
        if next(column.dtype for column in self.columns if column.name == self.event_time) != "timestamp":
            raise StorageError("invalid_schema", "Event-time column must be a timestamp.")
        if next(column.nullable for column in self.columns if column.name == self.event_time):
            raise StorageError("invalid_schema", "Event-time column cannot be nullable.")

    def document(self) -> dict:
        return {"name": self.name, "version": self.version, "primary_key": list(self.primary_key),
                "event_time": self.event_time,
                "columns": [{"name": column.name, "dtype": column.dtype, "nullable": column.nullable}
                            for column in self.columns]}


def utc_iso(value) -> str:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise StorageError("invalid_row", "Storage timestamps must be aware ISO timestamps.") from None
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise StorageError("invalid_row", "Storage timestamps must include a timezone.")
    return value.astimezone(timezone.utc).isoformat()


def canonical_json(document) -> str:
    try:
        return json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError):
        raise StorageError("invalid_row", "Storage JSON must contain finite, serializable values.") from None


def digest(document) -> str:
    return sha256(canonical_json(document).encode("utf-8")).hexdigest()


def normalize_row(schema: TableSchema, row: dict) -> dict:
    if set(row) != {column.name for column in schema.columns}:
        raise StorageError("schema_mismatch", "Stored columns differ from the versioned schema.")
    result = {}
    for column in schema.columns:
        value = row[column.name]
        if value is None:
            if not column.nullable:
                raise StorageError("invalid_row", "A required storage field is missing.")
        elif column.dtype == "timestamp":
            value = utc_iso(value)
        elif column.dtype == "double":
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise StorageError("invalid_row", "Numeric storage fields must be finite numbers or explicit nulls.")
            value = float(value)
        elif column.dtype == "bigint":
            if isinstance(value, bool) or not isinstance(value, int) or not -(2**63) <= value < 2**63:
                raise StorageError("invalid_row", "Integer storage fields require signed 64-bit integers.")
        elif column.dtype == "boolean":
            if not isinstance(value, bool):
                raise StorageError("invalid_row", "Boolean storage fields require booleans.")
        elif not isinstance(value, str):
            raise StorageError("invalid_row", "String storage fields require strings.")
        if column.name in schema.primary_key and value == "":
            raise StorageError("invalid_row", "Primary keys must not be empty.")
        result[column.name] = value
    return result


class Backend(Protocol):
    def ensure(self, schema: TableSchema) -> None: ...
    def read(self, schema: TableSchema, filters: dict) -> list[dict]: ...
    def write(self, schema: TableSchema, rows: list[dict]) -> None: ...
    def close(self) -> None: ...
