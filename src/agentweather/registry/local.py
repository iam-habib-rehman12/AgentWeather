"""Durable offline registry verifier with atomic SQLite champion updates."""

import json
from pathlib import Path
import sqlite3

from agentweather.registry.backend import (RegistryError, champion_snapshot, manifest_references, materialize,
                                          revision_number, scope, validate_reference, validate_snapshot,
                                          verified_artifact, verify_payload)
from agentweather.storage.schema import canonical_json, digest


class LocalRegistry:
    backend = "local"
    atomic_cas = True
    coordination_mode = "sqlite_transaction"

    def __init__(self, database):
        self._closed = False
        try:
            database = Path(database)
            database.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(database), timeout=30, isolation_level=None)
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS registry_models (
                    city TEXT NOT NULL, mode TEXT NOT NULL, training_id TEXT NOT NULL,
                    reference_json TEXT NOT NULL, document_json TEXT NOT NULL,
                    PRIMARY KEY(city,mode,training_id));
                CREATE TABLE IF NOT EXISTS registry_files (
                    city TEXT NOT NULL, mode TEXT NOT NULL, training_id TEXT NOT NULL,
                    filename TEXT NOT NULL, contents BLOB NOT NULL,
                    PRIMARY KEY(city,mode,training_id,filename),
                    FOREIGN KEY(city,mode,training_id) REFERENCES registry_models(city,mode,training_id));
                CREATE TABLE IF NOT EXISTS registry_champions (
                    city TEXT NOT NULL, mode TEXT NOT NULL, revision INTEGER NOT NULL,
                    snapshot_json TEXT NOT NULL, PRIMARY KEY(city,mode,revision));
            """)
        except (sqlite3.Error, OSError, ValueError, TypeError):
            raise RegistryError("registry_connection_failed", "The local verification registry could not be opened.") from None

    def _check_open(self):
        if self._closed:
            raise RegistryError("registry_closed", "The model registry is closed.")

    def _get(self, reference):
        self._check_open()
        reference = validate_reference(reference, backend=self.backend)
        keys = (reference["city"], reference["mode"], reference["training_id"])
        try:
            row = self._db.execute("SELECT reference_json,document_json FROM registry_models WHERE city=? AND mode=? AND training_id=?", keys).fetchone()
            if row is None:
                raise RegistryError("model_not_registered", "The model reference is not registered in this verification backend.")
            stored_reference, document = json.loads(row[0]), json.loads(row[1])
            try:
                validate_reference(stored_reference, backend=self.backend)
            except RegistryError:
                raise ValueError from None
            if stored_reference != reference:
                raise ValueError
            payload = {name: bytes(content) for name, content in self._db.execute(
                "SELECT filename,contents FROM registry_files WHERE city=? AND mode=? AND training_id=?", keys)}
            verify_payload(document, payload, reference)
            return document, payload
        except (ValueError, TypeError):
            raise RegistryError("registry_corrupt", "Local model metadata differs from its immutable reference.") from None
        except sqlite3.Error:
            raise RegistryError("registry_read_failed", "The local model could not be read from its verification registry.") from None

    def register(self, document, artifact_dir):
        self._check_open()
        document, payload, reference = verified_artifact(document, artifact_dir, backend=self.backend)
        keys = (reference["city"], reference["mode"], reference["training_id"])
        try:
            self._db.execute("BEGIN IMMEDIATE")
            existing = self._db.execute("SELECT reference_json FROM registry_models WHERE city=? AND mode=? AND training_id=?", keys).fetchone()
            if existing is not None:
                actual_document, actual_payload = self._get(reference)
                if actual_document != document or actual_payload != payload:
                    raise RegistryError("artifact_conflict", "A registered model differs and was not overwritten.")
            else:
                self._db.execute("INSERT INTO registry_models VALUES (?,?,?,?,?)", (*keys, canonical_json(reference), canonical_json(document)))
                self._db.executemany("INSERT INTO registry_files VALUES (?,?,?,?,?)", [(*keys, name, contents) for name, contents in payload.items()])
            self._db.execute("COMMIT")
            self._get(reference)
            return reference
        except Exception as exc:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            if isinstance(exc, RegistryError):
                raise
            raise RegistryError("registry_write_failed", "The local model artifact could not be registered atomically.") from None

    def get_artifact(self, reference, dest_dir):
        document, payload = self._get(reference)
        return materialize(document, payload, reference, dest_dir)

    def get_champion(self, city, mode):
        self._check_open()
        scope(city, mode)
        try:
            previous = None
            for revision, content in self._db.execute("SELECT revision,snapshot_json FROM registry_champions WHERE city=? AND mode=? ORDER BY revision", (city, mode)):
                snapshot = json.loads(content)
                if snapshot.get("revision") != revision:
                    raise RegistryError("registry_corrupt", "Stored champion revision does not match its envelope.")
                validate_snapshot(snapshot, city=city, mode=mode, previous=previous)
                for reference in manifest_references(snapshot["manifest"], city=city, mode=mode, backend=self.backend):
                    self._get(reference)
                previous = snapshot
            return previous
        except RegistryError:
            raise
        except (sqlite3.Error, ValueError, TypeError, AttributeError):
            raise RegistryError("registry_read_failed", "The local champion history could not be verified.") from None

    def commit_champion(self, city, mode, manifest, expected_revision):
        self._check_open()
        expected_revision = revision_number(expected_revision)
        references = manifest_references(manifest, city=city, mode=mode, backend=self.backend)
        try:
            self._db.execute("BEGIN IMMEDIATE")
            current = self.get_champion(city, mode)
            if current and current["manifest_hash"] == digest(manifest):
                self._db.execute("COMMIT")
                return current
            if (current["revision"] if current else 0) != expected_revision:
                raise RegistryError("stale_revision", "Champion state changed; reread and recompute the comparison before committing.")
            for reference in references:
                self._get(reference)
            snapshot = champion_snapshot(city, mode, manifest, revision=expected_revision + 1,
                                         previous_hash=current["snapshot_hash"] if current else None)
            self._db.execute("INSERT INTO registry_champions VALUES (?,?,?,?)", (city, mode, snapshot["revision"], canonical_json(snapshot)))
            self._db.execute("COMMIT")
            # Verify this immutable revision. A later writer may legitimately
            # advance the head between COMMIT and readback without invalidating
            # the revision that this transaction successfully committed.
            row = self._db.execute("SELECT snapshot_json FROM registry_champions WHERE city=? AND mode=? AND revision=?",
                                   (city, mode, snapshot["revision"])).fetchone()
            if row is None or row[0] != canonical_json(snapshot):
                raise RegistryError("registry_readback_mismatch", "Committed champion revision readback differs from the requested snapshot.")
            validate_snapshot(json.loads(row[0]), city=city, mode=mode, previous=current)
            for reference in references:
                self._get(reference)
            return snapshot
        except Exception as exc:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            if isinstance(exc, RegistryError):
                raise
            raise RegistryError("registry_write_failed", "The local champion update could not be committed atomically.") from None

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._db.close()
        except sqlite3.Error:
            raise RegistryError("registry_close_failed", "The local model registry could not be closed cleanly.") from None
