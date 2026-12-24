"""Atomic local run snapshots; Hopsworks upload is Module 5."""

import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from agentweather.ingestion.models import CollectionRun
from agentweather.ingestion.redaction import redact


def save_run(run: CollectionRun, directory: Path, *, secrets: tuple[str, ...] = ()) -> Path:
    """Separate fixture/live paths and preserve failures alongside raw successes."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", run.run_id):
        raise ValueError("Run ID must be a safe filename component.")
    target_dir = directory / run.mode / run.started_at.strftime("%Y/%m/%d")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{run.started_at.strftime('%Y%m%dT%H%M%SZ')}_{run.run_id}.json"
    if target.exists():
        raise FileExistsError("A snapshot for this run already exists.")
    document = {"schema_version": 1, "status": run.status, **run.model_dump(mode="json")}
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target_dir, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(redact(document, secrets), file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        # Publish atomically without overwriting a concurrent writer's snapshot.
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
