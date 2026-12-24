"""Historical HTTP adapter checks use fake responses, never real API calls."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from agentweather.backfill.air_history import ENDPOINT, fetch_air_history
from agentweather.backfill.models import ArchiveManifest, ArchiveRecord
from agentweather.config import Settings
from agentweather.ingestion.errors import FetchError
from agentweather.ingestion.models import FetchResponse, RequestAttempt

NOW = datetime(2026, 11, 16, 10, tzinfo=timezone.utc)
START = datetime(2026, 11, 12, 7, tzinfo=timezone.utc)
COORD = {"lat": 24.8607, "lon": 67.0011}


def entry(at, pm=50):
    return {"dt": int(at.timestamp()), "main": {"aqi": 3}, "components": {"pm2_5": pm, "co": 400, "no": 0}}


def response(entries, *, extra=None):
    payload = {"coord": COORD, "list": entries, **(extra or {})}
    return FetchResponse(payload=payload, received_at=NOW, http_status=200, attempts=[
        RequestAttempt(attempt=1, received_at=NOW, http_status=200, payload=payload, raw_text=json.dumps(payload)),
    ])


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get_json(self, url, params, *, secrets=()):
        self.calls.append((url, params, secrets))
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class AirHistoryTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = Settings(_env_file=None, openweather_api_key="test-history-secret")

    def fetch(self, root, transport, **values):
        args = {"start": START, "end": START + timedelta(hours=1), "output_dir": root,
                "assumed_delay_seconds": 300, "transport": transport, "clock": lambda: NOW}
        args.update(values)
        return fetch_air_history(self.settings, **args)

    def test_requests_use_daily_utc_chunks_and_end_exclusive_filter(self):
        boundary, end = START + timedelta(hours=24), START + timedelta(hours=30)
        transport = FakeTransport([
            response([entry(START - timedelta(hours=1)), entry(START), entry(boundary)]),
            response([entry(boundary), entry(end - timedelta(hours=1)), entry(end)]),
        ])
        with tempfile.TemporaryDirectory() as directory:
            target = self.fetch(Path(directory), transport, end=end)
            records = [ArchiveRecord.model_validate_json(line) for line in (target / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            manifest = ArchiveManifest.model_validate_json((target / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([record.payload["list"][0]["dt"] for record in records], [int(at.timestamp()) for at in (START, boundary, end - timedelta(hours=1))])
        self.assertEqual(len(transport.calls), 2)
        self.assertTrue(all(url == ENDPOINT for url, _, _ in transport.calls))
        self.assertEqual(transport.calls[0][1]["start"], int(START.timestamp()))
        self.assertEqual(transport.calls[0][1]["end"], int(boundary.timestamp()))
        self.assertEqual(transport.calls[1][1]["end"], int(end.timestamp()))
        self.assertEqual(transport.calls[0][1]["lat"], 24.8607)
        self.assertEqual(manifest.availability_policy, "assumed_delay")
        self.assertEqual(manifest.assumed_delay_seconds, 300)
        self.assertEqual(manifest.downloaded_at, NOW)
        self.assertTrue(all(record.available_at is None for record in records))

    def test_exact_duplicates_collapse_but_differing_revisions_survive(self):
        transport = FakeTransport([response([entry(START, 50), entry(START, 50), entry(START, 60)])])
        with tempfile.TemporaryDirectory() as directory:
            target = self.fetch(Path(directory), transport)
            lines = (target / "records.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual({json.loads(line)["payload"]["list"][0]["components"]["pm2_5"] for line in lines}, {50, 60})

    def test_downloaded_source_time_is_not_replaced_by_today(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self.fetch(Path(directory), FakeTransport([response([entry(START)])]))
            record = json.loads((target / "records.jsonl").read_text(encoding="utf-8"))
            audit = json.loads((target / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(record["payload"]["list"][0]["dt"], int(START.timestamp()))
        self.assertFalse(audit["historical_availability_verified"])
        self.assertEqual(audit["chunks"][0]["received_at"], NOW.isoformat())

    def test_successful_archive_and_audit_redact_secrets(self):
        secret = "test-history-secret"
        transport = FakeTransport([response([entry(START)], extra={"token": secret, "message": "echo " + secret})])
        with tempfile.TemporaryDirectory() as directory:
            target = self.fetch(Path(directory), transport)
            all_text = "".join(path.read_text(encoding="utf-8") for path in target.iterdir())
        self.assertNotIn(secret, all_text)
        self.assertIn("[REDACTED]", all_text)
        self.assertEqual(transport.calls[0][1]["appid"], secret)
        self.assertIn(secret, transport.calls[0][2])

    def test_same_content_returns_existing_archive_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.fetch(root, FakeTransport([response([entry(START)])]))
            original = (first / "manifest.json").read_bytes()
            second = self.fetch(root, FakeTransport([response([entry(START)])]), clock=lambda: NOW + timedelta(hours=1))
            self.assertEqual(first, second)
            self.assertEqual((second / "manifest.json").read_bytes(), original)
            self.assertEqual(len(list(root.glob("openweather-air-history-*"))), 1)
            self.assertEqual(len(list(second.glob("audit-*.json"))), 1)

    def test_failed_later_chunk_does_not_publish_partial_archive(self):
        failure = RequestAttempt(attempt=1, received_at=NOW, http_status=401, error_code="authentication_failed")
        transport = FakeTransport([response([entry(START)]), FetchError("authentication_failed", "Access denied.", [failure])])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FetchError) as raised:
                self.fetch(Path(directory), transport, end=START + timedelta(hours=25))
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(raised.exception.code, "authentication_failed")
        self.assertEqual(len(raised.exception.attempts), 2)

    def test_missing_key_fails_before_constructing_http(self):
        with tempfile.TemporaryDirectory() as directory, patch("agentweather.backfill.air_history.JsonTransport") as http:
            with self.assertRaises(FetchError) as raised:
                fetch_air_history(Settings(_env_file=None), start=START, end=START + timedelta(hours=1),
                                  output_dir=Path(directory), assumed_delay_seconds=300, clock=lambda: NOW)
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(raised.exception.code, "missing_credentials")
        http.assert_not_called()

    def test_invalid_ranges_and_delay_fail_before_http(self):
        variations = (
            {"start": datetime(2020, 11, 26, tzinfo=timezone.utc)},
            {"end": NOW + timedelta(hours=1)}, {"end": START},
            {"start": START.replace(tzinfo=None)}, {"end": START + timedelta(minutes=15)},
            {"assumed_delay_seconds": -1}, {"assumed_delay_seconds": float("nan")},
            {"assumed_delay_seconds": True},
        )
        for values in variations:
            with self.subTest(values=values), tempfile.TemporaryDirectory() as directory:
                transport = FakeTransport([])
                with self.assertRaises(ValueError):
                    self.fetch(Path(directory), transport, **values)
                self.assertEqual(transport.calls, [])

    def test_timezone_bounds_are_normalized_to_utc(self):
        pakistan = timezone(timedelta(hours=5))
        with tempfile.TemporaryDirectory() as directory:
            transport = FakeTransport([response([entry(START)])])
            self.fetch(Path(directory), transport, start=START.astimezone(pakistan), end=(START + timedelta(hours=1)).astimezone(pakistan))
        self.assertEqual(transport.calls[0][1]["start"], int(START.timestamp()))

    def test_invalid_list_entry_timestamp_and_location_publish_nothing(self):
        invalid_payloads = (
            {"coord": COORD}, {"coord": COORD, "list": "bad"},
            {"coord": COORD, "list": [None]}, {"coord": COORD, "list": [{"dt": True}]},
            {"coord": COORD, "list": [{"dt": 1e99}]}, {"list": [entry(START)]},
            {"coord": COORD, "list": [entry(START)], "cod": 401},
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as directory:
                transport = FakeTransport([FetchResponse(payload=payload, received_at=NOW, http_status=200, attempts=[])])
                with self.assertRaises(ValueError):
                    self.fetch(Path(directory), transport)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_no_observations_in_requested_interval_is_explicit_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.fetch(Path(directory), FakeTransport([response([])]))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_atomic_publication_failure_cleans_only_staging_files(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("agentweather.backfill.air_history.os.rename", side_effect=OSError("publish failed")), self.assertRaises(OSError):
                self.fetch(Path(directory), FakeTransport([response([entry(START)])]))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_own_transport_context_is_closed(self):
        context = MagicMock()
        context.__enter__.return_value = FakeTransport([response([entry(START)])])
        with tempfile.TemporaryDirectory() as directory, patch("agentweather.backfill.air_history.JsonTransport", return_value=context) as constructor:
            self.fetch(Path(directory), None)
        context.__exit__.assert_called_once()
        self.assertEqual(constructor.call_args.kwargs["timeout_seconds"], self.settings.request_timeout_seconds)


if __name__ == "__main__":
    unittest.main()
