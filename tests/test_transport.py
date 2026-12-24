"""Offline checks for provider quotas, network failures and credential handling."""

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import json
import unittest

import requests

from agentweather.ingestion.errors import FetchError
from agentweather.ingestion.transport import JsonTransport


NOW = datetime(2026, 11, 16, 7, tzinfo=timezone.utc)
URL = "https://api.openweathermap.org/data/2.5/weather"


class FakeResponse:
    def __init__(self, status=200, payload=None, *, text=None, headers=None):
        self.status_code = status
        self.text = json.dumps(payload if payload is not None else {"dt": 1}) if text is None else text
        self.headers = headers or {}


class FakeSession:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class TransportTests(unittest.TestCase):
    def transport(self, outcomes, **kwargs):
        self.session = FakeSession(outcomes)
        self.waits = []
        return JsonTransport(session=self.session, sleep=self.waits.append, clock=lambda: NOW, **kwargs)

    def test_success_preserves_payload_and_uses_timeout_without_redirects(self):
        payload = {"dt": 1794812400, "main": {"temp": 31.2}}
        result = self.transport([FakeResponse(payload=payload)]).get_json(URL, {"units": "metric"})
        self.assertEqual(result.payload, payload)
        self.assertEqual(result.received_at, NOW)
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(json.loads(result.attempts[0].raw_text), payload)
        self.assertEqual(self.session.calls[0][1]["timeout"], 10)
        self.assertFalse(self.session.calls[0][1]["allow_redirects"])

    def test_timeout_retry_succeeds_and_records_actual_wait(self):
        result = self.transport([requests.Timeout("URL contains appid=secret"), FakeResponse()]).get_json(URL, {})
        self.assertEqual(self.waits, [1])
        self.assertEqual(result.attempts[0].error_code, "timeout")
        self.assertEqual(result.attempts[0].retry_delay_seconds, 1)
        self.assertEqual(len(result.attempts), 2)

    def test_timeout_exhaustion_does_not_leak_exception_text(self):
        transport = self.transport([requests.Timeout("appid=never-print") for _ in range(3)])
        with self.assertRaises(FetchError) as raised:
            transport.get_json(URL, {})
        self.assertEqual(raised.exception.code, "timeout")
        self.assertEqual(len(raised.exception.attempts), 3)
        self.assertEqual(self.waits, [1, 2])
        self.assertNotIn("never-print", str(raised.exception))
        self.assertNotIn("never-print", repr(raised.exception.attempts))

    def test_connection_failure_is_retryable(self):
        result = self.transport([requests.ConnectionError("token=private"), FakeResponse()]).get_json(URL, {})
        self.assertEqual(result.attempts[0].error_code, "connection_error")
        self.assertEqual(self.waits, [1])

    def test_rate_limit_respects_retry_after_seconds(self):
        result = self.transport([FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse()]).get_json(URL, {})
        self.assertEqual(self.waits, [7])
        self.assertEqual(result.attempts[0].error_code, "rate_limited")
        self.assertEqual(result.attempts[0].http_status, 429)

    def test_rate_limit_respects_retry_after_http_date(self):
        header = format_datetime(NOW + timedelta(seconds=12), usegmt=True)
        self.transport([FakeResponse(429, headers={"Retry-After": header}), FakeResponse()]).get_json(URL, {})
        self.assertEqual(self.waits, [12])

    def test_large_retry_after_defers_instead_of_retrying_early(self):
        transport = self.transport([FakeResponse(429, headers={"Retry-After": "120"})])
        with self.assertRaises(FetchError) as raised:
            transport.get_json(URL, {})
        self.assertEqual(raised.exception.code, "rate_limited")
        self.assertEqual(raised.exception.attempts[0].error_code, "retry_deferred")
        self.assertEqual(raised.exception.attempts[0].retry_delay_seconds, 0)
        self.assertEqual(raised.exception.attempts[0].retry_after_seconds, 120)
        self.assertEqual(self.waits, [])
        self.assertEqual(len(self.session.calls), 1)

    def test_invalid_retry_after_uses_bounded_backoff(self):
        self.transport([FakeResponse(429, headers={"Retry-After": "nonsense"}), FakeResponse()],
                       backoff_seconds=50, max_retry_delay_seconds=4).get_json(URL, {})
        self.assertEqual(self.waits, [4])

    def test_server_error_is_retried_even_if_error_body_is_not_json(self):
        result = self.transport([FakeResponse(500, text="service down"), FakeResponse()]).get_json(URL, {})
        self.assertEqual(result.attempts[0].raw_text, "service down")
        self.assertEqual(result.attempts[0].error_code, "server_error")
        self.assertEqual(self.waits, [1])

    def test_server_retry_after_above_cap_is_deferred(self):
        transport = self.transport([FakeResponse(503, headers={"Retry-After": "31"})])
        with self.assertRaises(FetchError) as raised:
            transport.get_json(URL, {})
        self.assertEqual(raised.exception.code, "retry_deferred")
        self.assertEqual(self.waits, [])

    def test_permanent_http_failures_are_not_retried(self):
        for status in (401, 403, 404):
            with self.subTest(status=status):
                transport = self.transport([FakeResponse(status, payload={"message": "denied"})])
                with self.assertRaises(FetchError) as raised:
                    transport.get_json(URL, {})
                self.assertEqual(len(raised.exception.attempts), 1)
                self.assertEqual(self.waits, [])

    def test_redirect_is_refused(self):
        transport = self.transport([FakeResponse(302, headers={"Location": "https://example.com"})])
        with self.assertRaises(FetchError) as raised:
            transport.get_json(URL, {"appid": "private"})
        self.assertEqual(raised.exception.code, "redirect_refused")
        self.assertFalse(self.session.calls[0][1]["allow_redirects"])
        self.assertEqual(self.waits, [])

    def test_invalid_json_is_not_retried_and_raw_text_is_redacted(self):
        transport = self.transport([FakeResponse(text="invalid?token=my-private-token")])
        with self.assertRaises(FetchError) as raised:
            transport.get_json(URL, {}, secrets=("my-private-token",))
        self.assertEqual(raised.exception.code, "invalid_json")
        self.assertNotIn("my-private-token", raised.exception.attempts[0].raw_text)
        self.assertEqual(self.waits, [])

    def test_array_and_nonfinite_json_are_rejected(self):
        for text, code in (("[]", "invalid_payload"), ('{"aqi": NaN}', "invalid_json"),
                           ('{"aqi": 1e999}', "invalid_json")):
            with self.subTest(text=text):
                transport = self.transport([FakeResponse(text=text)])
                with self.assertRaises(FetchError) as raised:
                    transport.get_json(URL, {})
                self.assertEqual(raised.exception.code, code)
                self.assertEqual(len(raised.exception.attempts), 1)

    def test_secrets_are_redacted_from_success_and_failed_attempts(self):
        secret = "private-secret"
        payload = {"token": secret, "nested": [{"message": "echo " + secret}], "url": "https://x.test?appid=" + secret}
        result = self.transport([FakeResponse(500, payload), FakeResponse(payload=payload)]).get_json(URL, {}, secrets=(secret,))
        self.assertNotIn(secret, result.model_dump_json())
        self.assertEqual(result.payload["token"], "[REDACTED]")
        self.assertEqual(len(result.attempts), 2)

    def test_unexpected_request_exception_is_safe_and_not_retried(self):
        transport = self.transport([requests.RequestException("token=secret-url")])
        with self.assertRaises(FetchError) as raised:
            transport.get_json(URL, {})
        self.assertEqual(raised.exception.code, "request_error")
        self.assertNotIn("secret-url", str(raised.exception))
        self.assertEqual(self.waits, [])

    def test_plain_http_is_rejected_before_any_request(self):
        transport = self.transport([])
        with self.assertRaises(FetchError) as raised:
            transport.get_json("http://api.openweathermap.org/weather", {})
        self.assertEqual(raised.exception.code, "invalid_endpoint")
        self.assertEqual(self.session.calls, [])

    def test_invalid_transport_limits_are_rejected(self):
        for values in ({"max_attempts": 0}, {"max_attempts": True}, {"timeout_seconds": 0},
                       {"backoff_seconds": -1}, {"max_retry_delay_seconds": float("inf")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                JsonTransport(**values)


if __name__ == "__main__":
    unittest.main()
