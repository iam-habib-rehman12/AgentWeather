"""HTTPS JSON requests with bounded retries and secret-safe attempt records."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import time
from urllib.parse import urlsplit

import requests

from agentweather.ingestion.errors import FetchError
from agentweather.ingestion.models import FetchResponse, RequestAttempt
from agentweather.ingestion.redaction import redact


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _reject_constant(value: str):
    # NaN/Infinity are not JSON numbers; do not allow them into raw JSON records.
    raise ValueError("non-finite JSON number")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite JSON number")
    return result


class JsonTransport:
    """A small transport whose dependencies can be replaced for offline checks.

    max_attempts includes the first request. retry_delay_seconds records actual
    waits before another attempt. A Retry-After above the cap defers collection
    instead of retrying before the provider permits it. Redirects are refused
    because these APIs authenticate using query parameters.
    """

    def __init__(
        self,
        timeout_seconds: float = 10,
        max_attempts: int = 3,
        backoff_seconds: float = 1,
        max_retry_delay_seconds: float = 30,
        session=None,
        sleep=time.sleep,
        clock=_utc_now,
    ):
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        for name, value, positive in (
            ("timeout_seconds", timeout_seconds, True),
            ("backoff_seconds", backoff_seconds, False),
            ("max_retry_delay_seconds", max_retry_delay_seconds, False),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0 or (positive and value == 0):
                raise ValueError(f"{name} is outside its allowed range")
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.max_retry_delay_seconds = max_retry_delay_seconds
        self._owns_session = session is None
        self.session = requests.Session() if session is None else session
        self.sleep = sleep
        self.clock = clock

    def close(self):
        if self._owns_session:
            self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _now(self) -> datetime:
        value = self.clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("transport clock must return an aware datetime")
        return value.astimezone(timezone.utc)

    def _backoff(self, attempt: int) -> float:
        # Avoid overflow even if a caller configures an unusually large count.
        return min(self.max_retry_delay_seconds, self.backoff_seconds * 2 ** min(attempt - 1, 30))

    @staticmethod
    def _retry_after(header: str | None, received_at: datetime) -> float | None:
        if header is None:
            return None
        try:
            delay = float(header)
            return delay if math.isfinite(delay) and delay >= 0 else None
        except (TypeError, ValueError):
            pass
        try:
            target = parsedate_to_datetime(header)
            if target.tzinfo is None:
                return None
            return max(0.0, (target.astimezone(timezone.utc) - received_at).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None

    def get_json(self, url: str, params: dict, *, secrets: tuple[str, ...] = ()) -> FetchResponse:
        """Fetch one object response; permanent failures include attempt history."""
        parsed_url = urlsplit(url)
        if parsed_url.scheme != "https" or not parsed_url.hostname or parsed_url.username or parsed_url.password:
            raise FetchError("invalid_endpoint", "Provider endpoint must use HTTPS without embedded credentials.")
        attempts: list[RequestAttempt] = []
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout_seconds,
                    allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                code = "timeout" if isinstance(exc, requests.Timeout) else "connection_error"
                delay = self._backoff(attempt) if attempt < self.max_attempts else 0
                attempts.append(RequestAttempt(
                    attempt=attempt, received_at=self._now(), error_code=code,
                    retry_delay_seconds=delay,
                ))
                if attempt == self.max_attempts:
                    raise FetchError(code, "Provider request failed after the configured attempts.", attempts) from None
                self.sleep(delay)
                continue
            except requests.RequestException:
                attempts.append(RequestAttempt(attempt=attempt, received_at=self._now(), error_code="request_error"))
                raise FetchError("request_error", "Provider request could not be completed.", attempts) from None

            received_at = self._now()
            status = response.status_code
            raw_text = redact(response.text, secrets)
            try:
                payload = json.loads(response.text, parse_constant=_reject_constant, parse_float=_finite_float)
                payload = redact(payload, secrets)
                json_valid = True
            except (TypeError, ValueError):
                payload = None
                json_valid = False

            retry_after = self._retry_after(response.headers.get("Retry-After"), received_at)
            base = dict(
                attempt=attempt, received_at=received_at, http_status=status,
                payload=payload, raw_text=raw_text, retry_after_seconds=retry_after,
            )
            if 200 <= status < 300:
                if not json_valid or not isinstance(payload, dict):
                    code = "invalid_json" if not json_valid else "invalid_payload"
                    attempts.append(RequestAttempt(**base, error_code=code))
                    raise FetchError(code, "Provider did not return a valid JSON object.", attempts) from None
                attempts.append(RequestAttempt(**base))
                return FetchResponse(
                    payload=payload, received_at=received_at, http_status=status, attempts=attempts,
                )

            retryable = status == 429 or 500 <= status < 600
            if not retryable:
                code = (
                    "redirect_refused" if 300 <= status < 400
                    else "authentication_failed" if status in (401, 403)
                    else "http_error"
                )
                attempts.append(RequestAttempt(**base, error_code=code))
                raise FetchError(code, "Provider returned a non-retryable HTTP response.", attempts) from None

            code = "rate_limited" if status == 429 else "server_error"
            if retry_after is not None and retry_after > self.max_retry_delay_seconds:
                attempts.append(RequestAttempt(**base, error_code="retry_deferred"))
                raise FetchError(
                    "rate_limited" if status == 429 else "retry_deferred",
                    "Provider requires a longer retry delay; collection deferred.", attempts,
                ) from None
            delay = max(self._backoff(attempt), retry_after or 0) if attempt < self.max_attempts else 0
            attempts.append(RequestAttempt(**base, error_code=code, retry_delay_seconds=delay))
            if attempt == self.max_attempts:
                raise FetchError(code, "Provider request failed after the configured attempts.", attempts) from None
            self.sleep(delay)

        # Constructor validates max_attempts; every loop path returns or raises.
        raise AssertionError("unreachable transport state")
