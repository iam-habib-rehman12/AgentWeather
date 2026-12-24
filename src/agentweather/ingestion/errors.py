"""Public-safe provider errors; never display raw request exception messages."""

from agentweather.ingestion.models import RequestAttempt


class FetchError(Exception):
    def __init__(self, code: str, message: str, attempts: list[RequestAttempt] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.attempts = attempts or []


class ParseError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

