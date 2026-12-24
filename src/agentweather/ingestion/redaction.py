"""Remove credentials from diagnostic and raw-response storage boundaries."""

import re
from urllib.parse import quote, quote_plus


def redact(value, secrets: tuple[str, ...] = ()):
    if isinstance(value, dict):
        return {
            redact(key, secrets): "[REDACTED]" if str(key).casefold() in {
                "appid", "token", "api_key", "authorization", "access_token",
                "openweather_api_key", "aqicn_api_token", "hopsworks_api_key", "groq_api_key",
            }
            else redact(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in sorted((item for item in secrets if item), key=len, reverse=True):
            for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
                value = value.replace(variant, "[REDACTED]")
        return re.sub(r"(?i)([?&](?:appid|token|api_key)=)[^&\s\"<>]+", r"\1[REDACTED]", value)
    return value
