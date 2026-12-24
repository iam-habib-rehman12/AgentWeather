"""Validated configuration shared by each independently runnable module."""

from pathlib import Path
import re
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment variables override .env, which overrides Karachi defaults.

    Relative paths and the default .env resolve from the working directory.
    SecretStr prevents accidental plaintext display in representations.
    """

    model_config = SettingsConfigDict(
        env_prefix="AGENTWEATHER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    city: str = Field(default="Karachi", min_length=1)
    latitude: float = Field(default=24.8607, ge=-90, le=90, allow_inf_nan=False)
    longitude: float = Field(default=67.0011, ge=-180, le=180, allow_inf_nan=False)
    timezone: str = "Asia/Karachi"
    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    request_timeout_seconds: float = Field(default=10, gt=0, le=60, allow_inf_nan=False)
    request_max_attempts: int = Field(default=3, ge=1, le=5)
    request_backoff_seconds: float = Field(default=1, ge=0, le=30, allow_inf_nan=False)
    request_max_retry_delay_seconds: float = Field(default=30, ge=0, le=60, allow_inf_nan=False)
    source_max_age_seconds: float = Field(default=10800, gt=0, allow_inf_nan=False)
    max_station_distance_km: float = Field(default=50, gt=0, allow_inf_nan=False)
    aqicn_station_id: int | None = Field(default=None, gt=0)
    aqicn_aqi_standard: Literal["UNVERIFIED", "US_EPA"] = "UNVERIFIED"
    feature_max_carry_hours: float = Field(default=2, ge=0, le=24, allow_inf_nan=False)
    feature_max_grid_hours: int = Field(default=8784, ge=1, le=87840)
    rain_event_threshold_mm: float = Field(default=0, ge=0, allow_inf_nan=False)

    openweather_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENWEATHER_API_KEY"
    )
    aqicn_api_token: SecretStr | None = Field(
        default=None, validation_alias="AQICN_API_TOKEN"
    )
    hopsworks_api_key: SecretStr | None = Field(
        default=None, validation_alias="HOPSWORKS_API_KEY"
    )
    hopsworks_project: str | None = Field(
        default=None, validation_alias="HOPSWORKS_PROJECT"
    )
    hopsworks_host: str = "c.app.hopsworks.ai"
    hopsworks_read_timeout_seconds: float = Field(default=60, ge=1, le=60, allow_inf_nan=False)
    feature_store_prefix: str = "agentweather"
    feature_store_version: int = Field(default=1, ge=1, le=999)
    groq_api_key: SecretStr | None = Field(default=None, validation_alias="GROQ_API_KEY")
    groq_model: str = "llama-3.3-70b-versatile"

    @field_validator("city", "timezone", "hopsworks_host", "groq_model", mode="before")
    @classmethod
    def nonempty_text(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("must not be blank")
        return value

    @field_validator(
        "openweather_api_key",
        "aqicn_api_token",
        "hopsworks_api_key",
        "groq_api_key",
        "hopsworks_project",
        mode="before",
    )
    @classmethod
    def blank_means_missing(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("must be a valid IANA timezone, e.g. Asia/Karachi") from exc
        return value

    @field_validator("feature_store_prefix")
    @classmethod
    def valid_store_prefix(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,24}", value):
            raise ValueError("must be a lowercase identifier of at most 25 characters")
        return value

    @model_validator(mode="after")
    def coordinates_match_city_override(self) -> "Settings":
        # A renamed city must not silently keep Karachi's coordinates.
        if self.city.casefold() != "karachi":
            if not {"latitude", "longitude"}.issubset(self.model_fields_set):
                raise ValueError("set both latitude and longitude when changing city")
            if (self.latitude, self.longitude) == (24.8607, 67.0011):
                raise ValueError("a different city must not retain the default Karachi coordinates")
        return self

    def missing_credentials(self, service: str) -> list[str]:
        """Report variable names only; this does not contact a provider."""
        fields = {
            "ingestion": (
                ("OPENWEATHER_API_KEY", self.openweather_api_key),
                ("AQICN_API_TOKEN", self.aqicn_api_token),
            ),
            "hopsworks": (
                ("HOPSWORKS_API_KEY", self.hopsworks_api_key),
                ("HOPSWORKS_PROJECT", self.hopsworks_project),
            ),
            "llm": (("GROQ_API_KEY", self.groq_api_key),),
        }
        if service not in fields:
            raise ValueError(f"unknown service: {service}")
        return [name for name, value in fields[service] if value is None]

