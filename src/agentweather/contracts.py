"""Common data contracts. Provider normalization belongs to Module 2."""

from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from agentweather.metrics import FORECAST_HORIZON_HOURS, METRIC_SPECS, Metric

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
NonnegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Percentage = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Direction = Annotated[float, Field(ge=0, lt=360, allow_inf_nan=False)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class HourlyObservation(Contract):
    """An aligned UTC observation; None means unknown, not a measured zero.

    AQI is on the US EPA scale. OpenWeather's 1-5 category must remain in
    the raw data or be stored separately; it cannot populate aqi unchanged.
    The collector must verify/convert the provider's AQI standard.
    Precipitation is the total in the hour ending at observed_at, so it
    does not include measurements from after the feature timestamp.
    """

    city: str = Field(min_length=1)
    observed_at: AwareDatetime
    aqi: NonnegativeFloat | None = None
    aqi_standard: Literal["US_EPA"] = "US_EPA"
    temperature_c: FiniteFloat | None = None
    precipitation_mm: NonnegativeFloat | None = None
    rain_probability: Probability | None = None
    humidity_pct: Percentage | None = None
    uv_index: NonnegativeFloat | None = None
    wind_speed_mps: NonnegativeFloat | None = None
    wind_direction_deg: Direction | None = None
    # Per-metric provider name for auditable source fusion.
    sources: dict[Metric, str] = Field(default_factory=dict)

    @field_validator("observed_at")
    @classmethod
    def utc_hour(cls, value: datetime) -> datetime:
        value = value.astimezone(timezone.utc)
        if value.minute or value.second or value.microsecond:
            raise ValueError("must be aligned to the start of a UTC hour")
        return value


class ForecastRecord(Contract):
    """One model output in the Forecast Ledger.

    A model learns y(t+24h) from features at t. Predicting the newest 24
    hourly feature rows therefore fills the next 24 hourly valid times.
    issued_at records when the run occurred, not when the features occurred.
    """

    run_id: str = Field(min_length=1)
    city: str = Field(min_length=1)
    issued_at: AwareDatetime
    feature_timestamp: AwareDatetime
    valid_at: AwareDatetime
    metric: Metric
    value: FiniteFloat
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)

    @field_validator("issued_at", "feature_timestamp", "valid_at")
    @classmethod
    def utc_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def valid_forecast(self) -> "ForecastRecord":
        for value in (self.feature_timestamp, self.valid_at):
            if value.minute or value.second or value.microsecond:
                raise ValueError("feature_timestamp and valid_at must be UTC hour boundaries")
        if self.feature_timestamp > self.issued_at:
            raise ValueError("features must not come from after forecast issuance")
        if self.valid_at != self.feature_timestamp + timedelta(hours=FORECAST_HORIZON_HOURS):
            raise ValueError("valid_at must be exactly 24 hours after feature_timestamp")
        if self.valid_at <= self.issued_at:
            raise ValueError("forecast valid_at must be in the future at issuance")
        spec = METRIC_SPECS[self.metric]
        if spec.minimum is not None and self.value < spec.minimum:
            raise ValueError(f"{self.metric.value} must be at least {spec.minimum}")
        if spec.maximum is not None:
            exceeds = self.value >= spec.maximum if spec.maximum_exclusive else self.value > spec.maximum
            if exceeds:
                operator = "less than" if spec.maximum_exclusive else "at most"
                raise ValueError(f"{self.metric.value} must be {operator} {spec.maximum}")
        return self

