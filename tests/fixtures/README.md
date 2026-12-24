# Module 2 synthetic provider fixtures

These JSON files are **synthetic test data**, authored to exercise the documented
OpenWeather and AQICN response formats. They are not API downloads, historical
weather observations, verified Karachi station readings or model training data.

All three examples represent `2026-11-16T07:00:00Z` (`12:00` in Karachi). The
station identity and pollutant readings are invented for parsing checks. The
fixtures contain no API keys or authentication tokens.

- `openweather_weather.json`: metric-unit current weather with a rain-rate field.
- `openweather_air.json`: pollutant concentrations in µg/m³ and OpenWeather's
  ordinal air-quality category.
- `aqicn.json`: a station feed with individual pollutant AQI values, attribution,
  coordinates and an explicitly offset local observation timestamp.

Use these only for offline demonstrations and automated tests. Live collection
must use configured credentials and retain provider provenance.

