# Synthetic historical archive

This archive contains 72 artificially generated hourly scenarios and one exact
repeated event, from 12 November 2026 07:00 UTC through 15 November 2026 06:00 UTC.
The values are not real Karachi weather, pollutant measurements or provider data.
Do not use these fixtures for real model training, evaluation or public reporting.

The manifest labels the archive `synthetic_test_archive`, so the importer fixes
its output mode to `fixtures`. Availability is explicitly five minutes after each
measurement. Every canonical field declares its units, including synthetic US AQI.

`rain_probability` is deliberately 0.99 regardless of the synthetic rain total.
Target creation must derive a rain/no-rain event from observed precipitation,
not shift this supplied probability into a truth label. The repeated first event
verifies that import retries do not create duplicate hourly observations.
