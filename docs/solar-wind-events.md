# Solar event forecasts

UI: `/conditions/solar-events`. API paths below omit the proxy's `/api/v1` prefix.

| Product | Output |
| --- | --- |
| `/forecasts/solar-wind-events` | CME arrivals and L1 compression candidates |
| `/forecasts/solar-wind-speed` | Background quantiles plus conditional nominal/early/late CME speed scenarios |

HSS and DBEM forecasts are disabled. CME scenarios are not quantiles or calibrated
impact probabilities. Missing inputs mean unavailable context; compression alone
does not establish CME attribution. Unsupported multi-CME speed cases retain their
arrival forecasts and state the exclusion.

## Dataflow

Clio keeps the latest successful JSON response per DONKI endpoint in private S3.
Prophet verifies each SHA-256, counts records, parses events, merges ENLIL predictions by simulation
and freezes the resulting inputs for each release. Models live in `forecast-core`.

## Operation

Deploy Prophet with the matching `forecast-core` and read access to Clio’s private originals.

The approved CME model ships inside the private wheel/Prophet image; changing it
requires rebuilding Prophet. Optional `data/models/<model>.joblib` overrides must
match the registry SHA256. Missing inputs or a mismatched model disable the outlook.
Speed scenarios and baseline share one saved artifact; API never joins forecasts
from different releases.

## Validation limits

Train through 2024, select/calibrate in 2025, evaluate frozen models in 2026.
Historical 2026 results are retrospective, not blind holdouts. Archive modification
times are availability proxies, not original publication receipts. Numerical-profile
corrections fitted on 2025 are ineligible under this protocol; representative
pre-2025 compact profiles are still needed. Ambient/HSS peaks and overlapping windows
must not be reported as independent CME detection scores.
