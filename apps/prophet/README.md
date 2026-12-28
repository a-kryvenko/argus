# Prophet

Publishes forecasts from saved Clio inputs. Cron commands calculate; HTTP serves stored releases.

## Dataflow

- **Input:** Observations, original solar files and event catalogs from Clio; configured model artifacts.
- **Output:** Versioned forecasts, density/reference grids, verification results and publication status over HTTP to API and Intelligence.

[DATA_FLOWS.md](DATA_FLOWS.md).

## Products

| Product | Output |
| --- | --- |
| `solar-wind-events` | CME arrivals, conditional speed scenarios and L1 event context |
| `solar-wind-speed` | Speed quantiles and threshold probabilities |
| `solar-wind-density` | Density quantiles |
| `solar-wind-temperature` | Temperature quantiles |
| `geomagnetic-activity` | Kp probabilities and three-hour ap quantiles from one model, +1…48 h |
| `dst` | Dst quantiles |
| `hmf` | Total/southward IMF probabilities |
| `atmospheric-density` | Density grid; JB2008 model background |

Generation requires private `forecast-core` and configured models.
`cme_arrival.model` selects the shared arrival adapter for event and speed forecasts. `argus-cme-arrival-enlil-v1` passes through ENLIL arrival times; it is not a locally trained arrival model. Clio supplies external predictions; Prophet selects versions and forms forecast statuses.
`solar-radiation` prepares daily F10.7 values from stored hours.
[Registry](../../configs/models_registry.yaml) · [Scheduler](src/prophet/scheduler.py).

Products publish independently; failures retain the previous release.
Cron runs events and summary every five minutes and the other products hourly at :10 in one `generation regular` job.
A competing writer waits up to 45 seconds. Stopping the worker terminates calculations immediately; unfinished runs are marked `interrupted`.
The hourly Kp/ap, plasma density, temperature and HMF models use Clio's normalized history. Fast L1 checks once a minute using Clio's `/observations/operational` wind and hourly Kp/Dst.
Verification runs daily at 01:30 UTC and processes incomplete releases from mature UTC issue days, oldest first. At that time the latest mature issue day is six days earlier. The worker prepares rolling statistics at startup and hourly at :40 using `prophet.verification_days` (30 days).
Verification uses normalized hourly observations. Reports from minute-derived observations are retained, and rolling statistics prefer hourly reports for each model.

Prophet prepares calibrated GOES indices, reads PROSWIN predictions and turns the latest GONG map into
coronal-hole wind descriptors before freezing the input snapshot. PROSWIN needs `data/models/proswin-ensemble-nrt-v1`.

## HTTP

All routes use GET. Routes under `/internal/v1` require the bearer token from `FORECASTS_SERVICE_TOKEN`.

| Route | Result |
| --- | --- |
| `/internal/v1/forecasts/{product}/latest` | Latest immutable release with artifacts |
| `/internal/v1/forecasts/{product}/releases/{id}` | Release by UUID |
| `/internal/v1/public-forecasts/{product}` | Prepared forecast |
| `/internal/v1/public-forecast-metrics/{product}` | Model evaluation report |
| `/internal/v1/forecasts/{product}/verification` | Rolling verification against observations |
| `/internal/v1/forecasts/status` | Current releases and latest generation attempts for dashboard monitoring |
| `/internal/v1/summary` | Prepared summary from `data/prophet/summary/latest.json` with public S3 graphics |
| `/health/ready` | Service configuration and storage readiness |

[Setup](../../README_DEPLOY.md#local-development) · [Commands](../../docs/commands.md#prophet) · [Solar events](../../docs/solar-wind-events.md)

Forecasts and verification history are retained. Hourly `cleanup --apply` removes
input snapshots, provenance and errors after 7 days. Snapshot file entries contain
metadata only. `cleanup` previews the affected run count.
