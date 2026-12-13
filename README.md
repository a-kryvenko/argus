# Argus Sunwatch

[Argus Sunwatch](https://argussun.com/) is a space-weather monitoring and
forecasting platform. Bring together live observations, forecast, impact intelligence for LEO satelites and Power Grids.

## Accuracy

[Accuracy Report](docs/accuracy/README.md), generated 12/05/2026.

## Demo mode

[Demo](https://argussun.com/demo) mode built around event of **19 January 2026 · G4 geomagnetic storm onset**. Event begins: 19 Jan 2026, 19:38 UTC.

## Observations sources

| Source | Observations used by Argus |
|---|---|
| **NOAA SWPC** | Live solar-wind speed, proton density and temperature, and IMF components from the real-time solar-wind feeds; estimated Kp, Ap derived from Kp, Kyoto Dst distributed by SWPC, and F10.7 radio flux. |
| **NASA OMNIWeb / OMNI 2** | Historical hourly solar-wind plasma, magnetic-field and geomagnetic data for backfilling and model evaluation. |
| **ACE/SWEPAM via NASA SPDF; SOHO/CELIAS Proton Monitor** | Additional historical plasma sources, aggregated to hourly values when filling gaps. |
| **GFZ** | Historical F10.7 radio flux. |
| **CelesTrak** | Observed F10.7 radio flux and published trailing 81-day means. |
| **SET SOLFSMY** | Published S10/M10/Y10 means, held at their latest available values for JB2008. |
| **SDO via Stanford JSOC** | Numerical near-real-time FITS: AIA 94, 131, 171, 193, 211, 304, 335 and 1600 Å, plus HMI line-of-sight magnetograms. PROSWIN uses the original AIA 171/211 Å pair. |
| **NSO GONG** | Solar magnetograms from the SWPC live feed and NSO archive, used to derive magnetic-field features for southward IMF forecasting. |
| **NOAA GOES** | Live EUV and X-ray background measurements from SWPC, with historical files from the NOAA archive. These support calibrated estimates of S10, M10 and Y10; those estimates are derived indices, not direct observations of the indices. |
| **SILSO** | Monthly sunspot numbers used as additional PROSWIN inputs. |

Clio collects and stores the configured observation feeds. The PROSWIN process
also maintains its own SILSO snapshot. Source priority, collection intervals and
backfill windows are defined in [the project configuration](configs/project.yaml).

## Forecasting

The configured forecasting pipeline uses the following models:

| Forecast | Model and inputs | Published output |
|---|---|---|
| **CME** | **ENLIL** | Coronal Mass Ejection forecast |
| **Solar-wind speed (`v`)** | **DLinear + PROSWIN**: hourly speed history combined with the official PROSWIN fold-1 model using AIA 171/211 Å images and physical features. Blend weights depend on lead time and were fitted on 2025 data. | Central speed forecast, q10/q90 intervals and speed-threshold probabilities. Missing PROSWIN predictions fall back to DLinear. |
| **Proton density (`n`)** | **DLinear + LightGBM**, using hourly n/v history and the native PROSWIN **speed forecast** as an additional input. | q10/q50/q90 density forecast.
| **Proton temperature (`T`)** | **LightGBM** with hourly T/n/v history and the PROSWIN speed forecast as an input (`argus-plasma-temperature-proswin-v1`). | Hourly q10/q50/q90 in K over +1…+96 h; without PROSWIN uses T/n/v history, then T-only if n/v is unavailable. |
| **Kp** | Calibrated classification models using solar-wind and geomagnetic history (`argus-kp-t-v2`). | Probabilities of exceeding Kp thresholds. |
| **Ap and Dst** | **LightGBM quantile regression**, using observation-history features (`argus-ap-q-v2`, `argus-dst-q-v2`). | q10/q50/q90 forecasts. |
| **Total IMF (`Bt`)** | **LightGBM classifiers with logistic probability calibration**, using hourly IMF/plasma history (`argus-bt-t-v3`). | Probabilities of Bt ≥ 5, 10 and 15 nT over +1…+24 hours. |
| **Southward IMF (`Bs`)** | Calibrated classification models using observation history and GONG magnetic features (`argus-bs-t-v2`). | Threshold probabilities for `Bs = max(−Bz, 0)`, rather than a signed Bz point forecast. |
| **Thermospheric density** | **JB2008**, driven by F10.7, calibrated S10/M10/Y10 and the geomagnetic temperature correction. Current operation holds observed drivers constant over the forecast horizon. | Atmospheric-density grids by time, altitude and location. |

## Explore the project

- [Open Argus Sunwatch](https://argussun.com/)
- [Usage help](https://argussun.com/help)
- [API documentation](https://argussun.com/api/v1/docs)
- [Development, configuration and deployment](README_DEPLOY.md)
- [Architecture and data flow diagrams](docs/architecture/README.md)
- [Forecast verification, model evaluation and MLflow](docs/forecast-workflows.md)
- [Forecast accuracy report](docs/accuracy/README.md)
- [Historical demo: event replay and dataset generation](docs/demo-mode.md)
- [Research data storage](docs/data-storage.md)

---

> Argus Sunwatch is an independently designed and developed project. I am responsible for the system architecture, scientific data pipelines, forecasting methodology and experiments, backend services, APIs, infrastructure, deployment, and web application.

---

Copyright (c) 2026 Andrii Kryvenko.
All Rights Reserved.

The source code is publicly available for inspection only.
No permission is granted to use, execute, modify, or
distribute this software without prior written authorization.

See [LICENSE](LICENSE) for details.
