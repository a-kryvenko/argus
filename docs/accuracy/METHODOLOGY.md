# Forecast verification methodology

[Results](README.md) · [Scores at eight forecast leads](reach/horizons.csv)

## Annual tests

| Training, selection and calibration through | Test period (UTC) |
| --- | --- |
| December 2023 | January–December 2024 |
| December 2024 | January–December 2025 |
| December 2025 | 1 January–4 December 2026, subject to archive coverage |

Argus forecasts are retrospective reconstructions. The main hourly models use data from 2011, with January–September of the last development year for model selection and October–December for calibration. Some model families had already been studied on part of 2026. Revised OMNI inputs are treated as available when their averaging interval closes. [Plasma training counts](reach/plasma/development_support.csv) · [Geomagnetic training counts](reach/geomag/development.csv)

## Targets and matching

Both the issue and the complete target interval must fall in the test year. Lead runs from the Argus decision time to the start of the target interval. At each lead, comparisons use the same observations and the latest eligible archived forecasts available by that decision time. Argus-only scores use all eligible targets. Sample counts can differ across leads and years.

- **Solar wind and magnetic field.** Hourly OMNI observations verify the forecasts. The speed curve includes the CME correction. The 2024 test excludes PROSWIN because its encoder trained through June 2024. Later speed tests assume each PROSWIN forecast is ready two hours after its image. NOAA WSA–ENLIL runs become eligible at the later of the S3 timestamp and the rounded-up hour two hours after model creation. ENLIL supplies single-fluid temperature against observed proton temperature. Scheduled Bt and Bs use the hourly mean vector. Triggered forecasts average minute-level field magnitudes and southward components. [Plasma protocol](reach/plasma/notes.md) · [ENLIL inputs](reach/enlil_sources.json)
- **Kp and ap.** Each GFZ three-hour interval contributes once per lead through +48 h. NOAA Kp comes from the latest eligible SWPC bulletin up to 24 h old. The GFZ conversion table gives the corresponding ap. [Geomagnetic protocol](reach/geomag/README.md)
- **Dst.** The Argus median and LiveDst mean are scored against the same hourly OMNI Dst. LiveDst runs at 45 minutes past the hour. Allowing its use from the next whole hour gives matched leads of +1 to +5 h. NOAA Geospace gives around 30–60 minutes of advance warning. [LiveDst pairs](reach/geomag/livedst_curve.csv) · [NOAA Geospace](https://www.spaceweather.gov/products/geospace-geomagnetic-activity-plot)
- **F10.7.** Each lead is measured to 00:00 UTC of the target date. Argus, NOAA and CNES/CLS share one daily Penticton observation. NOAA uses the latest eligible daily, weekly or 45-day bulletin. CLS uses unadjusted flux and the later of file creation and FTP modification. CLS files whose creation date differs from their nominal date are excluded. [Three-way comparison](reach/solar/f107_cls_curve.csv) · [Solar protocol](reach/solar/README.md)
- **Thermospheric density.** JB2008 holds its drivers fixed at issue. NOAA WAM-IPE is interpolated to the same GRACE-FO orbital measurements at six-hour intervals. Observations end on 30 April 2026. Publication delay leaves no +48 h NOAA pairs. [Orbital density pairs](reach/solar/density_paired.csv)
- **L1 updates.** Detection assumes a 15-minute delay after each input minute closes. The latest eligible trigger per target and update stage determines the forecast. Plots group actual leads to target start into one-hour bins. Kp/ap includes the scheduled fallback. [Lead counts](reach/fast_l1/lead_bands.csv)
- **CME arrival time.** Each confirmed arrival counts once. The cutoff is the observed arrival minus the lead. Only arrivals with an eligible DONKI estimate for Argus and a NOAA/SWPC submission on the NASA Earth Scoreboard enter the paired MAE. [Arrival cases](reach/cme/arrival_cases.csv)

## Scores

MAE is mean absolute error. The Brier score averages squared differences between forecast probabilities and observed 0/1 outcomes. Deterministic threshold forecasts supply probabilities of zero or one. A negative paired loss difference favors Argus. Where reported, 95% intervals resample paired cases in groups. Scheduled wind and geomagnetic comparisons use 4,000 draws of seven-day blocks or whole storm events. F10.7 and orbital density use 2,000 draws of seven-day blocks starting on 1 January. Fast wind and CME timing use calendar weeks.

Rebuild the report from the scored CSVs at the repository root with `notebooks/.venv/bin/python -m notebooks.workflows.accuracy_reach.report`.
