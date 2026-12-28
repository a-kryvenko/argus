# Solar-wind speed accuracy

`argus-plasma-speed-coronablend-2026-v1` at +1…+120 h, without the CME correction. Retrospective hourly replay against NASA OMNI through 23 November 2026. [Validation methodology](../../METHODOLOGY.md) · [Training protocol](../../reach/plasma/notes.md)

![Speed MAE by lead for CoronaBlend v1 and DLinear + PROSWIN v3, January–June and July–November 2026](speed_mae.svg)

MAE in km/s on the same hours. The previous model is replayed with an hourly PROSWIN forecast. The 95% interval of the change uses seven-day blocks.

| Lead | 2026, previous → new | Change | July–November, previous → new | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1 h | 13.4 → 13.1 | −0.3 [−0.4; −0.2] | 12.1 → 11.8 | −0.3 [−0.5; −0.2] |
| 6 h | 26.3 → 25.0 | −1.3 [−1.8; −0.8] | 24.9 → 23.3 | −1.6 [−2.5; −0.7] |
| 12 h | 37.6 → 34.5 | −3.1 [−4.2; −2.0] | 36.4 → 33.1 | −3.4 [−5.3; −1.6] |
| 24 h | 52.2 → 48.0 | −4.3 [−6.0; −2.7] | 50.1 → 45.3 | −4.8 [−7.9; −2.0] |
| 48 h | 59.5 → 55.0 | −4.5 [−7.3; −1.8] | 53.5 → 49.4 | −4.1 [−9.3; +0.5] |
| 72 h | 59.6 → 55.8 | −3.9 [−6.9; −1.0] | 52.4 → 48.8 | −3.6 [−8.8; +1.4] |
| 96 h | 64.6 → 59.3 | −5.3 [−9.2; −1.9] | 58.5 → 53.4 | −5.0 [−11.7; +0.9] |

[MAE by lead and year](mae_by_lead.csv) · [API metrics snapshot](metrics.json) · [PROSWIN from July by image hour](proswin_from_july.csv) · [Provenance](provenance.json) · [PNG](speed_mae.png)

Limitations:

- The L1 and GONG feature set was chosen after research scored it on 2025 and January–June 2026. July–November was not used for any model choice.
- Inputs are science OMNI, archived AIA images and GONG maps with assumed delays of two and six hours. Live feeds may score differently.
- From July 2026 PROSWIN comes from the deployed runtime. On 57 hours from July 2025 to June 2026 it averaged 16 km/s above the published forecasts the model was fitted on, with a correlation of 0.98 and similar MAE (65 against 68 km/s). [Hours](proswin_runtime_parity.csv)
- Gaps, mostly in OMNI speed, leave no PROSWIN forecast for 62% of August and 47% of September image hours. Those hours use the fallback.
- Training uses one GONG map a day. The service uses the latest one.
