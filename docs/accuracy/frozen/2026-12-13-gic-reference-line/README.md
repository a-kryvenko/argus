# Newport GIC storm replay

The 19 January 2026 onset window (18:00–21:00 UTC) reached a modelled
2.8176 A. The peak after T0 reached 8.6356 A at 10:17 UTC on 20 January.
The published demo reports modelled current on the 100 km reference line.
It draws on USGS Newport data archived by [INTERMAGNET](https://intermagnet.org/data_download).

| Replay hour | Latest available Kp | First future bin P(Kp ≥ 6) | Before calibration | ap q90 |
| --- | ---: | ---: | ---: | ---: |
| T+3 | 8⅓ | 2.18% | 3.10% | 48 |
| T+6 | 8⅔ | 3.87% | 5.05% | 48 |

The replay makes each Kp bin available one hour after its close.
The T+3 wind snapshot lacked speed and density and had northward Bz.
At T+6 it had 1035 km/s wind, 3.94 cm⁻³ density and +49.2 nT Bz.
The model assigned low storm probabilities even before calibration.

The research candidate blends 30% of the last available Kp when Kp ≥ 7 into
leads +1…3 h of the ordinal distribution. The 2025 selection and 2026
verification use the same ordinal model and matched prediction pairs. The
verification excludes the January demo period. [Brier and reliability results](persistence.json).

| Cohort | Kp ≥6 Brier, baseline → candidate | GIC ≥1 A Brier, baseline → candidate | GIC ≥1 A outcomes / matched pairs |
| --- | ---: | ---: | ---: |
| Jan–Sep 2025 | 0.011424 → 0.011342 | 0.003409 → 0.003398 | 51 / 14,542 |
| 2026 without the demo | 0.008741 → 0.008708 | 0.001053 → 0.001063 | 14 / 13,224 |
| January demo | — | 0.172920 → 0.169372 | 260 / 1,465 |

The candidate remains experimental. It worsened GIC Brier at 1 A and 2 A in
the 2026 verification. Only six matched 2026 GIC pairs activated the correction.
At a 20% warning cutoff, neither version issued a January warning at 1 A.
On the same 1,465 issue-window pairs, feeding the table observed Kp yielded
0.084406 Brier and current persistence yielded 0.178840.
[January scorecard and T+3 to T+24 inputs](january.json). Regenerate with the
`--demo-bundle` option and the corresponding replay snapshots.

Use `notebooks.workflows.revalidation.gic_kp_persistence` with the frozen
ordinal replay and Newport `NEW/quasi-def/PT1M/XYZF` HAPI CSVs. The file names in
the JSON specify UTC start dates. The cutoffs for the 2025 files are 1 April,
1 July and 1 October UTC, and for the 2026 files 1 April, 1 July and 17 September UTC.
Quasi-definitive data avoids discontinuities found in the 2026 adjusted archive.

## Extended screening table

The experimental table uses 66,922 complete Newport intervals from 2000–2024
and definitive [GFZ Kp](https://kp.gfz.de/en/data). It splits the upper band
into 6, 7 and 8+ and fits monotone exceedance rates. The Kp ≥8 band contains
46 intervals and 42 exceedances of 1 A. The 2025 selection favored a common
table over conditioning by six-hour UTC periods.

With observed Kp, 2026 Brier at 1 A improved from 0.001844 to 0.000863.
With forecast Kp, Brier moved from 0.003409 to 0.003454 in 2025 and
from 0.001053 to 0.001049 in 2026. The table remains experimental.
[Extended table, archive checksums and paired scores](extended-table.json).

Reproduce with `notebooks.workflows.revalidation.gic_extended_table`.
Use INTERMAGNET definitive annual CSVs for 2000–2023 and quasi-definitive for 2024.

## Direct L1 forecast

The 1–6 hour experiment uses native L1 coupling, southward field and pressure,
plus the last modelled Newport current and its 30-minute peak. It was fit on
96,790 pairs from 2017–2024. At 1 A, Brier moved from 0.004157 to 0.003488
in 2025 and from 0.001707 to 0.001688 in 2026. There were 19 and 6 positive
pairs respectively, and the 2025 Brier at 2 A worsened. The forecast remains
experimental. [Paired scores, reliability and input checksums](direct-l1.json).

Reproduce with `notebooks.workflows.revalidation.gic_direct_l1` using the
short-lead archive files listed in the JSON and the same Newport holdouts.

The [later 2026 holdout](late-2026.md) compares the frozen direct model to both baselines at a fixed warning cutoff.

The [error analysis and Newport event catalogue](error-analysis.md) cover the six warning errors and historical current exceedances.

The published current definition remains the uniform-ground reference line.
A layered or measured ground model needs a specified line location and a refit
of the current-exceedance models. [NOAA geoelectric field models](https://www.spaceweather.gov/products/geoelectric-field-models-1-minute).
