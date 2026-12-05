# General Accuracy Report

Each comparison scores Argus and the archived forecasts on the same targets at each lead. The 2026 cutoff is 4 December UTC or earlier, depending on the dataset. [Methodology](METHODOLOGY.md)

[Solar wind](#solar-wind) · [Geomagnetic activity](#geomagnetic-activity-and-magnetic-field) · [Solar flux](#solar-flux) · [Thermosphere and CME](#thermosphere-and-cme-arrivals) · [L1 updates](#updates-after-a-detected-l1-front)

## Solar wind

![Solar wind speed, MAE (km/s) against lead hours for 2024, 2025 and 2026](reach/wind_speed_mae_by_year.png)

[CSV](reach/plasma/speed_curve.csv)

![Proton density, MAE (cm⁻³) against lead hours for 2024, 2025 and 2026](reach/figures/n.png)

[CSV](reach/plasma/other_hourly_curves.csv) · `target=n`

![Proton temperature, MAE (kK) against lead hours for 2024, 2025 and 2026](reach/figures/t.png)

[CSV](reach/plasma/other_hourly_curves.csv) · `target=t`

### Speed exceedance probabilities

![Wind speed ≥ 450 km/s, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/v450.png)

[CSV](reach/plasma/other_hourly_curves.csv) · `target=v450`

![Wind speed ≥ 500 km/s, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/v500.png)

[CSV](reach/plasma/other_hourly_curves.csv) · `target=v500`

![Wind speed ≥ 600 km/s, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/v600.png)

[CSV](reach/plasma/other_hourly_curves.csv) · `target=v600`

## Geomagnetic activity and magnetic field

NOAA ap is derived from its Kp forecast.

![Kp index, MAE (Kp points) against lead hours for 2024, 2025 and 2026](reach/figures/kp.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=kp`

![ap index, MAE (ap units) against lead hours for 2024, 2025 and 2026](reach/figures/ap.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=ap`

![Dst index, MAE (nT) against lead hours for 2024, 2025 and 2026](reach/figures/dst.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=dst`

![Dst index, MAE (nT) against lead hours for 2024, 2025 and 2026](reach/figures/dst_livedst.png)

[CSV](reach/geomag/livedst_curve.csv)

LiveDst reaches +5 h at the hourly cutoffs. NOAA Geospace forecasts Dst about 30–60 minutes ahead. [NOAA Geospace](https://www.spaceweather.gov/products/geospace-geomagnetic-activity-plot)

![Kp ≥ 5, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/kp5.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=kp5`

![Total field ≥ 10 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/bt10.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=bt10`

![Southward field ≥ 5 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/bs5.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=bs5`

<details>
<summary>Other Kp, Bt and Bs thresholds</summary>

![Kp ≥ 4, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/kp4.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=kp4`

![Kp ≥ 6, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/kp6.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=kp6`

![Total field ≥ 5 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/bt5.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=bt5`

![Total field ≥ 15 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/bt15.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=bt15`

![Southward field ≥ 10 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/bs10.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=bs10`

![Southward field ≥ 15 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/bs15.png)

[CSV](reach/geomag/hourly_curves.csv) · `target=bs15`

</details>

## Solar flux

![F10.7 solar flux, MAE (sfu) against lead hours for 2024, 2025 and 2026](reach/figures/f107.png)

[CSV](reach/solar/f107_cls_curve.csv)

The 2024 three-way comparison starts with the 31 May target. Each date has one observed flux. [Full Argus–NOAA sample (CSV)](reach/solar/curves.csv) · `target=f107`

## Thermosphere and CME arrivals

![Thermospheric density, MAE (10⁻¹³ kg/m³) against lead hours for 2024, 2025 and 2026](reach/figures/atmos.png)

[CSV](reach/solar/curves.csv) · `target=atmos`

At +43 h there are 8 matched orbital samples in 2024, 1 in 2025 and 0 in 2026. Paired coverage ends there.

![CME arrival time, MAE (hours) against lead hours for 2024, 2025 and 2026](reach/figures/eta.png)

[CSV](reach/cme/hourly_scores.csv)

Lead is measured back from the observed CME arrival. Some long-lead scores cover only one or two arrivals.

## Updates after a detected L1 front

Lead runs from first detection to the start of the target interval. Points mark the upper edge of each one-hour bin.

![L1 update · Wind speed, MAE (km/s) against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_v.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=v, threshold=0`

![L1 update · Kp, MAE (Kp points) against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_kp.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=kp, threshold=0`

![L1 update · ap, MAE (ap units) against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_ap.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=ap, threshold=0`

![L1 update · Total field ≥ 10 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_bt10.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=bt, threshold=10`

![L1 update · Southward field ≥ 5 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_bs5.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=bs, threshold=5`

### Other thresholds at first detection

![L1 update · Kp ≥ 4, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_kp4.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=kp, threshold=4`

![L1 update · Kp ≥ 5, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_kp5.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=kp, threshold=5`

![L1 update · Kp ≥ 6, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_kp6.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=kp, threshold=6`

![L1 update · Total field ≥ 5 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_bt5.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=bt, threshold=5`

![L1 update · Total field ≥ 15 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_bt15.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=bt, threshold=15`

![L1 update · Southward field ≥ 10 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_bs10.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=bs, threshold=10`

![L1 update · Southward field ≥ 15 nT, Brier score against lead hours for 2024, 2025 and 2026](reach/figures/fast_0_bs15.png)

[CSV](reach/fast_l1/lead_bands.csv) · `stage=0, target=bs, threshold=15`
