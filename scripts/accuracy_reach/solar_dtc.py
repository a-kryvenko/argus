"""Score the persisted internal JB2008 DTC input against the SET reference, Kelvin."""

import numpy as np
import pandas as pd
from forecast_core.models.jb2008_drivers import (
    AP_LAG,
    DriverDataUnavailable,
    causal_dtc,
)
from solar_common import STORE, WORK, OUT, STOP, HOURS
from solar_atmosphere import measurements


def dtc_forecasts(leads: tuple[int, ...] = HOURS) -> pd.DataFrame:
    source = pd.read_csv(STORE / "DTCFILE.TXT", sep=r"\s+", header=None)
    if source.shape[1] != 27 or set(source[0]) != {"DTC"}:
        raise ValueError("Unexpected DTC format")
    dates = pd.to_datetime(
        source[1].astype(str) + source[2].astype(str).str.zfill(3),
        format="%Y%j",
        utc=True,
    )
    ref = pd.Series(
        source.iloc[:, 3:27].to_numpy().ravel(),
        index=np.repeat(dates, 24)
        + pd.to_timedelta(np.tile(np.arange(24), len(dates)), unit="h"),
    )
    ref = ref.where(ref.between(0, 2000))
    rows = []
    for y in (2024, 2025, 2026):
        start = pd.Timestamp(f"{y}-01-01", tz="UTC")
        end = min(pd.Timestamp(f"{y + 1}-01-01", tz="UTC"), STOP)
        data = measurements(y)
        dst = data[data.metric.eq("dst")].set_index("observed_at").value
        ap = data[data.metric.eq("ap")].set_index("observed_at").value
        for issue in pd.date_range(start, end, freq="6h", inclusive="left"):
            # Native issue snapshot: last closed Dst bin and 167 preceding hours.
            end_dst = dst.asof(issue - pd.Timedelta(hours=1))
            idx = dst.index.asof(issue - pd.Timedelta(hours=1))
            if (
                not np.isfinite(end_dst)
                or pd.isna(idx)
                or issue - idx > pd.Timedelta(hours=3)
            ):
                continue
            hours = pd.date_range(idx - pd.Timedelta(hours=167), idx, freq="h")
            hourly = dst.reindex(hours)
            lagged = ap.reindex(
                hours - AP_LAG, method="ffill", tolerance=pd.Timedelta(hours=3)
            )
            lagged.index = hours
            invalid = np.flatnonzero(~(np.isfinite(hourly) & np.isfinite(lagged)))
            offset = int(invalid[-1] + 1) if len(invalid) else 0
            try:
                value = causal_dtc(hourly.iloc[offset:], lagged.iloc[offset:]).iloc[-1]
            except DriverDataUnavailable:
                continue
            for h in leads:
                valid = issue + pd.Timedelta(hours=h)
                truth = ref.get(valid, np.nan)
                if (
                    valid < end
                    and np.isfinite(truth)
                    and (y < 2026 or valid.floor("D") + pd.Timedelta(days=46) < STOP)
                ):
                    rows.append(
                        dict(
                            year=y,
                            issue_time=issue,
                            valid_time=valid,
                            lead_hours=h,
                            prediction=value,
                            truth=truth,
                        )
                    )
    return pd.DataFrame(rows)


def run() -> None:
    frame = dtc_forecasts()
    frame.to_parquet(WORK / "dtc_diagnostic.parquet", index=False)
    result = []
    for (y, h), p in frame.groupby(["year", "lead_hours"]):
        err = p.prediction - p.truth
        result.append(
            dict(
                year=y,
                lead_hours=h,
                n=len(p),
                first_valid=p.valid_time.min(),
                last_valid=p.valid_time.max(),
                mae_kelvin=err.abs().mean(),
                rmse_kelvin=np.sqrt((err**2).mean()),
                bias_kelvin=err.mean(),
            )
        )
    pd.DataFrame(result).to_csv(
        OUT / "dtc_driver_scores.csv", index=False, float_format="%.7g"
    )


if __name__ == "__main__":
    run()
