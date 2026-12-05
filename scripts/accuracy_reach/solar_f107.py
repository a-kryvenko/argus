"""Refit the existing F10.7 family and pair daily target dates to issued forecasts."""

from collections import defaultdict
from bisect import bisect_right
import json
import re
import subprocess
import sys
import numpy as np
import pandas as pd
import solar_f107_fit as fit
from solar_common import ROOT, STORE, WORK, OUT, STOP, HOURS, summarize, paired_interval

sys.path.insert(0, str(ROOT / "apps/prophet/src"))
from prophet.services.generation.f107 import DailyF107Forecaster


def nearby_day(token: str, origin: pd.Timestamp) -> pd.Timestamp:
    candidates = [origin + pd.Timedelta(days=shift) for shift in range(-5, 9)]
    return next(
        (day for day in candidates if day.strftime("%d %b") == token.zfill(6)), pd.NaT
    )


def archives() -> tuple[list, dict]:
    observations = []
    forecasts = defaultdict(list)
    for path in sorted((STORE / "rsga").glob("*.txt")):
        text = path.read_text(errors="replace")
        stamp = re.search(r"^:Issued:\s+(.+?) UTC", text, re.M)
        if not stamp:
            continue
        issued = pd.to_datetime(stamp[1], format="%Y %b %d %H%M", utc=True)
        day = issued.normalize()
        section = text.partition("Penticton 10.7 cm Flux")[2].split(
            "Geomagnetic A Indices"
        )[0]
        obs = re.search(r"Observed\s+(\d{1,2} \w{3})\s+(\d+)", section)
        observed = nearby_day(obs[1], day) if obs else pd.NaT
        if pd.notna(observed) and observed <= issued and 40 <= int(obs[2]) <= 500:
            observations.append((issued, observed, float(obs[2])))
        fc = re.search(
            r"Predicted\s+(\d{1,2} \w{3})\s*-\s*(\d{1,2} \w{3})\s+(\d+)\s*/\s*(\d+)\s*/\s*(\d+)",
            section,
        )
        first = nearby_day(fc[1], day) if fc else pd.NaT
        if pd.notna(first) and nearby_day(fc[2], day) == first + pd.Timedelta(days=2):
            for k, value in enumerate(fc.groups()[2:]):
                if 40 <= int(value) <= 500:
                    forecasts[first + pd.Timedelta(days=k)].append(
                        (issued, "RSGA", float(value))
                    )
    for row in json.loads((STORE / "weekly/issue_times.json").read_text()):
        if "sha256" not in row:
            continue
        path = STORE / "weekly" / row["name"]
        txt = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"], capture_output=True, check=True
        ).stdout.decode(errors="replace")
        day = pd.Timestamp(row["issue_date"], tz="UTC")
        section = re.search(
            r"Date\s+10\.7cm\s+A Index\s+Kp Index\s+Date\s+10\.7cm\s+A Index\s+Kp Index(.*?)(?:SWPC PRF|\f)",
            txt,
            re.S | re.I,
        )
        if not section:
            continue
        block = []
        for line in section[1].splitlines():
            tokens = re.findall(
                r"(?:^|\s{2,})(\d{1,2})(?:\s+([A-Za-z]{3}))?\s+(\d{2,3})\s+\d+\s+\d(?=\s|$)",
                line,
            )
            if tokens:
                block.append(tokens)
        if len(block) != 14 or sum(map(len, block)) != 27:
            continue
        for i, tokens in enumerate(block):
            for j, (d, m, value) in enumerate(tokens):
                target = day + pd.Timedelta(days=i + 14 * j)
                if target.day != int(d) or (m and target.strftime("%b") != m):
                    raise ValueError(
                        f"Unexpected weekly target {path} {target} {tokens}"
                    )
                forecasts[target].append(
                    (pd.Timestamp(row["modified"]), "PRF", float(value))
                )
    for path in sorted((STORE / "fortyfive").glob("45_day_forecast_*.json")):
        obj = json.loads(path.read_text())
        issued = pd.Timestamp(obj["issued"])
        if obj["units"]["f107"] != "sfu":
            raise ValueError(f"Unexpected units {path}")
        for entry in obj["data"]:
            day = pd.Timestamp(entry["time"])
            if (
                entry["metric"] == "f107"
                and day > issued
                and 40 <= entry["value"] <= 500
            ):
                forecasts[day].append((issued, "45-day", float(entry["value"])))
    return sorted(observations), {
        day: sorted(items) for day, items in forecasts.items()
    }


def daily_forecasts(
    model: DailyF107Forecaster,
    year: int,
    observations: list,
    forecasts: dict,
    leads: tuple[int, ...],
    climate: float = np.nan,
) -> list[dict]:
    """Scoreable cases using only bulletins available at the exact decision time."""
    stamps = [r[0] for r in observations]
    actual = {day: value for _, day, value in observations}
    rows = []
    for day, truth in actual.items():
        if day.year != year or day >= STOP:
            continue
        quantile_cache = {}
        for h in leads:
            issue = day - pd.Timedelta(hours=h)
            if (
                issue.year != year
            ):  # Frozen fit and Q4 calibration must predate issuance.
                continue
            count = bisect_right(stamps, issue)
            known = {d: v for _, d, v in observations[max(0, count - 35) : count]}
            if not known or (issue.date() - max(known).date()).days > 3:
                continue
            if count not in quantile_cache:
                quantile_cache[count] = model.quantiles(
                    {d.date(): v for d, v in known.items()}, day.date()
                )
            q10, q50, q90 = quantile_cache[count]
            eligible = [r for r in forecasts.get(day, []) if r[0] <= issue]
            selected = max(
                eligible,
                key=lambda v: (v[0], v[1] == "RSGA"),
                default=(pd.NaT, None, np.nan),
            )
            by_product = {
                product: max(
                    (r for r in eligible if r[1] == product),
                    default=(pd.NaT, None, np.nan),
                )[2]
                for product in ("RSGA", "PRF", "45-day")
            }
            rows.append(
                dict(
                    target="f107",
                    year=year,
                    lead_hours=h,
                    issue_time=issue,
                    valid_time=day,
                    truth=truth,
                    climate=climate,
                    persistence=known[max(known)],
                    q10=q10,
                    q50=q50,
                    q90=q90,
                    noaa_issue=selected[0],
                    noaa_product=selected[1],
                    noaa=selected[2],
                    **by_product,
                )
            )
    return rows


def run() -> None:
    obs, forecasts = archives()
    rows = []
    fits = []
    for y in (2024, 2025, 2026):
        fit.SELECTION_BEGIN = pd.Timestamp(y - 1, 1, 1)
        fit.CALIBRATION_BEGIN = pd.Timestamp(y - 1, 10, 1)
        fit.TEST_BEGIN = pd.Timestamp(y, 1, 1)
        history = fit.read_history(STORE / "SW-All.csv")
        climate = float(history[history.index < fit.SELECTION_BEGIN].median())
        params, selection = fit.fit(history)
        model = DailyF107Forecaster(
            {"schema_version": 1, "max_age_days": 3, "days": params}
        )
        selection["test_year"] = y
        fits.append(selection)
        (WORK / f"f107_parameters_{y}.json").write_text(
            json.dumps(params, indent=2) + "\n"
        )
        rows.extend(daily_forecasts(model, y, obs, forecasts, HOURS, climate))
    frame = pd.DataFrame(rows)
    assert (
        frame.noaa_issue.dropna() <= frame.loc[frame.noaa_issue.notna(), "issue_time"]
    ).all() and not frame.duplicated(["year", "lead_hours", "valid_time"]).any()
    frame.to_parquet(WORK / "f107_predictions.parquet", index=False)
    pd.concat(fits).to_csv(OUT / "f107_fits.csv", index=False)
    summarize(frame).to_csv(OUT / "f107_scores.csv", index=False, float_format="%.7g")
    pairs = []
    for (y, h), group in frame.dropna(subset=["noaa"]).groupby(["year", "lead_hours"]):
        arg = (group.q50 - group.truth).abs()
        noaa = (group.noaa - group.truth).abs()
        delta = arg - noaa
        ci = paired_interval(group.valid_time, delta)
        pairs.append(
            dict(
                target="f107",
                year=y,
                lead_hours=h,
                n=len(group),
                argus_mae=arg.mean(),
                noaa_mae=noaa.mean(),
                delta_argus_minus_noaa=delta.mean(),
                ci95_low=ci[0],
                ci95_high=ci[1],
                rsga=(group.noaa_product == "RSGA").sum(),
                weekly=(group.noaa_product == "PRF").sum(),
                fortyfive=(group.noaa_product == "45-day").sum(),
                noaa_native_lead_median_h=(group.valid_time - group.noaa_issue)
                .dt.total_seconds()
                .median()
                / 3600,
                first_valid=group.valid_time.min(),
                last_valid=group.valid_time.max(),
            )
        )
    pd.DataFrame(pairs).to_csv(
        OUT / "f107_paired.csv", index=False, float_format="%.7g"
    )
    single = []
    for (y, h), group in frame.groupby(["year", "lead_hours"]):
        for product in ("RSGA", "PRF", "45-day"):
            p = group.dropna(subset=[product])
            single.append(
                dict(
                    year=y,
                    lead_hours=h,
                    product=product,
                    n=len(p),
                    argus_mae=(p.q50 - p.truth).abs().mean(),
                    noaa_mae=(p[product] - p.truth).abs().mean(),
                )
            )
    pd.DataFrame(single).to_csv(
        OUT / "f107_by_noaa_product.csv", index=False, float_format="%.7g"
    )
    print(
        len(frame),
        pd.DataFrame(pairs).query("lead_hours==24").to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run()
