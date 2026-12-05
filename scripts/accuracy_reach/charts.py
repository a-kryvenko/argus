"""Three-year forecast-error figures for the REACH report."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .enlil import ROOT

DATA = ROOT / "docs/accuracy/reach"
YEARS = (2024, 2025, 2026)


@dataclass(frozen=True)
class Reference:
    label: str
    metric: str = "noaa_paired"
    color: str = "#a34418"


ENLIL = (Reference("NOAA WSA–ENLIL"),)
SWPC = (Reference("NOAA SWPC"),)
AP_FROM_KP = (Reference("NOAA (from Kp)"),)
LIVEDST = Reference("LiveDst", "livedst_paired", "#bd7b00")
CLS = Reference("CNES/CLS", "cls_paired", "#725299")


@dataclass(frozen=True)
class Chart:
    key: str
    title: str
    ylabel: str
    references: tuple[Reference, ...]
    last_lead: int = 96
    factor: float = 1.0
    argus_label: str = "Argus"
    subtitle: str = ""
    lead_bands: bool = False


def regular_charts() -> list[Chart]:
    charts = [
        Chart(
            "v",
            "Solar wind speed",
            "MAE (km/s)",
            ENLIL,
            argus_label="Argus (CME-corrected)",
        ),
        Chart("n", "Proton density", "MAE (cm⁻³)", ENLIL),
        Chart(
            "t",
            "Proton temperature",
            "MAE (kK)",
            ENLIL,
            factor=0.001,
            subtitle="Proton observations and ENLIL single-fluid temperature",
        ),
        Chart(
            "kp",
            "Kp index",
            "MAE (Kp points)",
            SWPC,
            48,
            subtitle="Mean absolute error on matched three-hour intervals",
        ),
        Chart(
            "ap",
            "ap index",
            "MAE (ap units)",
            AP_FROM_KP,
            48,
            subtitle="Mean absolute error on matched three-hour intervals",
        ),
        Chart("dst", "Dst index", "MAE (nT)", ()),
        Chart(
            "dst_livedst",
            "Dst index",
            "MAE (nT)",
            (LIVEDST,),
            5,
            subtitle="Matched forecasts at whole-hour cutoffs",
        ),
        Chart(
            "f107",
            "F10.7 solar flux",
            "MAE (sfu)",
            (*SWPC, CLS),
            subtitle="Daily observations at hourly decision cutoffs",
        ),
        Chart(
            "atmos",
            "Thermospheric density",
            "MAE (10⁻¹³ kg/m³)",
            (Reference("NOAA WAM-IPE"),),
            48,
            1e13,
            argus_label="Argus JB2008",
            subtitle="Orbit-matched GRACE-FO point densities",
        ),
        Chart(
            "eta",
            "CME arrival time",
            "MAE (hours)",
            SWPC,
            subtitle="Matched arrivals at cutoffs before the observed shock",
        ),
    ]
    for key, title, levels, unit, provider, stop in [
        ("v", "Wind speed", (450, 500, 600), " km/s", ENLIL, 96),
        ("kp", "Kp", (4, 5, 6), "", SWPC, 48),
        ("bt", "Total field", (5, 10, 15), " nT", ENLIL, 24),
        ("bs", "Southward field", (5, 10, 15), " nT", (), 48),
    ]:
        for level in levels:
            charts.append(
                Chart(
                    f"{key}{level}",
                    f"{title} ≥ {level}{unit}",
                    "Brier score",
                    provider,
                    stop,
                )
            )
    return charts


def fast_charts() -> list[Chart]:
    charts = []
    for key, title, levels, unit, provider, stop in [
        ("v", "Wind speed", (0,), "km/s", ENLIL, 3),
        ("bt", "Total field", (5, 10, 15), "nT", ENLIL, 5),
        ("bs", "Southward field", (5, 10, 15), "nT", (), 5),
        ("kp", "Kp", (0, 4, 5, 6), "Kp points", SWPC, 3),
        ("ap", "ap", (0,), "ap units", AP_FROM_KP, 3),
    ]:
        for level in levels:
            target = key + (str(level) if level else "")
            threshold = f" ≥ {level}" if level else ""
            if level and key != "kp":
                threshold += f" {unit}"
            charts.append(
                Chart(
                    f"fast_0_{target}",
                    f"L1 update · {title}{threshold}",
                    "Brier score" if level else f"MAE ({unit})",
                    provider,
                    stop,
                    subtitle="Initial forecast by one-hour lead band (upper edge)",
                    lead_bands=True,
                )
            )
    return charts


def load_curves() -> pd.DataFrame:
    def read_scores(path: str) -> pd.DataFrame:
        return pd.read_csv(DATA / path).assign(source_csv=path)

    primary = read_scores("plasma/speed_curve.csv").assign(chart_key="v")
    arrivals = (
        read_scores("cme/hourly_scores.csv")
        .rename(
            columns={
                "pairs": "paired_n",
                "argus_mae": "argus",
                "argus_paired_mae": "argus_paired",
                "noaa_paired_mae": "noaa_paired",
            }
        )
        .assign(chart_key="eta")
    )
    triggered = read_scores("fast_l1/lead_bands.csv")
    threshold = triggered.threshold.astype(str).where(triggered.threshold.ne(0), "")
    triggered["chart_key"] = (
        "fast_" + triggered.stage.astype(str) + "_" + triggered.target + threshold
    )
    dst = read_scores("geomag/livedst_curve.csv")
    dst = dst.loc[dst.lead_hours.le(5) | dst.paired_n.gt(0)]
    solar_flux = read_scores("solar/f107_cls_curve.csv").assign(chart_key="f107")
    sources = [
        primary,
        arrivals,
        triggered,
        solar_flux,
        dst.assign(chart_key="dst_livedst"),
    ]
    for path in [
        "plasma/other_hourly_curves.csv",
        "geomag/hourly_curves.csv",
        "solar/curves.csv",
    ]:
        scores = read_scores(path)
        if path == "solar/curves.csv":
            scores = scores.loc[scores.target.ne("f107")]
        sources.append(scores.assign(chart_key=scores.target))
    data = pd.concat(sources, ignore_index=True)
    if data.duplicated(["chart_key", "year", "lead_hours"]).any():
        raise ValueError("Duplicate lead in chart data")
    return data


def filename(chart: Chart) -> str:
    if chart.key == "v":
        return "wind_speed_mae_by_year.png"
    return f"figures/{chart.key}.png"


def plot_curve(chart: Chart, frame: pd.DataFrame, output: Path) -> None:
    leads = range(1, chart.last_lead + 1)
    years = pd.Index(YEARS, name="year")
    grid = pd.MultiIndex.from_product([years, leads], names=["year", "lead_hours"])
    data = frame.set_index(["year", "lead_hours"]).sort_index()
    if not data.index.equals(grid):
        raise ValueError(f"Incomplete or unexpected forecast horizons for {chart.key}")
    if chart.references:
        metrics = ["argus_paired", *(ref.metric for ref in chart.references)]
        counts = data.paired_n
    else:
        metrics = ["argus"]
        counts = data.argus_n
    values = data[metrics] * chart.factor
    if (
        counts.isna().any()
        or not (np.isfinite(values).eq(counts.gt(0), axis="index")).all().all()
    ):
        raise ValueError(f"Scores disagree with sample counts for {chart.key}")
    maximum = float(values.max().max())
    if not np.isfinite(maximum) or (values < 0).any().any():
        raise ValueError(f"Invalid losses for {chart.key}")
    yticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, maximum or 1)
    fig, axes = plt.subplots(
        1, len(YEARS), figsize=(12, 4.65), sharex=True, sharey=True
    )
    fig.subplots_adjust(left=0.068, right=0.985, top=0.72, bottom=0.19, wspace=0.13)
    ink, muted = "#1b2732", "#536774"
    fig.text(0.068, 0.94, chart.title, va="top", fontsize=21, weight="bold", color=ink)
    population = "matched" if chart.references else "verified"
    loss = "Brier score" if chart.ylabel == "Brier score" else "Mean absolute error"
    subtitle = chart.subtitle or f"{loss} on {population} target hours"
    fig.text(0.068, 0.846, subtitle, fontsize=11, color=muted)
    stop = chart.last_lead
    if chart.lead_bands:
        xticks = np.arange(0, stop + 1)
    else:
        xticks = np.arange(0, stop + 1, stop // 4)
    for ax, year in zip(axes, YEARS):
        points = values.loc[year]
        marker = "o" if chart.lead_bands else None
        ax.plot(
            points.index,
            points.iloc[:, 0],
            label=chart.argus_label,
            color="#155e75",
            lw=2.2,
            marker=marker,
            ms=4,
            zorder=3,
        )
        for ref in chart.references:
            ax.plot(
                points.index,
                points[ref.metric],
                label=ref.label,
                color=ref.color,
                lw=2,
                marker=marker,
                ms=4,
                zorder=3,
            )
        ax.set_title(
            str(year), loc="left", fontsize=14, weight="bold", pad=10, color=ink
        )
        ax.set_xticks(xticks)
        if not chart.lead_bands:
            ax.set_xticks((xticks[:-1] + xticks[1:]) / 2, minor=True)
        ax.set_xlim(-stop / 48, stop * (99 / 96))
        ax.set_ylim(0, yticks[-1])
        ax.set_yticks(yticks)
        ax.grid(axis="y", lw=0.7, color="#e3e9ed")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color(muted)
        ax.tick_params(axis="both", labelsize=10, colors=muted)
        ax.tick_params(axis="x", length=3.5, pad=6)
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel(chart.ylabel, fontsize=11, labelpad=8, color=ink)
    fig.supxlabel("Lead Hours", y=0.045, fontsize=11, color=ink)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.988, 0.94),
        ncol=len(metrics),
        frameon=False,
        fontsize=10.5,
        handlelength=2.7,
        columnspacing=1.6,
        borderaxespad=0,
        labelcolor=ink,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def build_figures() -> dict[str, str]:
    data = load_curves()
    specs = regular_charts() + fast_charts()
    missing = {spec.key for spec in specs} - set(data.chart_key)
    if missing:
        raise ValueError(f"Missing scores for {sorted(missing)}")
    (DATA / "figures").mkdir(exist_ok=True)
    links = {}
    for spec in specs:
        path = filename(spec)
        rows = data.loc[data.chart_key.eq(spec.key)]
        plot_curve(spec, rows, DATA / path)
        alt = f"{spec.title}, {spec.ylabel} against lead hours for 2024, 2025 and 2026"
        source = rows.source_csv.unique().item()
        caption = f"[CSV](reach/{source})"
        filters = []
        for column in ("stage", "target", "threshold"):
            if rows[column].notna().all():
                value = rows[column].unique().item()
                if column != "target":
                    value = int(value)
                filters.append(f"{column}={value}")
        if filters:
            caption += " · `" + ", ".join(filters) + "`"
        links[spec.key] = f"![{alt}](reach/{path})\n\n{caption}"
    return links
