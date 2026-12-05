"""Rebuild the accuracy report and the eight-horizon score CSV."""

import numpy as np
import pandas as pd

from .charts import build_figures
from .enlil import LEADS, ROOT

DOC = ROOT / "docs/accuracy"
DATA = DOC / "reach"
YEARS = (2024, 2025, 2026)
LABELS = {
    "v": "Wind speed with CME correction, km/s",
    "v_base": "Wind speed before CME correction, km/s",
    "v500": "Wind speed ≥ 500 km/s, Brier",
    "n": "Proton density, cm⁻³",
    "t": "Proton temperature, kK",
    "kp": "Kp, index points",
    "kp5": "Kp ≥ 5, Brier",
    "ap": "ap, index units",
    "dst": "Dst, nT",
    "bt": "Bt ≥ 10 nT, Brier",
    "bs": "Bs ≥ 5 nT, Brier",
    "f107": "F10.7, sfu",
    "s10": "S10, sfu",
    "m10": "M10, sfu",
    "y10": "Y10, sfu",
    "atmos": "JB2008 orbital point density, 10⁻¹³ kg/m³",
    "eta": "CME arrival time, h",
}
UNITS = {"t": 0.001, "atmos": 1e13}


def catalog() -> pd.DataFrame:
    data = {(k, y, h): {} for k in LABELS for y in YEARS for h in LEADS}

    def add(file, key, filt, fields):
        for row in (
            pd.read_csv(DATA / file)
            .rename(columns={"test_year": "year"})
            .to_dict("records")
        ):
            if not filt(row):
                continue
            name = key(row)
            cell = data[name, row["year"], row["lead_hours"]]
            for dest, src in fields.items():
                if dest in cell and pd.notna(cell[dest]):
                    raise ValueError(
                        f"Duplicate {name}/{row['year']}/{row['lead_hours']}/{dest}"
                    )
                cell[dest] = row[src]

    own = {"argus_n": "n", "argus": "mae"}
    paired = {
        "paired_n": "n",
        "argus_paired": "argus_mae",
        "noaa_paired": "noaa_mae",
        "lo95": "lo95",
        "hi95": "hi95",
    }
    fixed = lambda n: lambda r: n
    all_rows = lambda r: True
    regular = lambda r: r["regime"] == "all"
    native = lambda r: r["lead_hours"] <= 48
    plasma = lambda r: "v_base" if r["target"] == "v" else r["target"]
    target = lambda r: r["target"]
    add("plasma/scores.csv", plasma, all_rows, own)
    add("plasma/paired.csv", plasma, regular, paired)
    add("plasma/cme_scores.csv", fixed("v"), regular, own)
    add("plasma/cme_paired.csv", fixed("v"), regular, dict(paired, argus_paired="mae"))
    add("plasma/cme_scores.csv", fixed("v500"), regular, dict(own, argus="brier_500"))
    add(
        "plasma/cme_paired.csv",
        fixed("v500"),
        regular,
        dict(
            paired_n="n",
            argus_paired="brier_500",
            noaa_paired="ref_brier_500",
            lo95="lo95_brier_500",
            hi95="hi95_brier_500",
        ),
    )
    g = lambda r: r["target"] in ["kp", "ap", "dst"] and r["metric"] == "point"
    add("geomag/scores.csv", target, g, own)
    for k, t, m in [("kp5", "kp", "ge5"), ("bt", "bt", "ge10"), ("bs", "bs", "ge5")]:
        add(
            "geomag/scores.csv",
            fixed(k),
            lambda r: r["target"] == t and r["metric"] == m,
            dict(own, argus="brier"),
        )
    gp = dict(
        paired,
        argus_paired="argus",
        noaa_paired="noaa",
        lo95="ci95_low",
        hi95="ci95_high",
    )
    add("geomag/paired_swpc.csv", target, lambda r: r["metric"] == "mae", gp)
    add(
        "geomag/paired_swpc.csv",
        fixed("kp5"),
        lambda r: r["target"] == "kp" and r["metric"] == "brier_ge5",
        gp,
    )
    add(
        "geomag/paired_enlil.csv",
        fixed("bt"),
        lambda r: r["metric"] == "brier_ge10",
        gp,
    )
    solar = dict(paired, lo95="ci95_low", hi95="ci95_high")
    add("solar/f107_scores.csv", fixed("f107"), all_rows, own)
    add("solar/f107_paired.csv", fixed("f107"), all_rows, solar)
    add("solar/index_scores.csv", target, all_rows, own)
    add("solar/density_scores.csv", fixed("atmos"), native, own)
    add("solar/density_paired.csv", fixed("atmos"), native, solar)
    add(
        "cme/scores.csv",
        fixed("eta"),
        all_rows,
        dict(
            argus_n="argus_n",
            argus="argus_mae",
            paired_n="pairs",
            argus_paired="argus_paired_mae",
            noaa_paired="noaa_paired_mae",
            lo95="ci95_low",
            hi95="ci95_high",
        ),
    )
    result = []
    for (name, y, h), vals in data.items():
        factor = UNITS.get(name, 1.0)
        result.append(
            dict(
                target=name,
                quantity=LABELS[name],
                year=y,
                lead_hours=h,
                **{k: (v if k.endswith("_n") else v * factor) for k, v in vals.items()},
            )
        )
    df = pd.DataFrame(result)
    df[["argus_n", "paired_n"]] = df[["argus_n", "paired_n"]].fillna(0).astype(int)
    if (
        (df.paired_n > df.argus_n).any()
        or (df.argus.isna() != df.argus_n.eq(0)).any()
        or (df.noaa_paired.isna() != df.paired_n.eq(0)).any()
    ):
        raise ValueError("Coverage does not agree with aggregate scores")
    df["delta_argus_minus_noaa"] = df.argus_paired - df.noaa_paired
    df["argus_status"] = np.select(
        [df.argus_n.gt(0), df.target.eq("eta")],
        ["scored", "no_eligible_ETA"],
        default="outside_native_horizons",
    )
    df["noaa_status"] = np.select(
        [
            df.paired_n.gt(0),
            df.argus_status.eq("outside_native_horizons"),
            df.target.isin(["bs", "dst", "s10", "m10", "y10"]),
        ],
        ["paired", "outside_argus_horizons", "no_verified_comparable_product"],
        default="no_eligible_pairs",
    )
    return df


def figure_gallery(figures: dict[str, str]) -> list[str]:
    parts = []
    shown = []

    def images(keys: list[str], summary: str = "") -> None:
        if summary:
            parts.extend(["<details>", f"<summary>{summary}</summary>", ""])
        for key in keys:
            parts.extend([figures[key], ""])
        if summary:
            parts.extend(["</details>", ""])
        shown.extend(keys)

    parts.extend(["## Solar wind", ""])
    images(["v", "n", "t"])
    parts.extend(["### Speed exceedance probabilities", ""])
    images(["v450", "v500", "v600"])

    parts.extend(
        [
            "## Geomagnetic activity and magnetic field",
            "",
            "NOAA ap is derived from its Kp forecast.",
            "",
        ]
    )
    images(["kp", "ap", "dst", "dst_livedst"])
    parts.extend(
        [
            "LiveDst reaches +5 h at the hourly cutoffs. NOAA Geospace forecasts Dst about 30–60 minutes ahead. [NOAA Geospace](https://www.spaceweather.gov/products/geospace-geomagnetic-activity-plot)",
            "",
        ]
    )
    images(["kp5", "bt10", "bs5"])
    images(
        ["kp4", "kp6", "bt5", "bt15", "bs10", "bs15"],
        "Other Kp, Bt and Bs thresholds",
    )

    parts.extend(["## Solar flux", ""])
    images(["f107"])
    parts.extend(
        [
            "The 2024 three-way comparison starts with the 31 May target. Each date has one observed flux. [Full Argus–NOAA sample (CSV)](reach/solar/curves.csv) · `target=f107`",
            "",
        ]
    )

    parts.extend(["## Thermosphere and CME arrivals", ""])
    images(["atmos"])
    parts.extend(
        [
            "At +43 h there are 8 matched orbital samples in 2024, 1 in 2025 and 0 in 2026. Paired coverage ends there.",
            "",
        ]
    )
    images(["eta"])
    parts.extend(
        [
            "Lead is measured back from the observed CME arrival. Some long-lead scores cover only one or two arrivals.",
            "",
        ]
    )

    parts.extend(
        [
            "## Updates after a detected L1 front",
            "",
            "Lead runs from first detection to the start of the target interval. Points mark the upper edge of each one-hour bin.",
            "",
        ]
    )
    images(["fast_0_v", "fast_0_kp", "fast_0_ap", "fast_0_bt10", "fast_0_bs5"])
    parts.extend(["### Other thresholds at first detection", ""])
    images(
        [
            "fast_0_kp4",
            "fast_0_kp5",
            "fast_0_kp6",
            "fast_0_bt5",
            "fast_0_bt15",
            "fast_0_bs10",
            "fast_0_bs15",
        ]
    )
    if len(shown) != len(figures) or set(shown) != set(figures):
        raise ValueError("Each metric figure must appear exactly once")
    return parts


def run() -> None:
    data = catalog()
    data.to_csv(DATA / "horizons.csv", index=False, float_format="%.9g")
    figures = build_figures()
    doc = [
        "# Forecast accuracy by year and lead",
        "",
        "Each comparison scores Argus and the archived forecasts on the same targets at each lead. The 2026 cutoff is 4 December UTC or earlier, depending on the dataset. [Methodology](METHODOLOGY.md)",
        "",
        "[Solar wind](#solar-wind) · [Geomagnetic activity](#geomagnetic-activity-and-magnetic-field) · [Solar flux](#solar-flux) · [Thermosphere and CME](#thermosphere-and-cme-arrivals) · [L1 updates](#updates-after-a-detected-l1-front)",
        "",
        *figure_gallery(figures),
    ]
    (DOC / "README.md").write_text("\n".join(doc))


if __name__ == "__main__":
    run()
