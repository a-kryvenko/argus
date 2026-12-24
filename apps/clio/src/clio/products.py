"""Product identities and adapter contracts; no network or database work on import."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Literal

from clio.observationcatalog import METRICS, NORMALIZED_METRICS, SDO_CHANNELS

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    import pandas as pd

    Loader = Callable[[datetime, datetime], pd.DataFrame]

XRS_METRICS = frozenset(
    metric for metric, definition in METRICS.items() if definition["group"] == "xrs"
)
PROTON_METRICS = frozenset(
    metric for metric, definition in METRICS.items() if definition["group"] == "protons"
)
WIND_METRICS = tuple(
    metric for metric in NORMALIZED_METRICS if METRICS[metric]["group"] == "wind"
)
MODEL_MEANS = frozenset(
    metric for metric, definition in METRICS.items() if definition["group"] == "model"
)

GOES_XRS = "goes.xrs"
GOES_PROTONS = "goes.protons"


@dataclass(frozen=True)
class ObservationDefinition:
    unit: str
    kind: Literal["numeric", "file"] = "numeric"
    signed: bool = False
    max_value: float | None = None
    coverage: Literal["slots", "latest"] = "slots"
    channel: str | None = None

    def accepts(self, value: float) -> bool:
        return (
            math.isfinite(value)
            and (self.signed or value >= 0)
            and (self.max_value is None or value <= self.max_value)
        )


OBSERVATIONS = {
    **{
        name: ObservationDefinition(
            entry["unit"],
            signed=entry.get("signed", False),
            max_value=entry.get("max"),
            coverage="latest" if entry["group"] == "model" else "slots",
        )
        for name, entry in METRICS.items()
        if entry.get("collected", True)
    },
    "gong": ObservationDefinition("FITS", kind="file"),
}


@dataclass(frozen=True)
class FileLane:
    name: str
    lock: int


GONG_LANE = FileLane("gong", 730230)
SDO_LANE = FileLane("sdo", 730201)
DONKI_LOCK = 730220


@dataclass(frozen=True)
class Product:
    metrics: frozenset[str]
    kind: Literal["numeric", "file"] = "numeric"
    slot_minutes: int | None = None
    lane: FileLane | None = None
    wind_basis: Literal["near_earth"] | None = None
    live: bool = False
    historical: Loader | None = None
    file_modes: frozenset[str] = frozenset()

    @property
    def modes(self) -> frozenset[str]:
        if self.kind == "file":
            return self.file_modes
        return frozenset(
            name
            for name, supported in (("live", self.live), ("historical", self.historical))
            if supported
        )


def _loader(module: str, function: str) -> Loader:
    # Scheduling file-only jobs must not load the numeric stack.
    def fetch(start: datetime, end: datetime) -> pd.DataFrame:
        return getattr(import_module(f"clio.backfill.providers.{module}"), function)(start, end)

    return fetch


# Scouts collect live products; loaders serve only backfill.
PRODUCTS = {
    "omni.hourly": Product(
        frozenset({*WIND_METRICS, "bt", "kp", "ap", "dst", "f10_7"}),
        slot_minutes=60,
        wind_basis="near_earth",
        historical=_loader("omniweb", "fetch_history"),
    ),
    "soho.plasma_hourly": Product(
        frozenset({"v", "n", "t"}),
        slot_minutes=60,
        historical=_loader("soho", "fetch_history"),
    ),
    "ace.plasma_hourly": Product(
        frozenset({"v", "n", "t"}),
        slot_minutes=60,
        historical=_loader("spdf", "fetch_history"),
    ),
    "swpc.rtsw_plasma": Product(frozenset({"v", "n", "t"}), live=True),
    "swpc.rtsw_mag": Product(frozenset({"bx", "by", "bz", "bt"}), live=True),
    "swpc.kp_1m": Product(frozenset({"kp", "ap"}), live=True),
    "usgs.dst3_1m": Product(frozenset({"dst"}), live=True),
    "swpc.kp": Product(frozenset({"kp", "ap"}), live=True),
    "swpc.dst": Product(frozenset({"dst"}), live=True),
    "swpc.f107": Product(frozenset({"f10_7"}), live=True),
    "gfz.f107": Product(
        frozenset({"f10_7"}),
        historical=_loader("gfz", "fetch_history"),
    ),
    "celestrak.f107": Product(frozenset({"f10_7", "f10_7_81mean"}), live=True),
    "celestrak.f107_archive": Product(
        frozenset({"f10_7", "f10_7_81mean"}),
        historical=_loader("celestrak", "fetch_history"),
    ),
    "solfsmy.means": Product(MODEL_MEANS, live=True),
    "solfsmy.means_archive": Product(
        MODEL_MEANS,
        historical=_loader("solfsmy", "fetch_means"),
    ),
    GOES_XRS: Product(
        XRS_METRICS,
        slot_minutes=1,
        live=True,
        historical=_loader("goes_flux", "fetch_xrs_history"),
    ),
    GOES_PROTONS: Product(
        PROTON_METRICS,
        slot_minutes=5,
        live=True,
        historical=_loader("goes_flux", "fetch_proton_history"),
    ),
    "goes.protons_secondary": Product(PROTON_METRICS, live=True),
    "gong.archive": Product(
        frozenset({"gong"}),
        kind="file",
        slot_minutes=60,
        lane=GONG_LANE,
        file_modes=frozenset({"historical"}),
    ),
}


for channel in SDO_CHANNELS.values():
    aia = channel.instrument == "AIA"
    name = f"aia_{channel.id}_nrt" if aia else f"{channel.id}_nrt"
    source = f"aia.nrt_{channel.wavelength}" if aia else "hmi.nrt_m"
    OBSERVATIONS[name] = ObservationDefinition(
        "FITS", kind="file", channel=channel.id
    )
    PRODUCTS[source] = Product(
        frozenset({name}),
        kind="file",
        slot_minutes=60,
        lane=SDO_LANE,
        file_modes=frozenset({"historical"}),
    )


def file_lock(source: str) -> int:
    lane = PRODUCTS[source].lane
    if lane is None:
        raise ValueError(f"{source}: expected a file collection lane")
    return lane.lock
