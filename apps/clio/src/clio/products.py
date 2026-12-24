"""Backfill product identities and adapter contracts; no network or database work on import."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Literal

from clio.observationcatalog import METRICS, NORMALIZED_METRICS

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

GOES_XRS = "goes.xrs"
GOES_PROTONS = "goes.protons"


@dataclass(frozen=True)
class SDOChannel:
    id: str
    instrument: Literal["AIA", "HMI"]
    wavelength: int | None = None


SDO_CHANNELS = {
    **{
        f"{wavelength:03d}": SDOChannel(f"{wavelength:03d}", "AIA", wavelength)
        for wavelength in (94, 131, 171, 193, 211, 304, 335, 1600)
    },
    "hmi_m": SDOChannel("hmi_m", "HMI"),
}


@dataclass(frozen=True)
class ObservationDefinition:
    kind: Literal["numeric", "file"] = "numeric"
    signed: bool = False
    max_value: float | None = None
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
            signed=entry.get("signed", False),
            max_value=entry.get("max"),
        )
        for name, entry in METRICS.items()
        if entry.get("collected", True)
    },
    "gong": ObservationDefinition(kind="file"),
}


@dataclass(frozen=True)
class Product:
    metrics: frozenset[str]
    slot_minutes: int | None = None
    wind_basis: Literal["near_earth"] | None = None
    # File products have no loader: backfill records their links instead of values.
    historical: Loader | None = None


def _loader(module: str, function: str) -> Loader:
    # Scheduling file-only jobs must not load the numeric stack.
    def fetch(start: datetime, end: datetime) -> pd.DataFrame:
        return getattr(import_module(f"clio.backfill.providers.{module}"), function)(start, end)

    return fetch


PRODUCTS = {
    "omni.hourly": Product(
        frozenset({*WIND_METRICS, "bt", "kp", "ap", "dst", "f10_7"}),
        slot_minutes=60,
        wind_basis="near_earth",
        historical=_loader("omniweb", "fetch_history"),
    ),
    "gfz.f107": Product(
        frozenset({"f10_7"}),
        historical=_loader("gfz", "fetch_history"),
    ),
    "celestrak.f107_archive": Product(
        frozenset({"f10_7"}),
        historical=_loader("celestrak", "fetch_history"),
    ),
    GOES_XRS: Product(
        XRS_METRICS,
        slot_minutes=1,
        historical=_loader("goes_flux", "fetch_xrs_history"),
    ),
    GOES_PROTONS: Product(
        PROTON_METRICS,
        slot_minutes=5,
        historical=_loader("goes_flux", "fetch_proton_history"),
    ),
    "gong.archive": Product(frozenset({"gong"}), slot_minutes=60),
}


for channel in SDO_CHANNELS.values():
    aia = channel.instrument == "AIA"
    name = f"aia_{channel.id}_nrt" if aia else f"{channel.id}_nrt"
    source = f"aia.nrt_{channel.wavelength}" if aia else "hmi.nrt_m"
    OBSERVATIONS[name] = ObservationDefinition(kind="file", channel=channel.id)
    PRODUCTS[source] = Product(frozenset({name}), slot_minutes=60)
