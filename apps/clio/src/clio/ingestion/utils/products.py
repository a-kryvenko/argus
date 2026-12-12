"""Product identities and adapter contracts; no network or database work on import."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib import import_module
from typing import TYPE_CHECKING, Literal

from clio_contracts.observationcatalog import METRICS, MODEL_INPUT_METRICS, SDO_CHANNELS

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    Loader = Callable[[datetime, datetime], pd.DataFrame]

XRS_METRICS = frozenset(
    metric for metric, definition in METRICS.items() if definition["group"] == "xrs"
)
PROTON_METRICS = frozenset(
    metric for metric, definition in METRICS.items() if definition["group"] == "protons"
)
WIND_METRICS = tuple(
    metric for metric in MODEL_INPUT_METRICS if METRICS[metric]["group"] == "wind"
)
MODEL_MEANS = frozenset(
    metric for metric, definition in METRICS.items() if definition["group"] == "model"
)
SOURCE_INTERVALS = {
    metric: timedelta(seconds=definition["native_seconds"])
    for metric, definition in METRICS.items()
    if definition.get("source_interval")
}

GOES_XRS = "goes.xrs"
GOES_PROTONS = "goes.protons"
GOES_STANDBY_PROTONS = "goes.protons_secondary"



@dataclass(frozen=True)
class ObservationDefinition:
    unit: str
    kind: Literal["numeric", "file"] = "numeric"
    signed: bool = False
    max_value: float | None = None
    coverage: Literal["slots", "latest"] = "slots"
    channel: str | None = None
    file_kind: str | None = None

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
    "goes": ObservationDefinition("JSON", kind="file"),
    "gong": ObservationDefinition("FITS", kind="file"),
}


@dataclass(frozen=True)
class FileLane:
    name: str
    lock: int
    backfill_lock: int | None = None


GOES_LANE = FileLane("goes", 730231)
GONG_LANE = FileLane("gong", 730230)
SDO_LANE = FileLane("sdo", 730200, backfill_lock=730201)
SDO_BROWSE_LANE = FileLane("sdo_browse", 730210)
DONKI_LOCK = 730220


@dataclass(frozen=True)
class Product:
    metrics: frozenset[str]
    lock: int | None = None
    kind: Literal["numeric", "file"] = "numeric"
    slot_minutes: int | None = None
    lane: FileLane | None = None
    wind_basis: Literal["l1", "near_earth"] | None = None
    standby: bool = False
    live: Loader | None = None
    historical: Loader | None = None
    file_modes: frozenset[str] = frozenset()

    @property
    def modes(self) -> frozenset[str]:
        if self.kind == "file":
            return self.file_modes
        return frozenset(
            name
            for name, load in (("live", self.live), ("historical", self.historical))
            if load
        )


def _loader(module: str, function: str) -> Loader:
    # Scheduling file-only jobs must not load the numeric stack.
    def fetch(start: datetime, end: datetime) -> pd.DataFrame:
        return getattr(import_module(f"clio.providers.{module}"), function)(start, end)

    return fetch


# All numeric products feed measurement; live wind uses native minute RTSW.
PRODUCTS = {
    "omni.hourly": Product(
        frozenset({*WIND_METRICS, "bt", "kp", "ap", "dst", "f10_7"}),
        slot_minutes=60,
        lock=730140,
        wind_basis="near_earth",
        historical=_loader("omniweb", "fetch_history"),
    ),
    "soho.plasma_hourly": Product(
        frozenset({"v", "n", "t"}),
        slot_minutes=60,
        lock=730141,
        historical=_loader("soho", "fetch_history"),
    ),
    "ace.plasma_hourly": Product(
        frozenset({"v", "n", "t"}),
        slot_minutes=60,
        lock=730142,
        historical=_loader("spdf", "fetch_history"),
    ),
    "swpc.rtsw_plasma": Product(
        frozenset({"v", "n", "t"}),
        slot_minutes=1,
        lock=730101,
        wind_basis="l1",
        live=_loader("solar_wind", "fetch_plasma"),
    ),
    "swpc.rtsw_mag": Product(
        frozenset({"bx", "by", "bz", "bt"}),
        slot_minutes=1,
        lock=730100,
        wind_basis="l1",
        live=_loader("solar_wind", "fetch_magnetic"),
    ),
    "swpc.kp_1m": Product(
        frozenset({"kp", "ap"}),
        slot_minutes=1,
        lock=730112,
        live=_loader("kp_minute", "fetch_records"),
    ),
    "usgs.dst3_1m": Product(
        frozenset({"dst"}),
        slot_minutes=1,
        lock=730113,
        live=_loader("usgs_dst", "fetch_records"),
    ),
    "swpc.kp": Product(
        frozenset({"kp", "ap"}),
        slot_minutes=180,
        lock=730110,
        live=_loader("geomagnetic", "fetch_kp"),
    ),
    "swpc.dst": Product(
        frozenset({"dst"}),
        slot_minutes=60,
        lock=730111,
        live=_loader("geomagnetic", "fetch_dst"),
    ),
    "swpc.f107": Product(
        frozenset({"f10_7"}),
        lock=730130,
        live=_loader("f107", "fetch_f107"),
    ),
    "gfz.f107": Product(
        frozenset({"f10_7"}),
        lock=730143,
        historical=_loader("gfz", "fetch_history"),
    ),
    "celestrak.f107": Product(
        frozenset({"f10_7", "f10_7_81mean"}),
        lock=730131,
        live=_loader("celestrak", "fetch_live"),
    ),
    "celestrak.f107_archive": Product(
        frozenset({"f10_7", "f10_7_81mean"}),
        lock=730144,
        historical=_loader("celestrak", "fetch_history"),
    ),
    "solfsmy.means": Product(
        MODEL_MEANS,
        lock=730132,
        live=_loader("solfsmy", "fetch_means"),
    ),
    "solfsmy.means_archive": Product(
        MODEL_MEANS,
        lock=730145,
        historical=_loader("solfsmy", "fetch_means"),
    ),
    GOES_XRS: Product(
        XRS_METRICS,
        slot_minutes=1,
        lock=730120,
        live=_loader("goes_flux", "fetch_xrs"),
        historical=_loader("goes_flux", "fetch_xrs_history"),
    ),
    GOES_PROTONS: Product(
        PROTON_METRICS,
        slot_minutes=5,
        lock=730121,
        live=_loader("goes_flux", "fetch_protons"),
        historical=_loader("goes_flux", "fetch_proton_history"),
    ),
    GOES_STANDBY_PROTONS: Product(
        PROTON_METRICS,
        slot_minutes=5,
        lock=730122,
        standby=True,
        live=_loader("goes_flux", "fetch_standby_protons"),
    ),
    "goes.live": Product(
        frozenset({"goes"}),
        kind="file",
        slot_minutes=60,
        lane=GOES_LANE,
        file_modes=frozenset({"live"}),
    ),
    "goes.archive": Product(
        frozenset({"goes"}),
        kind="file",
        slot_minutes=1440,
        lane=GOES_LANE,
        file_modes=frozenset({"historical"}),
    ),
    "gong.live": Product(
        frozenset({"gong"}),
        kind="file",
        slot_minutes=60,
        lane=GONG_LANE,
        file_modes=frozenset({"live"}),
    ),
    "gong.archive": Product(
        frozenset({"gong"}),
        kind="file",
        slot_minutes=60,
        lane=GONG_LANE,
        file_modes=frozenset({"historical"}),
    ),
}


browse_metrics = set()
for channel in SDO_CHANNELS.values():
    if channel.nrt:
        aia = channel.instrument == "AIA"
        name = f"aia_{channel.id}_nrt" if aia else f"{channel.id}_nrt"
        source = f"aia.nrt_{channel.wavelength}" if aia else "hmi.nrt_m"
        OBSERVATIONS[name] = ObservationDefinition(
            "FITS", kind="file", channel=channel.id, file_kind="sdo"
        )
        PRODUCTS[source] = Product(
            frozenset({name}),
            kind="file",
            slot_minutes=60,
            lane=SDO_LANE,
            file_modes=frozenset({"live", "historical"}),
        )
    if channel.browse:
        name = f"aia_{channel.id}_browse"
        OBSERVATIONS[name] = ObservationDefinition(
            "JPEG",
            kind="file",
            coverage="latest",
            channel=channel.id,
            file_kind="sdo_browse",
        )
        browse_metrics.add(name)
PRODUCTS["nasa.aia_browse"] = Product(
    frozenset(browse_metrics),
    kind="file",
    lane=SDO_BROWSE_LANE,
    file_modes=frozenset({"live"}),
)


def file_lock(source: str, *, historical: bool = False) -> int:
    lane = PRODUCTS[source].lane
    if lane is None:
        raise ValueError(f"{source}: expected a file collection lane")
    return (
        lane.backfill_lock
        if historical and lane.backfill_lock is not None
        else lane.lock
    )


FILE_OBSERVATIONS = {
    (definition.file_kind or name, definition.channel): name
    for name, definition in OBSERVATIONS.items()
    if definition.kind == "file"
}
