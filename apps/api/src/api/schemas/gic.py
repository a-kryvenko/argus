from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class MagnetometerSource(BaseModel):
    name: str
    url: str
    license: str
    license_url: str


class MagnetometerStation(BaseModel):
    code: str
    name: str
    country: str
    latitude: float
    longitude: float
    source: MagnetometerSource


class MagneticVariation(BaseModel):
    time: datetime
    nt_per_min: float


class StationVariation(MagnetometerStation):
    status: Literal['fresh', 'stale', 'unavailable']
    observed_at: datetime | None
    current_nt_per_min: float | None
    peak_30m_at: datetime | None
    peak_30m_nt_per_min: float | None
    series: list[MagneticVariation]


class ReferenceLineCurrent(BaseModel):
    time: datetime
    current_a: float


class ReferenceLine(BaseModel):
    station_code: str
    location: str
    length_km: float
    bearing_deg: float
    loop_resistance_ohm: float
    ground_resistivity_ohm_m: float
    history_minutes: int
    status: Literal['fresh', 'stale', 'unavailable']
    observed_at: datetime | None
    eastward_field_v_per_km: float | None
    induced_voltage_v: float | None
    current_a: float | None
    peak_30m_current_a: float | None
    peak_30m_at: datetime | None
    series: list[ReferenceLineCurrent]
    current_projection: list[ReferenceLineCurrent] = Field(default_factory=list)
    projection_expires_at: datetime | None = None


class GicOutlookWindow(BaseModel):
    start: datetime
    end: datetime
    probability: float | None = Field(ge=0, le=1)


class GicOutlook(BaseModel):
    status: Literal['available', 'partial', 'unavailable']
    thresholdA: float
    rows: list[GicOutlookWindow]
    issuedAt: datetime | None
    peak: GicOutlookWindow | None


class GicSnapshot(BaseModel):
    generated_at: datetime
    stations: list[StationVariation]
    reference_line: ReferenceLine
    outlook: GicOutlook | None = None
