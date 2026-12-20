"""Live geomagnetic monitoring and reference-line estimates."""
import asyncio
from datetime import UTC, datetime, timedelta

import httpx
from gic import STANDARD_FRESHNESS, ReferenceField, reference_fields

from dashboard.schemas.gic import (
    GicSnapshot,
    MagneticVariation,
    MagnetometerStation,
    StationVariation,
)
from dashboard.services.gic_data import (
    HISTORY,
    NEWPORT,
    PEAK_WINDOW,
    RETAIN,
    SPT,
    STATIONS,
    minute_variations,
    read_station,
)
from dashboard.services.gic_physics import (
    baseline_reference_fields,
    reference_line,
)

REFRESH_SECONDS = 180


def station_variation(station: MagnetometerStation, points: list[MagneticVariation], now: datetime) -> StationVariation:
    recent = [point for point in points if now - RETAIN < point.time <= now]
    latest = recent[-1] if recent else None
    freshness = timedelta(minutes=40) if station.code == SPT.code else STANDARD_FRESHNESS
    fresh = latest is not None and now - latest.time <= freshness
    peak = max((point for point in recent if now - point.time < PEAK_WINDOW),
               key=lambda point: (point.nt_per_min, point.time), default=None)
    return StationVariation(
        **station.model_dump(), status='fresh' if fresh else 'stale' if latest else 'unavailable',
        observed_at=latest.time if latest else None, current_nt_per_min=latest.nt_per_min if latest and fresh else None,
        peak_30m_at=peak.time if peak else None, peak_30m_nt_per_min=peak.nt_per_min if peak else None,
        series=[point for point in recent if now - point.time < HISTORY],
    )


class MagnetometerMonitor:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self.lock = asyncio.Lock()
        self.refresh_at = 0.0
        self.points: dict[str, list[MagneticVariation]] = {}
        self.reference_fields: list[ReferenceField] = []
        self.reference_baseline: list[ReferenceField] = []
        self.reference_latest_field_at: datetime | None = None

    async def snapshot(self) -> GicSnapshot:
        loop = asyncio.get_running_loop()
        async with self.lock:
            if loop.time() >= self.refresh_at:
                now = datetime.now(UTC)
                feeds = await asyncio.gather(*(read_station(self.client, station, now) for station in STATIONS))
                for station, minutes in zip(STATIONS, feeds, strict=True):
                    points = minute_variations(minutes)
                    previous = self.points.get(station.code, [])
                    # Preserve recent observations if the provider drops or serves an older snapshot.
                    if points and (not previous or points[-1].time >= previous[-1].time):
                        self.points[station.code] = points
                    if station.code == NEWPORT.code and minutes:
                        latest = max(minutes)
                        if self.reference_latest_field_at is None or latest >= self.reference_latest_field_at:
                            self.reference_fields = reference_fields(minutes)
                            self.reference_baseline = baseline_reference_fields(minutes, latest)
                            self.reference_latest_field_at = latest
                self.refresh_at = loop.time() + REFRESH_SECONDS
            now = datetime.now(UTC)
            return GicSnapshot(
                generated_at=now,
                stations=[station_variation(station, self.points.get(station.code, []), now) for station in STATIONS],
                reference_line=reference_line(self.reference_fields, self.reference_latest_field_at, now,
                                              self.reference_baseline),
            )
