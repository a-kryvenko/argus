"""Magnetic-field observations and the illustrative western Montana reference line."""
import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from io import BytesIO
from math import fsum, hypot, pi, sqrt
from zipfile import BadZipFile, ZipFile
from zlib import error as InvalidCompression

import httpx

from api.schemas.gic import (
    GicSnapshot,
    MagneticVariation,
    MagnetometerSource,
    MagnetometerStation,
    ReferenceLine,
    ReferenceLineCurrent,
    StationVariation,
)
from api.services.upstream import UpstreamUnavailable, read_response

MINUTE = timedelta(minutes=1)
HISTORY = timedelta(hours=6)
PEAK_WINDOW = timedelta(minutes=30)
RETAIN = timedelta(days=1)
STANDARD_FRESHNESS = timedelta(minutes=10)
REFRESH_SECONDS = 180
FMI_BASE = 'https://space.fmi.fi'
FMI_PATH = '/image/realtime/UT/'
IGN_BASE = 'https://www.ign.es'
IGN_PATH = '/web/ign/portal/gmt-observatorios'
IGN_PORTLET = 'IGNGMTObservatorios_WAR_IGNGMTObservatoriosportlet'
USGS_BASE = 'https://geomag.usgs.gov'
LICENSE = 'CC BY 4.0'

FMI_SOURCE = MagnetometerSource(name='Finnish Meteorological Institute (FMI) · IMAGE', url=FMI_BASE + FMI_PATH,
                               license=LICENSE, license_url='https://creativecommons.org/licenses/by/4.0/')
IGN_SOURCE = MagnetometerSource(name='Instituto Geográfico Nacional (IGN) · Datos de los Observatorios Geomagnéticos',
                               url='https://doi.org/10.7419/162.06.2023', license=LICENSE,
                               license_url=IGN_BASE + '/web/politica-datos')
FMI_STATIONS = tuple(
    MagnetometerStation(code=code, name=name, country=country, latitude=latitude, longitude=longitude, source=FMI_SOURCE)
    for code, name, country, latitude, longitude in (
        ('KEV', 'Kevo', 'Finland', 69.76, 27.01),
        ('KIL', 'Kilpisjärvi', 'Finland', 69.02, 20.79),
        ('OUJ', 'Oulujärvi', 'Finland', 64.52, 27.23),
        ('NUR', 'Nurmijärvi', 'Finland', 60.50, 24.65),
        ('TAR', 'Tartu', 'Estonia', 58.26, 26.46),
    )
)
SPT = MagnetometerStation(code='SPT', name='San Pablo de los Montes', country='Spain', latitude=39.5472,
                         longitude=-4.3486, source=IGN_SOURCE)
NEWPORT = MagnetometerStation(
    code='NEW', name='Newport', country='United States', latitude=48.2649, longitude=-117.1231,
    source=MagnetometerSource(name='U.S. Geological Survey (USGS)',
                              url='https://www.usgs.gov/programs/geomagnetism/science/newport-new',
                              license='Public domain', license_url='https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits'),
)
STATIONS = (*FMI_STATIONS, SPT, NEWPORT)

type HorizontalField = tuple[float, float]
type FieldMinutes = dict[datetime, HorizontalField]

REFERENCE_LENGTH_KM = 100.0
REFERENCE_BEARING_DEG = 90.0
REFERENCE_LOOP_RESISTANCE_OHM = 5.0
# Assumed uniform conductivity for the illustrative corridor, in S/m.
REFERENCE_RESISTIVITY_OHM_M = 1 / 0.031
REFERENCE_HISTORY_MINUTES = 360
REFERENCE_PROJECTION_MINUTES = 30
MU_0 = 4 * pi * 1e-7
HALF_SPACE_SCALE = 2e-6 * sqrt(REFERENCE_RESISTIVITY_OHM_M / (pi * MU_0 * MINUTE.total_seconds()))
HALF_SPACE_WEIGHTS = tuple(HALF_SPACE_SCALE * (sqrt(lag + 1) - sqrt(lag)) for lag in range(REFERENCE_HISTORY_MINUTES))


@dataclass(frozen=True)
class ReferenceField:
    time: datetime
    eastward_v_per_km: float


def reference_fields(minutes: FieldMinutes) -> list[ReferenceField]:
    """Convolve northward B increments with the uniform half-space step response."""
    changes: deque[float] = deque(maxlen=REFERENCE_HISTORY_MINUTES)
    fields = []
    previous = None
    for time, (north, _) in sorted(minutes.items()):
        if previous and time - previous[0] == MINUTE:
            changes.append(north - previous[1])
        else:
            changes.clear()
        if len(changes) == REFERENCE_HISTORY_MINUTES:
            # Analytically integrate the 1/sqrt(t) kernel over each constant-rate minute.
            eastward = -fsum(weight * change for weight, change in zip(HALF_SPACE_WEIGHTS, reversed(changes), strict=True))
            fields.append(ReferenceField(time, eastward))
        previous = (time, north)
    return fields


def baseline_reference_fields(minutes: FieldMinutes, latest: datetime) -> list[ReferenceField]:
    start = latest - REFERENCE_HISTORY_MINUTES * MINUTE
    baseline = {time: fields for time, fields in minutes.items() if start <= time <= latest}
    if len(baseline) != REFERENCE_HISTORY_MINUTES + 1 or latest not in baseline:
        return []

    # Holding B constant adds zero new increments while prior changes continue inducing E.
    last = baseline[latest]
    baseline.update((latest + lead * MINUTE, last) for lead in range(1, REFERENCE_PROJECTION_MINUTES + 1))
    fields = reference_fields(baseline)
    return [field for field in fields if field.time > latest] if fields and fields[0].time == latest else []


def line_current(field: ReferenceField) -> ReferenceLineCurrent:
    current = abs(field.eastward_v_per_km) * (REFERENCE_LENGTH_KM / REFERENCE_LOOP_RESISTANCE_OHM)
    return ReferenceLineCurrent(time=field.time, current_a=round(current, 4))


def reference_line(fields: list[ReferenceField], latest_field_at: datetime | None, now: datetime,
                   baseline: list[ReferenceField] | None = None) -> ReferenceLine:
    recent = [field for field in fields if now - RETAIN < field.time <= now]
    latest = recent[-1] if recent else None
    fresh = latest is not None and latest.time == latest_field_at and now - latest.time <= STANDARD_FRESHNESS
    peak = max((field for field in recent if now - field.time < PEAK_WINDOW),
               key=lambda field: (abs(field.eastward_v_per_km), field.time), default=None)
    voltage = abs(latest.eastward_v_per_km) * REFERENCE_LENGTH_KM if latest and fresh else None
    projection = [line_current(field) for field in baseline or [] if fresh and field.time > now]
    return ReferenceLine(
        station_code=NEWPORT.code, location='Western Montana, USA', length_km=REFERENCE_LENGTH_KM,
        bearing_deg=REFERENCE_BEARING_DEG, loop_resistance_ohm=REFERENCE_LOOP_RESISTANCE_OHM,
        ground_resistivity_ohm_m=REFERENCE_RESISTIVITY_OHM_M, history_minutes=REFERENCE_HISTORY_MINUTES,
        status='fresh' if fresh else 'stale' if latest else 'unavailable', observed_at=latest.time if latest else None,
        eastward_field_v_per_km=(round(latest.eastward_v_per_km, 6) or 0.0) if latest and fresh else None,
        induced_voltage_v=round(voltage, 4) if voltage is not None else None,
        current_a=round(voltage / REFERENCE_LOOP_RESISTANCE_OHM, 4) if voltage is not None else None,
        peak_30m_current_a=line_current(peak).current_a if peak else None,
        peak_30m_at=peak.time if peak else None,
        series=[line_current(field) for field in recent if now - field.time < HISTORY],
        current_projection=projection,
        projection_expires_at=latest.time + STANDARD_FRESHNESS if latest and projection else None,
    )


def horizontal_field(x: str, y: str) -> HorizontalField | None:
    north, east = float(x), float(y)
    # Horizontal components are well below the IAGA-2002 sentinels 88888 and 99999 nT.
    if abs(north) < 88888 and abs(east) < 88888:
        return north, east
    return None


def fmi_minutes(data: bytes) -> FieldMinutes:
    samples: dict[datetime, dict[int, HorizontalField]] = {}
    for line in data.decode('ascii', errors='replace').splitlines():
        fields = line.split()
        if len(fields) < 8:
            continue
        try:
            time = datetime(*map(int, fields[:6]), tzinfo=UTC)
            end = time.replace(second=0) + MINUTE
            vector = horizontal_field(*fields[6:8])
        except (ValueError, OverflowError):
            continue
        if vector is not None and time.second % 10 == 0:
            samples.setdefault(end, {})[time.second] = vector

    # Timestamp each full minute at its end, when all six samples are available.
    minutes: FieldMinutes = {}
    for end, minute in samples.items():
        if len(minute) == 6:
            north, east = zip(*minute.values())
            minutes[end] = (sum(north) / 6, sum(east) / 6)
    return minutes


def iaga_minutes(payload: bytes) -> FieldMinutes:
    minutes: FieldMinutes = {}
    for line in payload.decode('ascii', errors='replace').splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        try:
            time = datetime.fromisoformat(f'{fields[0]}T{fields[1]}')
            vector = horizontal_field(*fields[3:5])
        except ValueError:
            continue
        if vector is not None and time.second == time.microsecond == 0 and time.tzinfo is None:
            minutes[time.replace(tzinfo=UTC)] = vector
    return minutes


def ign_minutes(data: bytes, days: tuple[date, date]) -> FieldMinutes:
    minutes: FieldMinutes = {}
    member_limit = 150 * 1024
    with ZipFile(BytesIO(data)) as archive:
        names = set(archive.namelist())
        for day in days:
            filename = f'spt{day:%Y%m%d}vmin.min'
            if filename not in names:
                continue
            with archive.open(filename) as member:
                payload = member.read(member_limit + 1)
            if len(payload) > member_limit:
                raise UpstreamUnavailable
            minutes.update((time, field) for time, field in iaga_minutes(payload).items() if time.date() == day)
    return minutes


def minute_variations(minutes: FieldMinutes) -> list[MagneticVariation]:
    points = []
    for time, vector in sorted(minutes.items()):
        previous = minutes.get(time - MINUTE)
        if previous is not None:
            north, east = vector
            points.append(MagneticVariation(time=time, nt_per_min=round(hypot(north - previous[0], east - previous[1]), 3)))
    return points


async def read_station(client: httpx.AsyncClient, station: MagnetometerStation, now: datetime) -> FieldMinutes:
    try:
        if station.source == FMI_SOURCE:
            code = station.code
            response = await read_response(client, 'GET', FMI_BASE, f'{FMI_PATH}{code}/{code}data_24.txt', None,
                                           deadline=6, max_bytes=600 * 1024, accepted=(200,))
            minutes = fmi_minutes(response.content)
        elif station.code == NEWPORT.code:
            end = now.replace(second=0, microsecond=0)
            params = {'id': station.code, 'elements': 'X,Y', 'type': 'adjusted', 'sampling_period': '60',
                      'format': 'iaga2002', 'starttime': (end - RETAIN).isoformat(), 'endtime': end.isoformat()}
            response = await read_response(client, 'GET', USGS_BASE, '/ws/data/', None, deadline=10,
                                           max_bytes=150 * 1024, accepted=(200,), params=params)
            minutes = iaga_minutes(response.content)
        else:
            days = ((now - RETAIN).date(), now.date())
            params = {'p_p_id': IGN_PORTLET, 'p_p_lifecycle': '2', 'p_p_resource_id': 'uploadFile'}
            fields = {'comboPueblo': 'pt', 'startDate': days[0].strftime('%d/%m/%Y'),
                      'endDate': days[1].strftime('%d/%m/%Y'), 'dif': '2', 'definitivos': 'false'}
            response = await read_response(client, 'POST', IGN_BASE, IGN_PATH, None, deadline=6,
                                           max_bytes=100 * 1024, accepted=(200,), params=params,
                                           data={f'_{IGN_PORTLET}_{name}': value for name, value in fields.items()})
            minutes = ign_minutes(response.content, days)
    except (UpstreamUnavailable, BadZipFile, InvalidCompression, NotImplementedError, RuntimeError):
        return {}
    return {time: vector for time, vector in minutes.items() if now - RETAIN - MINUTE < time <= now}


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
