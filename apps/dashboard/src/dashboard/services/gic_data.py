"""Minute magnetometer observations and station feeds."""
from datetime import UTC, date, datetime, timedelta
from io import BytesIO
from math import hypot
from zipfile import BadZipFile, ZipFile
from zlib import error as InvalidCompression

import httpx
from gic import (
    MINUTE,
    NEWPORT_CODE,
    USGS_BASE,
    USGS_LICENSE,
    USGS_LICENSE_URL,
    FieldMinutes,
    HorizontalField,
    horizontal_field,
)

from dashboard.schemas.gic import (
    MagneticVariation,
    MagnetometerSource,
    MagnetometerStation,
)
from dashboard.services.upstream import UpstreamUnavailable, read_response

HISTORY = timedelta(hours=6)
PEAK_WINDOW = timedelta(minutes=30)
RETAIN = timedelta(days=1)
FMI_BASE = 'https://space.fmi.fi'
FMI_PATH = '/image/realtime/UT/'
IGN_BASE = 'https://www.ign.es'
IGN_PATH = '/web/ign/portal/gmt-observatorios'
IGN_PORTLET = 'IGNGMTObservatorios_WAR_IGNGMTObservatoriosportlet'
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
    code=NEWPORT_CODE, name='Newport', country='United States', latitude=48.2649, longitude=-117.1231,
    source=MagnetometerSource(name='U.S. Geological Survey (USGS)',
                              url='https://www.usgs.gov/programs/geomagnetism/science/newport-new',
                              license=USGS_LICENSE, license_url=USGS_LICENSE_URL),
)
STATIONS = (*FMI_STATIONS, SPT, NEWPORT)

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
