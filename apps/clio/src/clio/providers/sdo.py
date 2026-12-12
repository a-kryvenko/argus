"""Download public AIA browse images and scientific AIA/HMI observations.

Scientific 1024-pixel NRT and 4096-pixel FITS preserve their source resolution.
Neither is labelled as calibrated or as a ready-to-use encoder input.
Calibration and construction of a registered encoder tensor are separate steps.
"""
import hashlib
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import monotonic

import requests
from clio_contracts.observationcatalog import SDO_CHANNELS

SDO_AIA_NRT_URL = 'https://jsoc1.stanford.edu/data/aia/synoptic/nrt'
SDO_HMI_NRT_URL = 'https://jsoc1.stanford.edu/data/hmi/fits'
SDO_AIA_BROWSE_URL = 'https://sdo.gsfc.nasa.gov/assets/img/latest'

MAX_DOWNLOAD_BYTES = 128 * 1024 * 1024
MAX_BROWSE_BYTES = 32 * 1024 * 1024


def _utc(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    if value.tzinfo is None:
        raise ValueError('Expected timezone-aware timestamp')
    return value.astimezone(UTC)


def fits_observed_at(header):
    from astropy.time import Time
    # T_OBS in HMI products is usually explicitly TAI, not UTC.
    value = header.get('T_OBS') or header.get('DATE_OBS') or header.get('DATE-OBS')
    if not value:
        raise ValueError('Missing FITS observation time')
    value = str(value).strip()
    scale = str(header.get('TIMESYS', 'UTC')).strip().lower()
    if value.endswith(('_TAI', '_UTC')):
        value, scale = value.rsplit('_', 1)
        scale = scale.lower()
        date, time = value.split('_', 1)
        value = date.replace('.', '-') + 'T' + time
    elif len(value) == 10 and header.get('TIME-OBS'):
        value += 'T' + header['TIME-OBS']
    return Time(value.rstrip('Z'), scale=scale).utc.to_datetime(timezone=UTC)


def read_native_fits(path, channel, *, slot, now, tolerance_seconds=120):
    import numpy as np
    from astropy.io import fits
    definition = SDO_CHANNELS.get(channel)
    if definition is None or not definition.nrt:
        raise ValueError('Clio accepts real observations only')
    aia = definition.instrument == 'AIA'
    slot, now = _utc(slot), _utc(now)
    if slot.minute or slot.second or slot.microsecond or tolerance_seconds < 0:
        raise ValueError('Expected whole UTC hour and nonnegative time tolerance')
    with fits.open(path, memmap=False) as hdus:
        hdu = next((h for h in hdus if h.data is not None and h.data.ndim == 2), None)
        if hdu is None:
            raise ValueError('FITS has no 2D image')
        header = hdu.header.copy()
        # Match downstream AIA acceptance of informational bit 30.
        allowed = 1 << 30 if aia else 0
        if int(header.get('QUALITY', 0)) & ~allowed:
            raise ValueError('FITS quality flags reject this observation')
        observed = fits_observed_at(header)
        if observed > now or abs((observed - slot).total_seconds()) > tolerance_seconds:
            raise ValueError('Stale/future FITS or observation does not match requested slot')
        data = np.asarray(hdu.data, dtype=np.float32).copy()
    if data.shape not in ((1024, 1024), (4096, 4096)):
        raise ValueError(f'Expected scientific 1024x1024 or 4096x4096 FITS; received {data.shape}')
    instrument = str(header.get('INSTRUME', '')).upper()
    if aia:
        if definition.instrument not in instrument or int(header.get('WAVELNTH', -1)) != definition.wavelength:
            raise ValueError('FITS instrument/wavelength does not match requested AIA channel')
    else:
        units = str(header.get('BUNIT', '')).strip().lower()
        if definition.instrument not in instrument or units not in {'gauss', 'g'}:
            raise ValueError('FITS instrument/units do not match requested HMI channel')
    if not np.isfinite(data).any():
        raise ValueError('FITS has no finite measurements')
    with Path(path).open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return data, {'channel': channel, 'slot_at': slot.isoformat(), 'observed_at': observed.isoformat(),
                      'available_at': now.isoformat(), 'sha256': digest, 'native_shape': list(data.shape),
                      'header': {name: list(header[name]) if name in ('COMMENT', 'HISTORY') else header[name]
                              for name in header},
                      'preprocessing': 'fits-unregistered-v1'}


def download_file(url, path, *, session=None):
    client = session or requests
    deadline = monotonic() + 120
    with client.get(url, stream=True, timeout=(10, 60)) as response:
        response.raise_for_status()
        size = 0
        with path.open('wb') as stream:
            for block in response.iter_content(1024 * 1024):
                if monotonic() > deadline:
                    raise requests.Timeout('SDO download exceeded total time budget')
                size += len(block)
                if size > MAX_DOWNLOAD_BYTES:
                    raise ValueError('Oversized SDO FITS download')
                stream.write(block)


def observation_url(channel: str, slot: datetime | str) -> str:
    """Public numeric NRT products; HMI filenames use nominal TAI hours."""
    slot = _utc(slot)
    definition = SDO_CHANNELS.get(channel)
    if definition is None or not definition.nrt or slot.minute or slot.second or slot.microsecond:
        raise ValueError('Expected observed channel and whole UTC hour')
    if definition.instrument == 'AIA':
        return (f'{SDO_AIA_NRT_URL}/{slot:%Y/%m/%d/H%H00}/'
                f'AIA{slot:%Y%m%d_%H0000}_{definition.wavelength:04d}.fits')
    return f'{SDO_HMI_NRT_URL}/{slot:%Y/%m/%d}/hmi.M_720s_nrt.{slot:%Y%m%d_%H0000}_TAI.fits'


def download_browse_file(channel: str, path: Path) -> datetime | None:
    definition = SDO_CHANNELS.get(channel)
    if definition is None or not definition.browse:
        raise ValueError('Expected SDO browse channel')
    url = f'{SDO_AIA_BROWSE_URL}/latest_4096_{definition.wavelength:04d}.jpg'
    started = monotonic()
    with requests.get(url, stream=True, timeout=(10, 45)) as response:
        response.raise_for_status()
        length = 0
        with path.open('wb') as stream:
            for block in response.iter_content(1024 * 1024):
                length += len(block)
                if length > MAX_BROWSE_BYTES or monotonic()-started > 90:
                    raise ValueError('SDO browse download exceeds size/time limit')
                stream.write(block)
        updated = response.headers.get('last-modified')
        try:
            updated = parsedate_to_datetime(updated) if updated else None
        except (TypeError, ValueError, OverflowError):
            updated = None
        return updated

