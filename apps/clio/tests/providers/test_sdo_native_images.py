from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from astropy.io import fits
from clio.files.sdo import fits_observed_at, observation_url, validate_native_fits

SLOT = datetime(2026, 9, 30, 6, tzinfo=UTC)


def test_hmi_tai_is_not_mistaken_for_utc():
    observed = fits_observed_at({'T_OBS': '2026.09.30_06:00:00.000_TAI'})
    assert observed == SLOT - timedelta(seconds=37)


def test_date_and_time_are_combined():
    assert fits_observed_at({'DATE-OBS': '2026-09-30', 'TIME-OBS': '06:00:00'}) == SLOT


def test_scientific_url_uses_canonical_band_and_source_filename():
    assert observation_url('094', SLOT).endswith('/2026/09/30/H0600/AIA20260930_060000_0094.fits')
    with pytest.raises(ValueError, match='Expected observed channel'):
        observation_url('1700', SLOT)


def test_stale_current_image_is_not_a_live_observation(tmp_path):
    path = tmp_path / 'current.fts'
    header = fits.Header({'DATE_OBS': '2023-07-11T18:07:07', 'INSTRUME': 'AIA_1', 'WAVELNTH': 171})
    fits.writeto(path, np.ones((1024, 1024), dtype=np.float32), header)
    with pytest.raises(ValueError, match='Stale'):
        validate_native_fits(path, '171', slot=SLOT, now=SLOT + timedelta(hours=1))


def test_valid_aia_original_returns_its_observation_time(tmp_path):
    path = tmp_path / 'aia.fits'
    observed = SLOT + timedelta(seconds=9)
    header = fits.Header({'DATE-OBS': observed.isoformat().replace('+00:00', ''),
                          'INSTRUME': 'AIA_1', 'WAVELNTH': 171})
    fits.writeto(path, np.ones((1024, 1024), dtype=np.float32), header)
    assert validate_native_fits(path, '171', slot=SLOT, now=SLOT + timedelta(hours=1)) == observed


def test_valid_hmi_original_is_accepted(tmp_path):
    path = tmp_path / 'los.fts'
    header = fits.Header({'DATE-OBS': SLOT.isoformat().replace('+00:00', ''), 'INSTRUME': 'HMI', 'BUNIT': 'Gauss'})
    fits.writeto(path, np.ones((1024, 1024), dtype=np.float32), header)
    assert validate_native_fits(path, 'hmi_m', slot=SLOT, now=SLOT + timedelta(minutes=1)) == SLOT


@pytest.mark.parametrize('channel, flags, accepted', [
    ('171', 1, False), ('171', 1 << 30, True), ('hmi_m', 1 << 30, False),
])
def test_fits_quality_flags_are_checked(tmp_path, channel, flags, accepted):
    path = tmp_path / 'flagged.fits'
    header = fits.Header({'DATE-OBS': SLOT.isoformat().replace('+00:00', ''), 'INSTRUME': 'AIA' if channel == '171' else 'HMI',
                          'WAVELNTH': 171, 'BUNIT': 'Gauss', 'QUALITY': flags})
    fits.writeto(path, np.ones((1024, 1024), dtype=np.float32), header)
    if accepted:
        assert validate_native_fits(path, channel, slot=SLOT, now=SLOT + timedelta(minutes=1)) == SLOT
    else:
        with pytest.raises(ValueError, match='quality flags'):
            validate_native_fits(path, channel, slot=SLOT, now=SLOT + timedelta(minutes=1))
