import gzip
import io
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from clio.backfill.providers import gong as provider
from clio.ingestion.extras import gong

NOW = datetime(2026, 9, 29, 12, tzinfo=UTC)


def magnetogram(at):
    import numpy as np
    from astropy.io import fits

    buffer = io.BytesIO()
    hdu = fits.PrimaryHDU(np.zeros((180, 360), dtype='float32'))
    hdu.header['TELESCOP'] = 'NSO-GONG'
    hdu.header['IMTYPE'] = 'MAGNETIC'
    hdu.header['MAPDATE'] = at.date().isoformat()
    hdu.header['MAPTIME'] = at.strftime('%H:%M')
    hdu.writeto(buffer)
    return buffer.getvalue()


def test_provider_candidates_use_observed_time_and_bound_range(monkeypatch):
    response = Mock(status_code=200, text='''
        <a href="mrzqs260929t1154c.fits.gz">latest</a>
        <a href="mrzqs260929t1254c.fits.gz">future</a>
        <a href="https://other.example/mrzqs260929t1054c.fits.gz">external</a>
        <a href="mrzqs260928t1154c.fits.gz">old</a>''')
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    result = provider.candidates(NOW-timedelta(hours=3), NOW)
    assert result.to_dict('records') == [{'timestamp': NOW-timedelta(minutes=6),
                                           'gong_url': provider.ARCHIVE_URL+'202609/mrzqs260929/mrzqs260929t1154c.fits.gz'}]


def test_archive_404_is_an_unpublished_gap(monkeypatch):
    response = Mock(status_code=404)
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    assert provider.candidates(NOW-timedelta(days=1), NOW).empty
    response.raise_for_status.assert_not_called()


def test_compressed_original_has_bounded_expansion(monkeypatch):
    from unittest.mock import MagicMock
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [gzip.compress(b'a'*1000)]
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    monkeypatch.setattr(provider, 'MAX_FITS_BYTES', 100)
    with pytest.raises(ValueError, match='original exceeds'):
        provider.download('https://provider.example/test.fits.gz')


def test_http_read_module_does_not_import_private_code_or_downloader():
    result = subprocess.run([sys.executable, '-c', '''
import sys
import clio.ingestion.extras.gong
assert not any(name.startswith('forecast_core') for name in sys.modules)
assert 'clio.backfill.providers.gong' not in sys.modules
assert 'astropy' not in sys.modules
'''], capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('invalid', ['bytes', 'time'])
def test_gong_rejects_bad_format_or_time(invalid):
    content = b'not a magnetogram' if invalid == 'bytes' else magnetogram(NOW - timedelta(hours=1))
    with pytest.raises(ValueError):
        provider.validate_magnetogram(content, NOW)


@pytest.mark.anyio
async def test_complete_backfill_uses_db_references_without_source_download(storage, monkeypatch):
    from clio.config import load_observation_config
    policy = load_observation_config().observations['gong'].model_copy(update={'backfill_days': 1})
    start = NOW - timedelta(days=1)
    rows = [{'observed_at': start+timedelta(hours=i), 'source_product': 'gong.archive', 'file_id': i} for i in range(24)]
    monkeypatch.setattr(gong, 'find', AsyncMock(return_value=rows))
    monkeypatch.setattr(provider, 'candidates', Mock(side_effect=AssertionError('No provider listing')))
    report = (await (gong.collect(
        policy, source='gong.archive', now=NOW,
    )))
    assert report.status == 'complete' and report.retained == 24


@pytest.mark.anyio
async def test_hourly_gong_uses_first_valid_file_inside_hour(storage, monkeypatch):
    from clio.config import ClioObservations
    from clio.db.models.observation import Observation
    from clio.db.models.raw_observation import RawObservation
    from clio.ingestion.normalize import refresh_normalized_observations
    from clio.ouroboros._storage import save_observations
    from sqlalchemy import select

    hour = NOW - timedelta(hours=1)
    rows = []
    for minute in (59, 3, 0, 1, 60, 2):
        at = hour + timedelta(minutes=minute)
        rows.append(RawObservation(
            observed_at=at, received_at=NOW, metric="gong.zqs", source="swpc.gong.zqs",
            value=f"{provider.LIVE_URL}mrzqs{at:%y%m%dt%H%M}c.fits.gz",
            quality="bad" if minute == 0 else "good",
        ))
    await save_observations(rows)
    original = magnetogram(hour + timedelta(minutes=3))
    download = Mock(side_effect=[EOFError("truncated gzip"), b"invalid", original])
    monkeypatch.setattr(provider, "download", download)
    report = await refresh_normalized_observations(ClioObservations(observations={}), NOW)
    assert report.status == "complete"
    assert [call.args[0] for call in download.call_args_list] == [rows[3].value, rows[5].value, rows[1].value]
    [file] = storage.files()
    with storage.engine.connect() as connection:
        assert connection.execute(select(Observation.observed_at, Observation.metric, Observation.value)).one() == (
            hour, "gong.zqs", str(file["id"]),
        )
    assert storage.objects[file["bucket"], file["key"]][0] == original
