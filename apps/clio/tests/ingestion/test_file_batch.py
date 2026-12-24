import zlib
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from clio.db.locks import ingestion_lock
from clio.ingestion.file_batch import Candidate, FileContent, collect_file_slots
from clio.ingestion.report import JobStatus
from clio.ingestion.utils.file_observations import find, save
from clio.ingestion.utils.products import file_lock


@pytest.mark.anyio
async def test_shared_collector_reuses_files_and_reports_each_slot_outcome(storage, tmp_path):
    start = datetime(2026, 12, 1, tzinfo=UTC)
    retained, received, failed, missing = (start + timedelta(hours=offset) for offset in range(4))
    path = tmp_path / 'original.fits'
    path.write_bytes(b'old FITS')
    (await save(path, observation='gong', source_product='gong.archive', observed_at=retained))
    discovery = Mock(return_value=[Candidate(received, b'new FITS'), Candidate(failed, None)])

    async def download(candidate, destination):
        if candidate.payload is None:
            raise OSError('source unavailable')
        destination.write_bytes(candidate.payload)
        return FileContent(candidate.slot)

    options = {
        'observation': 'gong', 'source': 'gong.archive',
        'required': [retained, received, failed, missing], 'find_retained': lambda: find('gong'),
        'slot_for': lambda observed: observed, 'candidates': discovery, 'download': download, 'extension': '.fits',
    }

    async with ingestion_lock(file_lock('gong.archive')):
        assert (await collect_file_slots(**options)).status == JobStatus.BUSY
    discovery.assert_not_called()
    report = (await collect_file_slots(**options))
    assert report.status == JobStatus.PARTIAL
    assert report.retained == 1
    assert len(report.receipts) == 2
    assert report.missing == 2
    assert report.errors == ['source unavailable']
    discovery.assert_called_once_with({received, failed, missing})
    assert [row['observed_at'] for row in (await find('gong'))] == [received, retained]


@pytest.mark.anyio
@pytest.mark.parametrize('error', [EOFError('truncated gzip'), zlib.error('corrupt gzip')])
async def test_corrupt_original_falls_through_to_the_next_candidate(storage, error):
    slot = datetime(2026, 12, 1, tzinfo=UTC)

    async def download(candidate, destination):
        if candidate.payload is None:
            raise error
        destination.write_bytes(candidate.payload)
        return FileContent(candidate.slot)

    report = await collect_file_slots(
        observation='gong', source='gong.archive', required=[slot], find_retained=lambda: find('gong'),
        slot_for=lambda observed: observed, download=download, extension='.fits',
        candidates=lambda pending: [Candidate(slot, None), Candidate(slot, b'valid FITS')],
    )
    assert report.errors == [str(error)]
    assert report.missing == 0
    assert [row['observed_at'] for row in report.receipts] == [slot]
