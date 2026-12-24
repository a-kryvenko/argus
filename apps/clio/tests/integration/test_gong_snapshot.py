"""The GONG collector stores original objects and metadata without local archives."""
import asyncio
from datetime import UTC, datetime, timedelta
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from clio.db.models.file_observation import FileObservation
from clio.db.models.observation import Observation
from sqlalchemy import select


def test_gong_collection_writes_s3_reference_and_retains_existing_snapshot(file_database,monkeypatch):
    from clio.backfill.providers import gong as provider
    from clio.config import load_observation_config
    from clio.ingestion.extras import gong
    now = datetime.now(UTC).replace(minute=30,second=0,microsecond=0)
    observed = now.replace(minute=0) - timedelta(hours=1)
    monkeypatch.setattr(provider,'candidates',Mock(return_value=pd.DataFrame([{'timestamp': observed,'gong_url': 'https://example.test/gong.fits'}])) )
    picture = fits.PrimaryHDU(np.ones((2, 2), dtype='float32'))
    picture.header['TELESCOP'] = 'GONG'
    picture.header['IMTYPE'] = 'MAGNETIC'
    picture.header['MAPDATE'] = observed.date().isoformat()
    picture.header['MAPTIME'] = observed.strftime('%H:%M:%S')
    contents = BytesIO()
    picture.writeto(contents)
    download = Mock(return_value=contents.getvalue())
    monkeypatch.setattr(provider,'download',download)
    async def check():
        config = load_observation_config()
        first = await gong.collect(config.observations['gong'], source='gong.archive', now=now)
        assert first.received == 1 and first.failed == 0
        assert first.latest_observed_at == observed.isoformat()
        await gong.collect(config.observations['gong'], source='gong.archive', now=now)
        assert download.call_count == 1
        with file_database.connect() as connection:
            row = connection.execute(select(FileObservation.file_id, FileObservation.details)).one()
            assert row[0] is not None
            assert row[1]['source_url'] == 'https://example.test/gong.fits'
            assert connection.execute(select(Observation.observed_at, Observation.metric, Observation.value)).all() == [
                (observed, 'gong.zqs', str(row[0])),
            ]
    asyncio.run(check())
@pytest.mark.anyio
async def test_ingestion_lock_does_not_hold_a_postgres_transaction(file_database):
    from clio.db.locks import ingestion_lock
    from sqlalchemy import text

    number = 735001
    async with ingestion_lock(number) as acquired:
        with file_database.connect() as observer:
            assert acquired
            rows = observer.scalars(text("""
                SELECT activity.state FROM pg_stat_activity activity JOIN pg_locks locks USING (pid)
                WHERE activity.datname = current_database() AND locks.locktype = 'advisory'
                  AND locks.objid = :number
            """), {'number': number}).all()
            assert rows == ['idle']


@pytest.mark.anyio
async def test_file_lock_capacity_reports_busy_without_waiting(file_database):
    from contextlib import AsyncExitStack

    from clio.db.locks import _LOCK_CONNECTION_LIMIT, ingestion_lock

    async with AsyncExitStack() as stack:
        for index in range(_LOCK_CONNECTION_LIMIT):
            assert await stack.enter_async_context(ingestion_lock(735100 + index))
        async with asyncio.timeout(1), ingestion_lock(735200) as acquired:
            assert not acquired

    async with ingestion_lock(735200) as acquired:
        assert acquired
