"""Archive values complete hourly and raw storage without replacing live ones."""
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pandas as pd
import pytest
from clio.backfill import goes
from clio.backfill import numeric as backfill
from clio.config import ClioObservations, load_observation_config
from clio.db.models.observation import Observation
from clio.db.models.raw_observation import RawObservation
from clio.db.session import get_db_session
from sqlalchemy import func, insert, select

NOW = datetime(2026, 12, 2, tzinfo=UTC)
DAY = NOW - timedelta(days=1)


def archive(monkeypatch, product, rows):
    loader = Mock(return_value=pd.DataFrame(rows, columns=['metric', 'value', 'observed_at']))
    monkeypatch.setattr(backfill, 'historical_loaders', lambda: {product: loader})
    return loader


async def run(metric):
    policy = load_observation_config().observations[metric].model_copy(update={'backfill_days': 1})
    async with get_db_session() as session:
        return await backfill.backfill_numeric(
            session, ClioObservations.model_construct(observations={metric: policy}), [metric], now=NOW)


@pytest.mark.anyio
async def test_archived_wind_never_mixes_into_live_hours(file_database, monkeypatch):
    # The live feed measured this hour at L1 but had no usable speed.
    with file_database.begin() as connection:
        connection.execute(insert(Observation), [
            {'observed_at': DAY, 'metric': 'wind.basis', 'value': 'l1'},
            {'observed_at': DAY, 'metric': 'wind.bz', 'value': '-4'},
        ])
    archive(monkeypatch, 'omni.hourly', [('v', 400., DAY + timedelta(hours=hour)) for hour in range(24)])
    report = await run('v')
    assert report.status == 'complete' and report.details['stored_measurements'] == 23
    with file_database.connect() as connection:
        hours = connection.execute(select(Observation.observed_at, Observation.metric, Observation.value)
                                   .where(Observation.observed_at < DAY + timedelta(hours=2))).all()
    assert set(hours) == {
        (DAY, 'wind.basis', 'l1'), (DAY, 'wind.bz', '-4'),
        (DAY + timedelta(hours=1), 'wind.basis', 'near_earth'), (DAY + timedelta(hours=1), 'wind.v', '400.0'),
    }


@pytest.mark.anyio
async def test_minute_flux_completes_raw_storage(file_database, monkeypatch):
    with file_database.begin() as connection:
        connection.execute(insert(RawObservation).values(
            observed_at=DAY, received_at=NOW, metric='xrs.a', source='swpc.goes.xrs', value='1e-08', quality='good'))
    minutes = pd.date_range(DAY, periods=24 * 60, freq='min')
    loader = archive(monkeypatch, 'goes.xrs', [('xrs_a', 2e-8, at) for at in minutes])
    report = await run('xrs_a')
    assert report.status == 'complete' and report.details['stored_measurements'] == 24 * 60 - 1
    await run('xrs_a')
    loader.assert_called_once()
    with file_database.connect() as connection:
        assert connection.scalar(select(RawObservation.value).where(RawObservation.observed_at == DAY)) == '1e-08'
        assert connection.scalar(select(func.count()).select_from(Observation)) == 0


@pytest.mark.anyio
async def test_goes_archive_fills_hourly_means_once(file_database, monkeypatch):
    times = pd.date_range(DAY, periods=48, freq='30min')
    values = {name: 2. for name in goes.RAW_NAMES}
    frame = pd.DataFrame({'timestamp': times, **values})
    frame['goes_mgii_index'] = [0.2, 0.4] * 24
    frame['goes_xray_background_timestamp'] = pd.Timestamp(DAY - timedelta(days=1))
    frames = Mock(return_value=[frame])
    monkeypatch.setattr(goes, '_archive_frames', frames)
    with file_database.begin() as connection:
        connection.execute(insert(Observation).values(observed_at=DAY, metric='goes.mgii.index', value='0.9'))

    report = await goes.backfill_goes(1, now=NOW)
    assert report.status == 'complete'
    await goes.backfill_goes(1, now=NOW)
    frames.assert_called_once()
    with file_database.connect() as connection:
        stored = {(at, metric): float(value) for at, metric, value in connection.execute(
            select(Observation.observed_at, Observation.metric, Observation.value))}
    assert stored[DAY, 'goes.mgii.index'] == 0.9
    assert stored[DAY + timedelta(hours=1), 'goes.mgii.index'] == pytest.approx(0.3)
    # The daily background keeps its own day's label.
    assert {at for at, metric in stored if metric == 'goes.xray.background'} == {DAY - timedelta(days=1)}


@pytest.mark.anyio
async def test_unavailable_goes_archive_is_reported(file_database, monkeypatch):
    monkeypatch.setattr(goes, '_archive_frames', Mock(side_effect=ValueError('No archive')))
    report = await goes.backfill_goes(1, now=NOW)
    assert report.status == 'partial'
    assert [(failure.target, failure.message) for failure in report.failures] == [('goes', 'No archive')]
