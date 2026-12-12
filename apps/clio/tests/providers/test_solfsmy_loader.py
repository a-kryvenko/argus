import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from clio.config import load_observation_config
from clio.ingestion import collect_numeric as live_numeric
from clio.ingestion.utils.products import PRODUCTS
from clio.providers import solfsmy as loader
from clio.providers._contract import archive_downloads

TEXT = '# YYYY DDD JD F10 F81c S10 S81c M10 M81c Y10 Y81c Ssrc\n' + (
    '2026 258 2461299.0 106.5 111.4 113.8 111.8 144.1 134.9 133.2 133.6 1E11\n'
    '2026 259 2461300.0 99.7 111.2 113.3 111.8 142.0 134.7 130.5 133.5 1E11\n')
NOW = datetime(2026, 11, 1, tzinfo=UTC)


def test_published_means_use_actual_window_end_without_recalculation():
    frame = loader.parse_solfsmy_means(TEXT)
    last = frame.loc[frame.observed_at.eq(pd.Timestamp('2026-10-26T12:00Z'))].set_index('metric')
    assert last.value.to_dict() == {
        'f10_7_81mean': 111.2, 's10_81mean': 111.8, 'm10_81mean': 134.7, 'y10_81mean': 133.5}
    assert frame.observed_at.nunique() == 2


@pytest.mark.parametrize('text', ['2026 259 1 2', TEXT + TEXT.splitlines()[-1],
                                   TEXT.replace('2026 259', '2025 366')])
def test_invalid_or_duplicate_dates_and_format_fail(text):
    with pytest.raises(ValueError):
        loader.parse_solfsmy_means(text)


def test_invalid_mean_is_not_filled_from_daily_value():
    frame = loader.parse_solfsmy_means(TEXT.replace('134.7', '-1').replace('133.5', 'NaN'))
    last = frame.loc[frame.observed_at.eq(pd.Timestamp('2026-10-26T12:00Z'))].set_index('metric')
    assert set(last.value.dropna().index) == {'f10_7_81mean', 's10_81mean'}
    assert last.quality['m10_81mean'] == 'flagged'
    assert last.quality['y10_81mean'] == 'missing'


def test_archive_download_once_and_live_receipt_keeps_window_date(monkeypatch):
    response = Mock(text=TEXT)
    download = Mock(return_value=response)
    monkeypatch.setattr(loader.requests, 'get', download)
    with archive_downloads():
        frame = loader.fetch_means(NOW-timedelta(days=14), NOW)
        assert len(frame) == 8
        assert loader.fetch_means(NOW-timedelta(days=5), NOW).empty
    download.assert_called_once_with(loader.SOLFSMY_URL, timeout=120)
    live = loader.fetch_means(NOW-timedelta(days=14), NOW)
    assert live.observed_at.max() == pd.Timestamp('2026-10-26T12:00Z')


def test_collection_reads_delayed_mean_and_batches_solar_metrics(monkeypatch):
    frame = loader.parse_solfsmy_means(TEXT).assign(received_at=NOW, source_product='solfsmy.means')
    source = Mock(return_value=frame)
    monkeypatch.setitem(PRODUCTS, 'solfsmy.means', replace(PRODUCTS['solfsmy.means'], live=source))
    session = AsyncMock()
    session.execute.return_value = Mock(rowcount=6, scalar_one=lambda: True)
    context = AsyncMock()
    context.__aenter__.return_value = session
    monkeypatch.setattr(live_numeric, 'get_db_session', Mock(return_value=context))
    metrics = ['s10_81mean', 'm10_81mean', 'y10_81mean']
    report = asyncio.run(live_numeric.collect_numeric(load_observation_config(), metrics, now=NOW))
    assert [failure.target for failure in report.failures] == []
    assert report.details['downloaded_measurements'] == 8
    assert report.details['selected_measurements'] == report.details['stored_measurements'] == 6
    source.assert_called_once()
    assert source.call_args.args[-2] == NOW-timedelta(days=14)


def test_cleanup_retains_published_means_for_their_collection_horizon(monkeypatch):
    from clio.ingestion import cleanup
    session = AsyncMock()
    session.execute.return_value = Mock(rowcount=0)
    @asynccontextmanager
    async def connection():
        yield session
    monkeypatch.setattr(cleanup, 'get_db_session', connection)
    config = load_observation_config().model_copy(deep=True)
    config.observations = {metric: config.observations[metric]
                           for metric in ('s10_81mean', 'm10_81mean', 'y10_81mean')}
    asyncio.run(cleanup.cleanup(config, NOW))
    statement = session.execute.call_args_list[0].args[0].compile(compile_kwargs={'render_postcompile': True})
    assert NOW-timedelta(days=14) in statement.params.values()
    assert NOW-timedelta(days=6) in statement.params.values()
    assert all(metric in statement.params.values() for metric in ('s10_81mean', 'm10_81mean', 'y10_81mean'))
