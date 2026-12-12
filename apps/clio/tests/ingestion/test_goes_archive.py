import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pandas as pd
import pytest
from clio.ingestion.extras import goes, gong

NOW = datetime(2026, 11, 2, 10, 30, tzinfo=UTC)


@pytest.mark.anyio
async def test_goes_stores_source_samples_directly_in_s3(storage, monkeypatch):
    frame = pd.DataFrame([{'timestamp': pd.Timestamp(NOW-timedelta(minutes=10)), 'goes_euv_256': 2.5}])
    monkeypatch.setattr(goes, 'source_frames', Mock(return_value=[frame]))
    batch = (await goes.download_snapshots(NOW-timedelta(hours=1), NOW, False, source='goes.live', resolution_minutes=60))
    row = batch.receipts[0]
    content = next(iter(storage.objects.values()))[0]
    assert json.loads(content)[0]['goes_euv_256'] == 2.5
    assert not {'raw_path', 'features'}.intersection(row)
    assert row['file_id']


@pytest.mark.anyio
async def test_goes_retains_registered_days_without_downloading(storage, monkeypatch):
    slot = NOW.replace(hour=0, minute=0)
    saved = {'slot_at': slot, 'observed_at': slot, 'source_product': 'goes.archive', 'file_id': 'existing'}
    monkeypatch.setattr(goes, 'source_frames', Mock(side_effect=AssertionError('No source downloads')))
    batch = (await goes.download_snapshots(slot, slot+timedelta(days=1), True, {(slot, 'goes.archive'): saved},
                                   source='goes.archive', resolution_minutes=1440))
    assert batch.receipts == [saved]
    assert not storage.objects


@pytest.mark.anyio
async def test_goes_backfill_groups_all_days_in_each_configured_slot(storage, monkeypatch):
    start = pd.Timestamp(NOW).floor('2880min')
    days = pd.date_range(start, periods=4, freq='D')
    frames = [pd.DataFrame({'timestamp': [day + pd.Timedelta(hours=1)], 'goes_euv_256': [index]})
              for index, day in enumerate(days)]
    source = Mock(return_value=frames)
    monkeypatch.setattr(goes, 'source_frames', source)
    result = (await goes.download_snapshots(
        start, start + pd.Timedelta(days=4), True, source='goes.archive', resolution_minutes=2880,
    ))
    assert [row['observed_at'] for row in result.receipts] == [
        days[index] + pd.Timedelta(hours=1) for index in (1, 3)
    ]
    assert source.call_args.kwargs['days'].equals(days)
    assert [[sample['goes_euv_256'] for sample in json.loads(file[0])]
            for file in storage.objects.values()] == [[0, 1], [2, 3]]


@pytest.mark.parametrize('freshness,expected', [(5, 'partial'), (30, 'complete')])
@pytest.mark.anyio
async def test_live_goes_respects_freshness(storage, monkeypatch, freshness, expected):
    from clio.config import load_observation_config
    config = load_observation_config().model_copy(deep=True)
    config.observations['goes'].freshness_minutes = freshness
    frame = pd.DataFrame([{'timestamp': pd.Timestamp(NOW-timedelta(minutes=15)), 'goes_euv_256': 2.5}])
    monkeypatch.setattr(goes, 'source_frames', Mock(return_value=[frame]))
    assert (await (goes.collect(
        config.observations['goes'], source='goes.live', mode='live', now=NOW,
    ))).status == expected


@pytest.mark.parametrize('collector', [goes, gong])
@pytest.mark.anyio
async def test_programming_errors_are_not_reported_as_missing_files(storage, monkeypatch, collector):
    from clio.config import load_observation_config

    observation = collector.__name__.rsplit('.', 1)[-1]
    monkeypatch.setattr(collector, 'find', Mock(side_effect=TypeError('invalid implementation')))
    policy = load_observation_config().observations[observation]
    with pytest.raises(TypeError, match='invalid implementation'):
        (await (collector.collect(policy, source=policy.sources.live[0], mode='live', now=NOW)))
