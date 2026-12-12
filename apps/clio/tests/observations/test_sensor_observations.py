import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from clio.config import ClioObservations
from clio.db.models.measurement import Measurement
from clio.db.models.normalized_observation import NormalizedObservation
from clio.ingestion import normalize as service
from clio.ingestion.normalize import (
    normalize_measurements,
    upsert_normalized_observations,
)
from clio_contracts.observationcatalog import MODEL_INPUT_METRICS

RETIRED_INDICES = {'s10', 'm10', 'y10'}


@pytest.fixture
def storage(monkeypatch):
    session = SimpleNamespace(execute=AsyncMock(), commit=AsyncMock())
    context = AsyncMock()
    context.__aenter__.return_value = session
    monkeypatch.setattr(service, "get_db_session", lambda: context)
    return session, context


def _measurement_rows(timestamp: datetime, offset: float = 0) -> list[dict]:
    return [
        {
            "observed_at": timestamp,
            "metric": metric,
            "value": index + offset,
            "source_product": "swpc.rtsw_plasma" if metric in ('v', 'n', 't') else "swpc.rtsw_mag",
        }
        for index, metric in enumerate(MODEL_INPUT_METRICS)
    ]


def test_normalize_measurements_builds_hourly_wide_rows() -> None:
    start = datetime(2026, 8, 30, tzinfo=UTC)
    measurements = pd.DataFrame([
        *_measurement_rows(start),
        *_measurement_rows(start + timedelta(hours=2), offset=2),
    ])

    result = normalize_measurements(measurements)

    assert list(result.columns) == ["observed_at", *MODEL_INPUT_METRICS, "wind_time_basis"]
    assert list(result["observed_at"]) == [start, start + timedelta(hours=2)]
    assert result.bx.tolist() == [0, 2]


def test_normalize_measurements_requires_every_metric() -> None:
    timestamp = datetime(2026, 8, 30, tzinfo=UTC)
    measurements = pd.DataFrame(_measurement_rows(timestamp))
    measurements = measurements[measurements["metric"] != "dst"]

    result = normalize_measurements(measurements)

    assert result.empty


def test_model_preparation_uses_closed_mean_and_carries_only_previous_indices():
    start = datetime(2026, 8, 30, tzinfo=UTC)
    later = start + timedelta(hours=2)
    rows = _measurement_rows(start)
    rows += [
        {**row, 'value': 7.}
        for row in _measurement_rows(start + timedelta(hours=1))
        if row['metric'] not in ('kp', 'ap', 'f10_7')
    ]
    rows += [{'metric': 'v', 'observed_at': start + timedelta(minutes=30), 'value': 404.,
              'source_product': 'swpc.rtsw_plasma'}]
    rows += _measurement_rows(later, offset=50.)
    result = normalize_measurements(pd.DataFrame(rows), now=later + timedelta(minutes=5))
    assert result.observed_at.tolist() == [start, start + timedelta(hours=1)]
    assert result.v.tolist() == [203.5, 7.]
    assert result.kp.tolist() == [6., 6.]


def test_daily_flux_prefers_configured_source_without_looking_ahead():
    start = datetime(2026, 8, 30, tzinfo=UTC)
    rows = [
        {**row, 'source_product': 'swpc.rtsw_mag'}
        for hour in (1, 3)
        for row in _measurement_rows(start + timedelta(hours=hour))
        if row['metric'] != 'f10_7'
    ]
    for source, hour, value in [('backup', 0, 120.), ('primary', 2, 130.),
                                ('backup', 3, 140.), ('disabled', 3, 150.)]:
        rows.append({'metric': 'f10_7', 'source_product': source, 'value': value,
                     'observed_at': start + timedelta(hours=hour)})
    result = normalize_measurements(pd.DataFrame(rows), priorities={'f10_7': ['primary', 'backup']})
    assert result.f10_7.tolist() == [120., 130.]


def test_database_models_match_narrow_and_wide_storage_contracts() -> None:
    assert set(Measurement.__table__.columns.keys()) == {
        "id",
        "metric",
        "value",
        "observed_at",
        "source_product",
        "received_at",
        "quality",
        "spacecraft",
    }
    assert set(NormalizedObservation.__table__.columns.keys()) == {
        "observed_at",
        *MODEL_INPUT_METRICS,
        "wind_time_basis",
    }


def test_legacy_calibrated_indices_are_not_published_as_observations():
    start = datetime(2026, 9, 5, tzinfo=UTC)
    rows = [*_measurement_rows(start), *_measurement_rows(start + timedelta(hours=2))]
    rows.extend({'metric': name, 'observed_at': start, 'value': 100, 'source_product': 'legacy'}
                for name in RETIRED_INDICES)
    result = normalize_measurements(pd.DataFrame(rows))
    assert len(result) == 2
    assert RETIRED_INDICES.isdisjoint(result.columns)
    assert result.loc[:, list(MODEL_INPUT_METRICS)].notna().all().all()


def test_solar_only_measurements_do_not_create_core_observations():
    frame = pd.DataFrame([{
        "observed_at": datetime(2026, 9, 5, tzinfo=UTC), "metric": "s10", "value": 100, "source_product": "legacy",
    }])
    assert normalize_measurements(frame).empty


def test_refresh_writes_hours_and_returns_count_without_rereading_history(monkeypatch, storage):
    now = datetime(2026, 9, 5, 2, 45, tzinfo=UTC)
    hour = now.replace(minute=0) - timedelta(hours=1)
    stored = pd.DataFrame([*_measurement_rows(hour - timedelta(hours=1)), *_measurement_rows(hour)])
    load = AsyncMock(return_value=stored)
    monkeypatch.setattr(service, "load_measurements", load)
    session, context = storage
    config = ClioObservations(observations={})

    fetch = Mock(side_effect=AssertionError("refresh must not fetch"))
    monkeypatch.setattr('requests.sessions.Session.request', fetch)
    result = asyncio.run(service.refresh_normalized_observations(config, now))
    load.assert_awaited_once_with(session, now - timedelta(days=62), until=now + timedelta(microseconds=1),
        source_products=['omni.hourly', 'soho.plasma_hourly', 'ace.plasma_hourly', 'swpc.rtsw_plasma',
                         'swpc.rtsw_mag', 'swpc.kp_1m', 'usgs.dst3_1m', 'swpc.kp', 'swpc.dst', 'swpc.f107', 'gfz.f107',
                         'celestrak.f107', 'celestrak.f107_archive'], metrics=MODEL_INPUT_METRICS)
    assert result.status == 'complete'
    assert result.details['processed_hours'] == 2
    repair, write = session.execute.await_args_list
    assert repair.args[0].is_delete
    assert write.args[0].is_insert
    fetch.assert_not_called()
    session.commit.assert_awaited_once()
    context.__aenter__.assert_awaited_once()
    context.__aexit__.assert_awaited_once()


def test_empty_refresh_reports_partial_after_reconciling_invalid_hours(monkeypatch, storage):
    monkeypatch.setattr(service, 'load_measurements', AsyncMock(return_value=pd.DataFrame(
        columns=['metric', 'value', 'observed_at', 'source_product'])))
    session, context = storage
    config = ClioObservations(observations={})
    report = asyncio.run(service.refresh_normalized_observations(config))
    assert report.status == 'partial'
    assert report.details['processed_hours'] == 0
    session.execute.assert_awaited_once()
    assert session.execute.await_args.args[0].is_delete
    session.commit.assert_awaited_once()
    context.__aexit__.assert_awaited_once()


def test_normalized_upsert_writes_only_current_model_inputs():
    frame = pd.DataFrame(_measurement_rows(datetime(2026, 9, 5, tzinfo=UTC)))
    normalized = normalize_measurements(frame)
    session = SimpleNamespace(execute=AsyncMock())
    asyncio.run(upsert_normalized_observations(session, normalized))
    statement = session.execute.call_args.args[0]
    parameters = statement.compile().params
    assert all(f"{name}_m0" in parameters for name in MODEL_INPUT_METRICS)
    assert all(f"{name}_m0" not in parameters for name in RETIRED_INDICES)


def test_model_preparation_uses_configured_retention(monkeypatch, storage):
    now = datetime(2026, 10, 27, tzinfo=UTC)
    config = ClioObservations(observations={}, retention={'normalized_days': 8})
    load = AsyncMock(return_value=pd.DataFrame(columns=['metric', 'value', 'observed_at', 'source_product']))
    monkeypatch.setattr(service, 'load_measurements', load)
    assert asyncio.run(service.refresh_normalized_observations(config, now)).status == 'partial'
    assert load.call_args.args[1] == now - timedelta(days=10)
    assert 'omni.hourly' in load.call_args.kwargs['source_products']


def test_normalization_requires_source_provenance():
    frame = pd.DataFrame(columns=['metric', 'value', 'observed_at'])
    with pytest.raises(ValueError, match='source_product'):
        normalize_measurements(frame)
