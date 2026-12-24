from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from clio.backfill.providers import sdo
from clio.config import ClioObservations, load_observation_config
from clio.db.models.measurement import Measurement
from clio.db.models.observation import Observation
from clio.db.models.raw_observation import RawObservation
from clio.ingestion.cleanup import cleanup
from clio.ingestion.normalize import WIND_BASIS, refresh_normalized_observations
from clio.observationcatalog import HOURLY_MODEL_METRICS, RAW_METRICS, RAW_SOURCES
from clio.ouroboros._storage import save_observations
from sqlalchemy import insert, select

HOUR = datetime(2026, 11, 2, 10, tzinfo=UTC)
NOW = HOUR + timedelta(hours=1, minutes=5)
CONFIG = ClioObservations(observations={})


def sample(minute, value, metric="wind.v", quality="good", source="swpc.rtsw.plasma", received=NOW):
    return RawObservation(
        observed_at=HOUR + timedelta(minutes=minute), received_at=received,
        metric=metric, value=str(value), quality=quality, source=source,
    )


def observations(engine):
    with engine.connect() as conn:
        return conn.execute(select(Observation.observed_at, Observation.metric, Observation.value)
                            .where(Observation.metric != WIND_BASIS)
                            .order_by(Observation.observed_at, Observation.metric)).all()


def wind_bases(engine):
    with engine.connect() as conn:
        return conn.scalars(select(Observation.value).where(Observation.metric == WIND_BASIS)).all()


@pytest.mark.anyio
async def test_hourly_means_are_independent_and_replayable(file_database):
    await save_observations([
        sample(0, 100), sample(59, 300),
        sample(5, 400, quality="bad"), sample(6, "NaN"), sample(7, "inf"), sample(8, ""),
        sample(15, 500, received=NOW + timedelta(hours=1)),
        sample(60, 700), sample(3, -5, metric="geo.dst"), sample(-1, 0),
    ])
    report = await refresh_normalized_observations(CONFIG, NOW)
    assert report.details["processed_hours"] == 2
    assert observations(file_database) == [
        (HOUR - timedelta(hours=1), "wind.v", "0.0"),
        (HOUR, "geo.dst", "-5.0"), (HOUR, "wind.v", "200.0"),
    ]
    await save_observations([sample(0, 160)])
    await refresh_normalized_observations(CONFIG, NOW)
    assert observations(file_database)[-1] == (HOUR, "wind.v", "230.0")
    with file_database.connect() as conn:
        assert conn.scalar(select(Measurement.id)) is None


@pytest.mark.anyio
async def test_an_hour_uses_only_its_highest_priority_usable_source(file_database):
    primary, fallback = "usgs.dst.1m", "swpc.dst.1h"
    await save_observations([
        sample(0, -20, "geo.dst", source=fallback),
        sample(10, -30, "geo.dst", source=primary), sample(20, -40, "geo.dst", source=primary),
    ])
    await refresh_normalized_observations(CONFIG, NOW)
    assert observations(file_database) == [(HOUR, "geo.dst", "-35.0")]
    later = NOW + timedelta(minutes=1)
    await save_observations([
        sample(minute, value, "geo.dst", quality="bad", source=primary, received=later)
        for minute, value in ((10, -30), (20, -40))
    ])
    await refresh_normalized_observations(CONFIG, later)
    assert observations(file_database) == [(HOUR, "geo.dst", "-20.0")]


def test_catalog_priorities_follow_the_collection_policy():
    policies = load_observation_config().observations
    for definition in RAW_METRICS.values():
        if definition["id"] in HOURLY_MODEL_METRICS:
            continue
        products = [RAW_SOURCES[source] for source in definition["sources"]]
        live = policies[definition["id"]].sources.live
        assert products[:len(live)] == live


@pytest.mark.anyio
async def test_latest_quality_can_invalidate_and_restore_an_hour(file_database):
    for minute, quality in enumerate(["good", "bad", "good"]):
        now = NOW + timedelta(minutes=minute)
        await save_observations([sample(10, 4, quality=quality, received=now)])
        await refresh_normalized_observations(CONFIG, now)
        expected = [] if quality == "bad" else [(HOUR, "wind.v", "4.0")]
        assert observations(file_database) == expected
        assert wind_bases(file_database) == ([] if quality == "bad" else ["l1"])


@pytest.mark.anyio
async def test_live_wind_replaces_a_whole_archived_hour(file_database):
    archived = {WIND_BASIS: "near_earth", "wind.v": "500", "wind.bz": "-9", "geo.dst": "-20"}
    with file_database.begin() as conn:
        conn.execute(insert(Observation), [
            {"observed_at": HOUR, "metric": metric, "value": value} for metric, value in archived.items()
        ])
    await save_observations([sample(0, 400)])
    await refresh_normalized_observations(CONFIG, NOW)
    assert observations(file_database) == [(HOUR, "geo.dst", "-20"), (HOUR, "wind.v", "400.0")]
    assert wind_bases(file_database) == ["l1"]


@pytest.mark.anyio
async def test_unusable_live_samples_keep_archived_values(file_database):
    archived = {WIND_BASIS: "near_earth", "wind.v": "500", "wind.bz": "-9", "geo.dst": "-20"}
    with file_database.begin() as conn:
        conn.execute(insert(Observation), [
            {"observed_at": HOUR, "metric": metric, "value": value} for metric, value in archived.items()
        ])
    # The speed was usable before the archive filled this hour; Dst never was.
    await save_observations([
        sample(0, 400, received=NOW - timedelta(minutes=1)), sample(0, 400, quality="bad"),
        sample(0, -30, "geo.dst", quality="bad", source="swpc.dst.1h"),
    ])
    await refresh_normalized_observations(CONFIG, NOW)
    assert observations(file_database) == [
        (HOUR, "geo.dst", "-20"), (HOUR, "wind.bz", "-9"), (HOUR, "wind.v", "500")]
    assert wind_bases(file_database) == ["near_earth"]


@pytest.mark.anyio
async def test_hourly_sdo_stores_original_once_and_expires_it(storage, scientific_source):
    metric = "sdo.aia.171.nrt"
    await save_observations([sample(0, sdo.observation_url("171", HOUR), metric)])
    for _ in range(2):
        await refresh_normalized_observations(CONFIG, NOW)
    [file] = storage.files()
    assert observations(storage.engine) == [(HOUR, metric, str(file["id"]))]
    assert storage.objects[file["bucket"], file["key"]][0] == scientific_source.content
    scientific_source.download.assert_called_once()
    await cleanup(CONFIG, NOW + timedelta(days=10))
    assert storage.files(id=UUID(observations(storage.engine)[0].value))
    await cleanup(CONFIG, NOW + timedelta(days=61))
    assert not observations(storage.engine)
    assert not storage.objects
    assert not storage.files()


@pytest.mark.anyio
@pytest.mark.parametrize("card", ["QUALITY", "WAVELNTH"])
async def test_failed_file_does_not_block_numbers_or_publish_a_reference(storage, scientific_source, card):
    from io import BytesIO

    from astropy.io import fits

    image, metadata, original = scientific_source.download.return_value
    output = BytesIO()
    with fits.open(BytesIO(original)) as hdus:
        hdus[0].header[card] = None
        hdus.writeto(output)
    scientific_source.download.return_value = image, metadata, output.getvalue()
    await save_observations([sample(0, sdo.observation_url("171", HOUR), "sdo.aia.171.nrt"), sample(0, 2)])
    result = await refresh_normalized_observations(CONFIG, NOW)
    assert result.status == "partial"
    assert result.failures[0].target == "sdo.aia.171.nrt"
    assert observations(storage.engine) == [(HOUR, "wind.v", "2.0")]
    assert not storage.objects
