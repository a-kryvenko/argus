"""Replace current normalized DONKI observations after a successful full poll."""
import asyncio
import hashlib
import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from botocore.exceptions import BotoCoreError, ClientError
from clio_contracts import solar_wind_events as schemas
from common.data import datamanager
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from clio.db.locks import ingestion_lock
from clio.db.models.donki_poll_status import DonkiPollStatus
from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation, FileState
from clio.db.models.solar_wind_events import DonkiPoll, EnlilArrival, SolarWindEvent
from clio.db.session import get_db_session
from clio.ingestion.extras.solar_wind_events import (
    merge_arrivals,
    normalize_event_inputs,
)
from clio.ingestion.report import Attempt, Failure, JobReport, JobStatus
from clio.ingestion.utils.file_observations import file_is_referenced
from clio.ingestion.utils.products import DONKI_LOCK
from clio.providers import donki

logger = logging.getLogger(__name__)
OBSERVATIONS = ['donki.' + name for name in donki.ENDPOINTS]


async def store_poll(
    connection: AsyncSession,
    poll: schemas.SourcePoll,
    *,
    file_id: UUID,
    normalized: tuple[list[schemas.SolarWindEvent], list[schemas.EnlilArrivalInput]],
) -> UUID:
    events, arrivals = normalized
    statement = insert(DonkiPoll).values(
        endpoint=poll.endpoint, poll_id=poll.poll_id, received_at=poll.received_at,
        request_start=poll.request_start, request_end=poll.request_end, record_count=len(poll.records),
        file_id=file_id, sha256=poll.sha256,
    )
    saved = await connection.scalar(statement.on_conflict_do_update(
        index_elements=[DonkiPoll.endpoint],
        set_={name: statement.excluded[name] for name in
              ('poll_id', 'received_at', 'request_start', 'request_end', 'record_count', 'file_id', 'sha256')},
        where=DonkiPoll.received_at <= statement.excluded.received_at,
    ).returning(DonkiPoll.poll_id))
    if saved is None:
        return (await connection.execute(select(DonkiPoll.poll_id).where(DonkiPoll.endpoint == poll.endpoint))).scalar_one()

    await connection.execute(delete(SolarWindEvent).where(SolarWindEvent.endpoint == poll.endpoint,
        SolarWindEvent.event_id.not_in([event.event_id for event in events])))
    if events:
        statement = insert(SolarWindEvent)
        await connection.execute(statement.on_conflict_do_update(
            index_elements=[SolarWindEvent.endpoint, SolarWindEvent.event_id],
            set_={'observed_at': statement.excluded.observed_at, 'data': statement.excluded.data},
        ), [{'endpoint': poll.endpoint, 'event_id': event.event_id, 'observed_at': event.observed_at,
                 'data': event.model_dump(mode='json')} for event in events])
    if poll.endpoint not in ('CME', 'WSAEnlilSimulations'):
        return saved
    incoming = {arrival.simulation_id: arrival.model_dump(mode='json') for arrival in arrivals}
    existing = (await connection.execute(select(EnlilArrival.__table__)
        .order_by(EnlilArrival.simulation_id).with_for_update())).mappings()
    contributions = {row['simulation_id']: row for row in existing}
    for simulation_id in sorted(contributions.keys() | incoming.keys()):
        current = contributions.get(simulation_id, {})
        sources = current.get('sources', {})
        cme_poll_id = current.get('cme_poll_id')
        wsa_poll_id = current.get('wsa_poll_id')
        if poll.endpoint not in sources and simulation_id not in incoming:
            continue
        sources.pop(poll.endpoint, None)
        if simulation_id in incoming:
            sources[poll.endpoint] = incoming[simulation_id]
        source_poll_id = poll.poll_id if simulation_id in incoming else None
        if poll.endpoint == 'CME':
            cme_poll_id = source_poll_id
        else:
            wsa_poll_id = source_poll_id
        if not sources:
            await connection.execute(delete(EnlilArrival).where(EnlilArrival.simulation_id == simulation_id))
        else:
            statement = insert(EnlilArrival).values(
                simulation_id=simulation_id, sources=sources, data=merge_arrivals(sources).model_dump(mode='json'),
                cme_poll_id=cme_poll_id, wsa_poll_id=wsa_poll_id,
            )
            await connection.execute(statement.on_conflict_do_update(index_elements=[EnlilArrival.simulation_id],
                set_={field: statement.excluded[field] for field in ('sources', 'data', 'cme_poll_id', 'wsa_poll_id')}))
    return saved


async def import_legacy(connection):
    """Normalize the latest legacy originals once, without retaining snapshot history."""
    latest_ids = select(FileObservation.id, func.row_number().over(
        partition_by=FileObservation.source_product,
        order_by=(FileObservation.observed_at.desc(), File.timestamp.desc(), FileObservation.id.desc())
    ).label('position')).join(File, File.id == FileObservation.file_id).where(
        FileObservation.observation.in_(OBSERVATIONS), FileObservation.state == FileState.READY).subquery()
    previous = (await connection.execute(select(FileObservation.__table__, File.bucket, File.key)
        .join(File, File.id == FileObservation.file_id)
        .join(latest_ids, latest_ids.c.id == FileObservation.id)
        .where(latest_ids.c.position == 1))).mappings().all()
    known = set(await connection.scalars(select(DonkiPoll.endpoint)))
    for row in previous:
        endpoint = row['source_product']
        if endpoint in known:
            continue
        content = await asyncio.to_thread(datamanager.read_file, row['bucket'], row['key'], max_bytes=donki.MAX_BYTES)
        if hashlib.sha256(content).hexdigest() != row['sha256']:
            raise ValueError('DONKI original checksum differs from its receipt')
        poll = schemas.SourcePoll(endpoint=endpoint, poll_id=row['id'], received_at=row['observed_at'],
            sha256=row['sha256'], request_start=row['details']['request_start'],
            request_end=row['details']['request_end'], records=donki.decode(content))
        normalized = normalize_event_inputs(schemas.EventInputs(read_at=poll.received_at, polls=[poll]))
        await store_poll(connection, poll, file_id=row['file_id'], normalized=normalized)


async def delete_unreferenced_files(connection, file_ids):
    for offset in range(0, len(file_ids), 1000):
        await connection.execute(delete(File).where(File.id.in_(file_ids[offset:offset+1000]),
            ~file_is_referenced(File.id)))


async def restore_legacy_polls() -> JobReport:
    async with ingestion_lock(DONKI_LOCK) as acquired:
        if not acquired:
            return JobReport(JobStatus.BUSY)
        async with get_db_session(keep_connection=False) as connection, connection.begin():
            await import_legacy(connection)
            await prune_legacy(connection)
    return JobReport()


async def prune_legacy(connection):
    # Originals stay in S3; remove retired snapshots and unreferenced registry rows.
    retired = (
        FileObservation.observation.in_([*OBSERVATIONS, 'enlil']) |
        FileObservation.source_product.in_([*donki.ENDPOINTS, 'noaa.enlil'])) & (
        FileObservation.state == FileState.READY)
    file_ids = (await connection.execute(delete(FileObservation).where(retired)
        .returning(FileObservation.file_id))).scalars().all()
    await delete_unreferenced_files(connection, file_ids)


async def record_attempt(connection, endpoint, attempted_at, error=None):
    attempt = insert(DonkiPollStatus).values(endpoint=endpoint, attempted_at=attempted_at, error=error)
    await connection.execute(attempt.on_conflict_do_update(
        index_elements=[DonkiPollStatus.endpoint],
        set_={'attempted_at': attempt.excluded.attempted_at, 'error': attempt.excluded.error},
        where=attempt.excluded.attempted_at >= DonkiPollStatus.attempted_at,
    ))


async def record_poll(endpoint, *, raw, metadata, observed_at=None):
    records = donki.decode(raw)
    poll = schemas.SourcePoll(endpoint=endpoint, poll_id=uuid4(), received_at=observed_at or datetime.now(UTC),
        sha256=hashlib.sha256(raw).hexdigest(), records=records, record_count=len(records),
        request_start=metadata['request_start'], request_end=metadata['request_end'])
    normalized = normalize_event_inputs(schemas.EventInputs(read_at=poll.received_at, polls=[poll]))
    key = f'observations/donki.{endpoint}/{poll.sha256}/original.json'
    latest = select(DonkiPoll.__table__).where(DonkiPoll.endpoint == endpoint)
    async with get_db_session(keep_connection=False) as connection:
        last = (await connection.execute(latest)).mappings().one_or_none()
        if last and last['received_at'] > poll.received_at:
            return last['poll_id']
    bucket = datamanager.bucket_name('private')
    uploaded_at = await asyncio.to_thread(datamanager.put_immutable_file, raw, bucket, key, content_type='application/json')
    async with get_db_session(keep_connection=False) as connection, connection.begin():
        last = (await connection.execute(latest.with_for_update())).mappings().one_or_none()
        if last and last['received_at'] > poll.received_at:
            return last['poll_id']
        await connection.execute(insert(File).values(id=uuid4(), timestamp=uploaded_at, bucket=bucket, key=key)
            .on_conflict_do_nothing(index_elements=['bucket', 'key']))
        file_id = await connection.scalar(select(File.id).where(File.bucket == bucket, File.key == key))
        saved = await store_poll(connection, poll, file_id=file_id, normalized=normalized)
        if saved == poll.poll_id:
            await record_attempt(connection, endpoint, poll.received_at)
        await delete_unreferenced_files(connection, [last['file_id'] if last else file_id])
    return saved


async def collect(policy, *, now=None) -> JobReport:
    async with ingestion_lock(DONKI_LOCK) as acquired:
        if not acquired:
            return JobReport(JobStatus.BUSY)
        now = now or datetime.now(UTC)
        start = (now-timedelta(days=policy.lookback_days)).replace(hour=0, minute=0, second=0, microsecond=0)
        end = now.replace(hour=0, minute=0, second=0, microsecond=0)+timedelta(days=1)
        failures, attempts = [], []
        for endpoint in donki.ENDPOINTS:
            try:
                raw, _ = await asyncio.to_thread(donki.fetch, endpoint, start, now)
                await record_poll(endpoint, raw=raw, observed_at=datetime.now(UTC),
                    metadata={'request_start': start, 'request_end': end, 'source_url': donki.BASE_URL+endpoint})
            except (OSError, ValueError, donki.requests.RequestException, BotoCoreError, ClientError, SQLAlchemyError) as exc:
                error = type(exc).__name__
                failures.append(Failure(endpoint, error))
                attempts.append(Attempt(endpoint, (endpoint,), error))
                logger.warning('DONKI %s failed: %s', endpoint, error)
                await record_failure(endpoint, error)
            else:
                attempts.append(Attempt(endpoint, (endpoint,)))
        return JobReport(JobStatus.PARTIAL if failures else JobStatus.COMPLETE, failures, attempts)


async def record_failure(endpoint, error):
    async with get_db_session(keep_connection=False) as connection, connection.begin():
        await record_attempt(connection, endpoint, datetime.now(UTC), error)
