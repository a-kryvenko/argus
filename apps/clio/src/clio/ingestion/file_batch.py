"""Discover, validate and publish original files by observation slot."""

import asyncio
import zlib
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError

from clio.db.locks import ingestion_lock
from clio.db.models.observation import Observation
from clio.db.session import get_db_session
from clio.ingestion.report import JobStatus
from clio.ingestion.utils.file_observations import save
from clio.ingestion.utils.products import file_lock

# Truncated and corrupt gzip originals raise EOFError and zlib.error, not OSError.
SOURCE_ERRORS = (OSError, EOFError, zlib.error, RuntimeError, ValueError, BotoCoreError, ClientError, SQLAlchemyError)


@dataclass(frozen=True)
class Candidate:
    slot: datetime
    payload: object


@dataclass(frozen=True)
class FileContent:
    observed_at: datetime
    details: dict = field(default_factory=dict)


@dataclass
class FileReport:
    status: JobStatus = JobStatus.COMPLETE
    received: int | None = None
    retained: int | None = None
    missing: int | None = None
    failed: int = 0
    latest_observed_at: str | None = None
    source_errors: list[tuple[str, str]] | None = None

    def details(self) -> dict:
        result = {'status': self.status, 'failed': self.failed}
        if self.received is not None:
            result.update(received=self.received, retained=self.retained)
        if self.missing is not None:
            result.update(missing=self.missing, latest_observed_at=self.latest_observed_at)
        if self.source_errors is not None:
            result['source_errors'] = [{'product': product, 'error': error} for product, error in self.source_errors]
        return result


@dataclass
class FileBatch:
    status: JobStatus = JobStatus.COMPLETE
    receipts: list[dict] = field(default_factory=list)
    retained: int = 0
    missing: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def latest(self) -> datetime | None:
        return max((row['observed_at'] for row in self.receipts), default=None)

    def summary(self, source: str) -> FileReport:
        if self.status == JobStatus.BUSY:
            return FileReport(self.status)
        return FileReport(
            status=self.status, received=len(self.receipts) - self.retained,
            retained=self.retained, missing=self.missing, failed=len(self.errors),
            latest_observed_at=self.latest.isoformat() if self.latest else None,
            source_errors=[(source, error) for error in self.errors[:20]],
        )


async def publish_candidate(candidate: Candidate, *, observation: str, source: str, extension: str,
                      download: Callable[[Candidate, Path], Awaitable[FileContent | None]]) -> dict | None:
    """Only download handlers know the format of a source file."""
    with TemporaryDirectory(prefix='clio-original-') as temporary:
        path = Path(temporary) / ('original' + extension)
        details = await download(candidate, path)
        if details is None:
            return None
        return await save(path, observation=observation, source_product=source,
                    observed_at=details.observed_at, details=details.details)


async def _publish_hours(metric: str, slot_for: Callable[[datetime], datetime], receipts: list[dict]) -> None:
    """Reference files from their hours without replacing files chosen by normalization."""
    rows = [{'observed_at': slot_for(receipt['observed_at']), 'metric': metric, 'value': str(receipt['file_id'])}
            for receipt in receipts]
    if rows:
        async with get_db_session() as session, session.begin():
            await session.execute(insert(Observation).values(rows).on_conflict_do_nothing())


async def collect_file_slots(
    *, observation: str, source: str, required: Iterable[datetime], find_retained: Callable[[], Awaitable[Iterable[dict]]],
    slot_for: Callable[[datetime], datetime], candidates: Callable[[set[datetime]], Iterable[Candidate]],
    download: Callable[[Candidate, Path], Awaitable[FileContent | None]], extension: str, workers: int = 1,
) -> FileBatch:
    """Skip retained slots, try ordered source candidates, and publish validated originals."""
    async with ingestion_lock(file_lock(source)) as acquired:
        if not acquired:
            return FileBatch(status=JobStatus.BUSY)
        result = FileBatch()
        missing = set(required)
        try:
            for record in await find_retained():
                slot = slot_for(record['observed_at'])
                if slot in missing:
                    result.receipts.append(record)
                    missing.remove(slot)
            result.retained = len(result.receipts)
            groups = defaultdict(list)
            if missing:
                for candidate in await asyncio.to_thread(lambda: list(candidates(missing.copy()))):
                    if candidate.slot in missing:
                        groups[candidate.slot].append(candidate)
        except SOURCE_ERRORS as exc:
            return FileBatch(JobStatus.PARTIAL, result.receipts, result.retained, len(missing), [str(exc)])

        async def receive(items):
            errors = []
            for candidate in items:
                try:
                    receipt = await publish_candidate(
                        candidate, observation=observation, source=source, extension=extension, download=download,
                    )
                except SOURCE_ERRORS as exc:
                    errors.append(str(exc))
                else:
                    if receipt is not None:
                        return candidate.slot, receipt, errors
            return items[0].slot, None, errors

        semaphore = asyncio.Semaphore(workers)

        async def receive_slot(items):
            async with semaphore:
                return await receive(items)

        outcomes = await asyncio.gather(*(receive_slot(items) for items in groups.values()), return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
            slot, receipt, errors = outcome
            result.errors.extend(errors)
            if receipt is not None:
                result.receipts.append(receipt)
                missing.remove(slot)
        await _publish_hours(observation, slot_for, result.receipts)
        result.missing = len(missing)
        if result.errors or result.missing:
            result.status = JobStatus.PARTIAL
        return result
