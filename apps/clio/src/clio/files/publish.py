"""Download one source file and store it as an immutable original."""

import zlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy.exc import SQLAlchemyError

from clio.files.storage import save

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
