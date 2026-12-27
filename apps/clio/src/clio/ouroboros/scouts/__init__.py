"""Shared scout interface and snapshot result."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar

from clio.db.models.raw_observation import RawObservation


@dataclass(frozen=True)
class Snapshot:
    source: str
    received_at: datetime
    content: bytes
    content_type: str


class Scout(ABC):
    NAME: ClassVar[str]
    # tools/reports/data-sources reads these without importing Clio:
    # every scout class must assign both as string literals.
    SERVICE: ClassVar[str]
    DESCRIPTION: ClassVar[str]
    # Minimum seconds between successful polls; 0 polls on every main loop pass.
    POLL_INTERVAL: ClassVar[int] = 0

    @classmethod
    def get_name(cls) -> str:
        return cls.NAME

    @classmethod
    @abstractmethod
    def fetch(cls) -> list[RawObservation] | Snapshot:
        ...
