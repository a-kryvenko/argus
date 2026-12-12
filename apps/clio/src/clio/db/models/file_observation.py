"""Stored observation files and their lifecycle."""
from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime, Enum, ForeignKey, Index, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from clio.db.base import Base
from clio.db.models.file import File


class FileState(StrEnum):
    UPLOADING = 'uploading'
    READY = 'ready'
    DELETING = 'deleting'


class FileObservation(Base):
    __tablename__ = 'file_observation'
    __table_args__ = (
        Index('ix_file_observation_observation_observed', 'observation', 'observed_at'),
        UniqueConstraint('observation', 'file_id', name='uq_file_observation_original'),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    observation: Mapped[str] = mapped_column(String(64))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source_product: Mapped[str] = mapped_column(String(80))
    state: Mapped[FileState] = mapped_column(
        Enum(FileState, name='file_observation_state', values_callable=lambda states: [state.value for state in states],
             create_constraint=True, validate_strings=True),
        server_default=FileState.READY.value,
    )
    file_id: Mapped[UUID] = mapped_column(ForeignKey(File.id))
    sha256: Mapped[str] = mapped_column(String(64))
    details: Mapped[dict | None] = mapped_column(JSON().with_variant(JSONB(), 'postgresql'))
