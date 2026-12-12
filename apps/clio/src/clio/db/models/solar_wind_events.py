"""Current DONKI source responses and normalized solar wind inputs."""
from datetime import datetime
from uuid import UUID

from sqlalchemy import JSON, CheckConstraint, DateTime, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from clio.db.base import Base
from clio.db.models.file import File


class DonkiPoll(Base):
    __tablename__ = 'donki_poll'
    __table_args__ = (
        CheckConstraint('record_count >= 0', name='record_count'),
    )

    endpoint: Mapped[str] = mapped_column(String(32), primary_key=True)
    poll_id: Mapped[UUID] = mapped_column(unique=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    request_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    request_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    record_count: Mapped[int]
    file_id: Mapped[UUID] = mapped_column(ForeignKey(File.id), index=True)
    sha256: Mapped[str] = mapped_column(String(64))


class SolarWindEvent(Base):
    __tablename__ = 'solar_wind_event'

    endpoint: Mapped[str] = mapped_column(ForeignKey(DonkiPoll.endpoint), primary_key=True)
    event_id: Mapped[str] = mapped_column(Text, primary_key=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    data: Mapped[dict] = mapped_column(JSON().with_variant(JSONB(), 'postgresql'))


class EnlilArrival(Base):
    __tablename__ = 'enlil_arrival'
    __table_args__ = (
        CheckConstraint('cme_poll_id IS NOT NULL OR wsa_poll_id IS NOT NULL', name='has_source_poll'),
    )

    simulation_id: Mapped[str] = mapped_column(Text, primary_key=True)
    cme_poll_id: Mapped[UUID | None] = mapped_column(
        ForeignKey(DonkiPoll.poll_id, deferrable=True, initially='DEFERRED'),
    )
    wsa_poll_id: Mapped[UUID | None] = mapped_column(
        ForeignKey(DonkiPoll.poll_id, deferrable=True, initially='DEFERRED'),
    )
    sources: Mapped[dict] = mapped_column(JSON().with_variant(JSONB(), 'postgresql'))
    data: Mapped[dict] = mapped_column(JSON().with_variant(JSONB(), 'postgresql'))
