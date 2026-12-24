"""Original scout values and source timestamps."""

from datetime import datetime
from typing import Literal

from sqlalchemy import DateTime, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from clio.db.base import Base


class RawObservation(Base):
    __tablename__ = "raw_observations"
    __table_args__ = (
        UniqueConstraint("observed_at", "metric", "source", "quality", name="uq_observation"),
        Index("ix_observed_at", "observed_at"),
        Index("ix_raw_observations_series", "metric", "source", "observed_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    metric: Mapped[str] = mapped_column(String(30))
    value: Mapped[str] = mapped_column(String(255))
    source: Mapped[str] = mapped_column(String(60))
    quality: Mapped[Literal["bad", "good"]] = mapped_column(String(10))

    # The API withholds minutes measured before a mid-window instrument switch.
    spacecraft: Mapped[str | None] = mapped_column(String(32))
