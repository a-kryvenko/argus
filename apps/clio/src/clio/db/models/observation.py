"""One value per raw metric and UTC hour."""

from datetime import datetime

from sqlalchemy import DateTime, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from clio.db.base import Base


class Observation(Base):
    __tablename__ = "observations"
    __table_args__ = (
        UniqueConstraint("observed_at", "metric", name="uq_observations_hour_metric"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    metric: Mapped[str] = mapped_column(String(30))
    # Decimal representation of the mean or a UUID from files.
    value: Mapped[str] = mapped_column(String(64))
