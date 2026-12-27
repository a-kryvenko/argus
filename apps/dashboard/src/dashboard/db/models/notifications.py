"""Notification choices, detected events and their delivery."""
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from dashboard.db.base import Base


class EmailSubscription(Base):
    """An event type the user receives by email. No row means it is off."""
    __tablename__ = 'notification_email'
    user_id: Mapped[int] = mapped_column(ForeignKey('dashboard_user.id', ondelete='CASCADE'), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), primary_key=True)
    # Goes into every message, so it is stored as is. It can only turn this subscription off.
    unsubscribe_token: Mapped[str] = mapped_column(String(64), unique=True)


class PushDevice(Base):
    """A browser that receives push messages, with its own event types."""
    __tablename__ = 'notification_device'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey('dashboard_user.id', ondelete='CASCADE'), index=True)
    endpoint: Mapped[str] = mapped_column(String(1024), unique=True)
    p256dh: Mapped[str] = mapped_column(String(100))
    auth: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(80))
    kinds: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Episode(Base):
    """The latest storm or fast wind period. One period is announced once."""
    __tablename__ = 'notification_episode'
    kind: Mapped[str] = mapped_column(String(16), primary_key=True)
    active_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    strong: Mapped[bool] = mapped_column(Boolean)


class Event(Base):
    __tablename__ = 'notification_event'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))
    code: Mapped[str] = mapped_column(String(32))
    details: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    # A message that could not be sent by this time is dropped.
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Delivery(Base):
    """One message to one recipient: a push device, or the user's email without one."""
    __tablename__ = 'notification_delivery'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey('notification_event.id', ondelete='CASCADE'), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey('dashboard_user.id', ondelete='CASCADE'), index=True)
    device_id: Mapped[int | None] = mapped_column(ForeignKey('notification_device.id', ondelete='CASCADE'), index=True)
    attempts: Mapped[int] = mapped_column(Integer, server_default='0')
    # Empty once the message is sent or every attempt has failed.
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
