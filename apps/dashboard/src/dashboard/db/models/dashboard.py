"""Dashboard identities and sessions."""
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, false, func
from sqlalchemy.orm import Mapped, mapped_column

from dashboard.db.base import Base


class User(Base):
    __tablename__ = 'dashboard_user'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # A sign-in name along with the email. Self-registered accounts use their email here too.
    username: Mapped[str] = mapped_column(String(254), unique=True)
    password_hash: Mapped[str] = mapped_column(String(256))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    email: Mapped[str | None] = mapped_column(String(254), unique=True)
    email_verified: Mapped[bool] = mapped_column(Boolean, server_default=false())
    # Empty for accounts created before registration opened.
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Group(Base):
    __tablename__ = 'dashboard_group'
    name: Mapped[str] = mapped_column(String(80), primary_key=True)
    permissions: Mapped[list] = mapped_column(JSON)


class Membership(Base):
    __tablename__ = 'dashboard_membership'
    user_id: Mapped[int] = mapped_column(ForeignKey('dashboard_user.id', ondelete='CASCADE'), primary_key=True)
    group_name: Mapped[str] = mapped_column(ForeignKey('dashboard_group.name', ondelete='CASCADE'), primary_key=True)


class Session(Base):
    __tablename__ = 'dashboard_session'
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey('dashboard_user.id', ondelete='CASCADE'), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class EmailToken(Base):
    """The latest link of each purpose sent to an account."""
    __tablename__ = 'dashboard_email_token'
    user_id: Mapped[int] = mapped_column(ForeignKey('dashboard_user.id', ondelete='CASCADE'), primary_key=True)
    purpose: Mapped[str] = mapped_column(String(16), primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    # The address the link went to. The link is void once the account has another one.
    email: Mapped[str] = mapped_column(String(254))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class LoginAttempt(Base):
    __tablename__ = 'dashboard_login_attempt'
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    window: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    count: Mapped[int] = mapped_column(Integer)
