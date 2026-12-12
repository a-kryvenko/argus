from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

_session_factories: dict[
    str,
    async_sessionmaker[AsyncSession],
] = {}

_engines: dict[str, AsyncEngine] = {}

class _DatabaseEnvironment(BaseSettings):
    model_config = SettingsConfigDict()

    host: str = Field('localhost', min_length=1)
    port: int = Field(5432, ge=1, le=65535)
    name: str = Field('postgres', min_length=1)
    user: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)


class _ServiceDatabaseEnvironment(_DatabaseEnvironment):
    name: str = Field(min_length=1)


def database_parameters(prefix: str) -> dict:
    """An empty prefix selects the administrative connection to postgres."""
    base = f'{prefix}_DB_' if prefix else 'DB_'
    model = _ServiceDatabaseEnvironment if prefix else _DatabaseEnvironment
    try:
        settings = model(_env_prefix=base)
    except ValidationError as exc:
        fields = ', '.join(base + str(error['loc'][0]).upper() for error in exc.errors(include_input=False))
        raise ValueError(f'Invalid or missing database settings: {fields}') from None

    return {
        'host': settings.host,
        'port': settings.port,
        'database': settings.name if prefix else 'postgres',
        'username': settings.user,
        'password': settings.password.get_secret_value(),
    }


def get_database_url(service: str) -> URL:
    try:
        parameters = database_parameters(service.upper())
    except ValueError as exc:
        raise RuntimeError(str(exc)) from None
    return URL.create('postgresql+psycopg', **parameters)


def schema_search_path(schema: str) -> str:
    return f'{schema},public,pg_catalog,pg_temp'


def connection_options(schema: str, **settings: int) -> dict[str, str]:
    options = {'search_path': schema_search_path(schema), **settings}
    return {'options': ' '.join(f'-c{key}={value}' for key, value in options.items())}


def get_engine(service: str) -> AsyncEngine:
    if service not in _engines:
        _engines[service] = create_async_engine(
            get_database_url(service),
            pool_pre_ping=True,
            connect_args=connection_options(service),
        )

    return _engines[service]

def _get_session_factory(service: str) -> async_sessionmaker[AsyncSession]:
    if service not in _session_factories:
        _session_factories[service] = async_sessionmaker(
            bind=get_engine(service),
            class_=AsyncSession,
            expire_on_commit=False,
        )

    return _session_factories[service]


@asynccontextmanager
async def get_db_session(service: str, *, keep_connection: bool = True) -> AsyncGenerator[AsyncSession, None]:
    """Pin the connection across commits when a caller uses session-level database state."""
    if not keep_connection:
        async with _get_session_factory(service)() as session:
            yield session
        return
    # Keep one connection across commits until the session context exits.
    async with (
        get_engine(service).connect() as connection,
        _get_session_factory(service)(bind=connection) as session,
    ):
        yield session


async def dispose_engine() -> None:
    global _engines, _session_factories

    for _engine in _engines.values():
        await _engine.dispose()

    _engines = {}
    _session_factories = {}
