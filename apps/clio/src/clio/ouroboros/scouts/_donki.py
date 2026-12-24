"""Shared DONKI snapshot collection."""

import json
from datetime import UTC, datetime, timedelta

import requests

from clio.config import load_observation_config
from clio.observationcatalog import DONKI_SOURCES
from clio.ouroboros.scouts import Scout, Snapshot

BASE_URL = "https://ccmc.gsfc.nasa.gov/DONKI-API/get/"
MAX_BYTES = 8 * 1024 * 1024


def _invalid_constant(value: str) -> None:
    raise ValueError("Nonfinite DONKI value: " + value)


def decode(content: bytes) -> list[dict]:
    if len(content) > MAX_BYTES:
        raise ValueError("DONKI response exceeds 8 MiB")
    payload = json.loads(content, parse_constant=_invalid_constant)
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise ValueError("DONKI response must be a list of objects")
    return payload


def _validate_records(endpoint: str, content: bytes) -> None:
    identity, time_field = {
        "CME": ("activityID", "startTime"),
        "HSS": ("hssID", "eventTime"),
        "IPS": ("activityID", "eventTime"),
        "WSAEnlilSimulations": ("simulationID", "modelCompletionTime"),
    }[endpoint]
    for row in decode(content):
        if not isinstance(row.get(identity), str) or not row[identity]:
            raise ValueError("DONKI record identity is missing")
        value = row.get(time_field)
        if not isinstance(value, str):
            raise ValueError("DONKI record time is missing")  # noqa: TRY004 - invalid source data
        time = datetime.fromisoformat(value)
        if time.tzinfo is None:
            raise ValueError("DONKI record time must include a timezone")


def fetch_snapshot(endpoint: str, lookback_days: int, now: datetime) -> Snapshot:
    source = DONKI_SOURCES[endpoint]
    end = now.date()
    start = end - timedelta(days=lookback_days)
    with requests.get(
        BASE_URL + endpoint,
        params={"startDate": start.isoformat(), "endDate": end.isoformat()},
        timeout=(10, 45),
        stream=True,
        allow_redirects=False,
    ) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError("DONKI did not return HTTP 200")
        content = bytearray()
        for chunk in response.iter_content(65536):
            content.extend(chunk)
            if len(content) > MAX_BYTES:
                raise ValueError("DONKI response exceeds 8 MiB")

    raw = bytes(content)
    _validate_records(endpoint, raw)
    return Snapshot(source, datetime.now(UTC), raw, "application/json")


class _DonkiScout(Scout):
    ENDPOINT: str

    @classmethod
    def get_name(cls) -> str:
        return DONKI_SOURCES[cls.ENDPOINT]

    @classmethod
    def fetch(cls) -> Snapshot:
        days = load_observation_config().solar_wind_events.lookback_days
        return fetch_snapshot(cls.ENDPOINT, days, datetime.now(UTC))
