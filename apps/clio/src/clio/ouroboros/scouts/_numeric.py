"""Common handling for raw numeric feeds within a single poll."""

import math
from collections.abc import Callable
from datetime import UTC, datetime

import requests

from clio.db.models.raw_observation import RawObservation


def json_records(url: str) -> list[dict]:
    response = requests.get(url, timeout=25)
    response.raise_for_status()
    records = response.json()
    if (
        not isinstance(records, list)
        or not records
        or not all(isinstance(row, dict) for row in records)
    ):
        raise ValueError(f"Expected a nonempty list of records from {url}")
    return records


def utc_time(stamp: str) -> datetime:
    at = datetime.fromisoformat(stamp)
    return at.astimezone(UTC) if at.tzinfo else at.replace(tzinfo=UTC)


class Samples:
    def __init__(self, source: str) -> None:
        self.source = source
        self.received_at = datetime.now(UTC)
        self._rows: dict[tuple[datetime, str], RawObservation] = {}

    def add(
        self,
        at: datetime,
        metric: str,
        value: object,
        *,
        flagged: bool = False,
        spacecraft: str | None = None,
        accepts: Callable[[float], bool] = lambda value: value >= 0,
    ) -> None:
        if at > self.received_at:
            return

        raw = "" if value is None else str(value)
        try:
            number = float(raw)
            valid = math.isfinite(number) and accepts(number)
        except ValueError:
            valid = False

        # A feed may revise the same measurement within one response.
        self._rows[at, metric] = RawObservation(
            received_at=self.received_at,
            observed_at=at,
            metric=metric,
            value=raw,
            source=self.source,
            spacecraft=spacecraft,
            quality="good" if valid and not flagged else "bad",
        )

    def observations(self) -> list[RawObservation]:
        return sorted(self._rows.values(), key=lambda row: row.observed_at)
