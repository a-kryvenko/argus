"""Read the current DONKI originals referenced by Clio."""
import hashlib
import json
from typing import Literal

import httpx
from common.data.datamanager import read_reference
from common.data.files import FileReference
from forecast.event_inputs import EventInputs, SourcePoll
from pydantic import AwareDatetime, BaseModel

from prophet.services.events.donki import normalize_event_inputs


class Snapshot(SourcePoll):
    endpoint: Literal["CME", "HSS", "IPS", "WSAEnlilSimulations"]
    file: FileReference


class SnapshotList(BaseModel):
    schema_version: Literal[3, 4, 5]
    read_at: AwareDatetime
    polls: list[Snapshot]


def _load_poll(snapshot: Snapshot) -> SourcePoll:
    content = read_reference(snapshot.file, max_bytes=8 * 1024 * 1024)
    if hashlib.sha256(content).hexdigest() != snapshot.sha256:
        raise ValueError("DONKI checksum differs from its receipt")
    records = json.loads(content)
    if not isinstance(records, list):
        raise ValueError("Expected DONKI records as a list")  # noqa: TRY004 - malformed JSON payload
    if snapshot.record_count is not None and len(records) != snapshot.record_count:
        raise ValueError("Invalid DONKI record count")
    return SourcePoll(**snapshot.model_dump(exclude={"file", "record_count"}),
                      record_count=len(records), records=records)


def read_events(client: httpx.Client, url: str, token: str) -> EventInputs:
    path = url.rstrip("/") + "/internal/v1/observations/solar-wind-events/inputs"

    def read_snapshots() -> EventInputs:
        response = client.get(path, headers={"Authorization": f"Bearer {token}"})
        response.raise_for_status()
        data = response.json()
        if data.get("schema_version") in (1, 2):
            # Allow Prophet to deploy before Clio switches to file references.
            return EventInputs.model_validate(data, extra="ignore")
        snapshots = SnapshotList.model_validate(data)
        inputs = EventInputs(schema_version=2, read_at=snapshots.read_at,
                             polls=[_load_poll(snapshot) for snapshot in snapshots.polls])
        inputs.events, inputs.enlil_arrivals = normalize_event_inputs(inputs)
        for poll in inputs.polls:
            poll.records.clear()
        return inputs

    try:
        return read_snapshots()
    except FileNotFoundError:
        # Clio may retire an object between listing snapshots and reading S3.
        return read_snapshots()
