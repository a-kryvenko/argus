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
    schema_version: Literal[5]
    read_at: AwareDatetime
    polls: list[Snapshot]


def _load_poll(snapshot: Snapshot) -> SourcePoll:
    content = read_reference(snapshot.file, max_bytes=8 * 1024 * 1024)
    if hashlib.sha256(content).hexdigest() != snapshot.sha256:
        raise ValueError("DONKI checksum differs from its receipt")
    records = json.loads(content)
    if not isinstance(records, list):
        raise ValueError("Expected DONKI records as a list")  # noqa: TRY004 - malformed JSON payload
    return SourcePoll(**snapshot.model_dump(exclude={"file", "record_count"}),
                      record_count=len(records), records=records)


def read_events(client: httpx.Client) -> EventInputs:
    def read_snapshots() -> EventInputs:
        response = client.get("/internal/v1/observations/solar-wind-events/inputs")
        response.raise_for_status()
        snapshots = SnapshotList.model_validate(response.json())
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
