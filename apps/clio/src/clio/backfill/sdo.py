"""Fill missing SDO originals from their dated NRT source."""
from datetime import UTC, datetime, timedelta

from clio.backfill.file_batch import FileReport, collect_file_slots
from clio.files.downloads import CHANNELS, download_sdo, utc
from clio.files.publish import Candidate
from clio.files.storage import find
from clio.slots import floor_slot, slots


def observation_slots(now, *, days, resolution_minutes):
    current = utc(now)
    interval = slots(current - timedelta(days=days), current + timedelta(microseconds=1), resolution_minutes)
    return list(reversed(interval))


MATCH_TOLERANCE = timedelta(minutes=2)


async def collect(policy, *, channel, source, now) -> FileReport:
    observation = next(metric for metric, name in CHANNELS.items() if name == channel)
    resolution = policy.resolution_minutes
    interval = observation_slots(now, days=policy.backfill_days, resolution_minutes=resolution)

    def slot_for(stamp):
        return floor_slot(stamp + MATCH_TOLERANCE, resolution)

    async def retained():
        if not interval:
            return []
        rows = await find(observation, start=interval[-1]-MATCH_TOLERANCE,
                    end=interval[0]+MATCH_TOLERANCE+timedelta(seconds=1))
        return [row for row in rows
                if abs(slot_for(row['observed_at']) - row['observed_at']) <= MATCH_TOLERANCE]

    def candidates(pending):
        return [Candidate(slot, (channel, lambda: datetime.now(UTC))) for slot in interval if slot in pending]

    result = await collect_file_slots(
        observation=observation, source=source, required=interval,
        find_retained=retained, slot_for=slot_for, candidates=candidates, download=download_sdo, extension='.fits', workers=4,
    )
    return result.summary(source)
