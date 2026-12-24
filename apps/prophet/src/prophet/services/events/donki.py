"""Normalize external DONKI events and ENLIL arrival records."""
import math
from datetime import UTC, datetime

from forecast.event_inputs import EnlilArrivalInput, EventInputs
from forecast.solar_wind_events import ArrivalSourceReceipt, SolarWindEvent


def timestamp(value):
    if not value or not isinstance(value, str):
        return None
    try:
        result = datetime.fromisoformat(value)
        return result.astimezone(UTC) if result.tzinfo else None
    except ValueError:
        return None


def positive(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError):
        return None


def published(row, cutoff):
    value = row.get('submissionTime')
    if value is None:
        return True
    submitted = timestamp(value)
    return submitted is not None and submitted <= cutoff


def simulation_key(row, cutoff):
    completed = timestamp(row.get('modelCompletionTime'))
    if completed is None or completed > cutoff:
        return None
    # Nested CME responses and standalone simulations use the same DONKI link.
    return row.get('link') or row.get('simulationID')


def normalize_event_inputs(inputs: EventInputs) -> tuple[list[SolarWindEvent], list[EnlilArrivalInput]]:
    polls = {}
    for poll in sorted(inputs.polls, key=lambda p: (p.received_at, p.sha256)):
        if poll.received_at <= inputs.read_at:
            polls[poll.endpoint] = poll
    events, simulations = {}, {}
    receipts = {}
    # Process nested CME simulations first. Standalone ENLIL results override them
    # while retaining both receipts and any missing CME associations.
    for endpoint, poll in sorted(polls.items()):
        # A later read must not expose information unavailable at the last successful poll.
        cutoff = poll.received_at
        receipt = ArrivalSourceReceipt(endpoint=endpoint, sha256=poll.sha256, received_at=cutoff)
        for row in poll.records:
            if not published(row, cutoff):
                continue
            if endpoint == 'CME':
                event_id, onset = row.get('activityID'), timestamp(row.get('startTime'))
                if not event_id or onset is None or onset > cutoff:
                    continue
                events[endpoint, event_id] = SolarWindEvent(event_id=event_id, kind='cme', status='detected',
                    source='DONKI', source_ids=[event_id], source_url=row.get('link'),
                    available_at=poll.received_at, observed_at=onset)
                analyses = [a for a in row.get('cmeAnalyses') or [] if published(a, cutoff)]
                speeds = [a for a in analyses if positive(a.get('speed')) is not None]
                if speeds:
                    best = max(speeds, key=lambda a: (
                        bool(a.get('isMostAccurate')),
                        timestamp(a.get('submissionTime')) or datetime(1970, 1, 1, tzinfo=UTC),
                    ))
                    events[endpoint, event_id].initial_speed_km_s = positive(best['speed'])
                for analysis in analyses:
                    for simulation in analysis.get('enlilList') or []:
                        key = simulation_key(simulation, cutoff)
                        if key:
                            receipts.setdefault(key, {})[endpoint] = receipt
                            old = simulations.get(key)
                            ids = set((old[0].get('cmeIDs') or []) if old else [])
                            ids.update(simulation.get('cmeIDs') or [event_id])
                            simulations[key] = ({**simulation, 'cmeIDs': sorted(ids)}, poll.received_at)
            elif endpoint == 'WSAEnlilSimulations':
                key = simulation_key(row, cutoff)
                if key:
                    receipts.setdefault(key, {})[endpoint] = receipt
                    old = simulations.get(key)
                    ids = [c['CMEID'] for c in row.get('cmeInputs') or [] if c.get('CMEID')]
                    received = poll.received_at
                    if old and not ids:
                        ids = old[0]['cmeIDs']
                        received = max(received, old[1])
                    simulations[key] = ({**row, 'cmeIDs': ids}, received)
            elif endpoint in ('HSS', 'IPS'):
                event_id = row.get('hssID') if endpoint == 'HSS' else row.get('activityID')
                onset = timestamp(row.get('eventTime'))
                # HSS currently has no location field; require an identified L1 instrument.
                near_earth = row.get('location') in ('Earth', 'L1')
                if endpoint == 'HSS' and row.get('location') is None:
                    near_earth = any(i.get('displayName', '').split(':')[0] in
                        ('ACE', 'DSCOVR', 'Wind', 'SOLAR-1', 'IMAP') for i in row.get('instruments') or [])
                if not event_id or onset is None or onset > cutoff or not near_earth:
                    continue
                linked = [x['activityID'] for x in row.get('linkedEvents') or [] if x.get('activityID')]
                events[endpoint, event_id] = SolarWindEvent(event_id=event_id,
                    kind='hss' if endpoint == 'HSS' else 'interplanetary_shock', status='observed',
                    source='DONKI', source_ids=linked, source_url=row.get('link'),
                    available_at=poll.received_at, observed_at=onset)

    # Retain external alternatives and retractions without selecting a version.
    predictions = []
    for key, (row, received) in sorted(simulations.items()):
        completed = timestamp(row.get('modelCompletionTime'))
        arrival = timestamp(row.get('estimatedShockArrivalTime'))
        invalid = ('invalid_arrival_time' if row.get('estimatedShockArrivalTime') is not None and arrival is None
                   else 'arrival_precedes_completion' if arrival is not None and arrival < completed else None)
        predictions.append(EnlilArrivalInput(simulation_id=key,
            cme_ids=sorted(set(row.get('cmeIDs') or [])),
            available_at=received, model_completed_at=completed,
            earth_arrival_at=arrival, source_url=row.get('link'),
            duration_hours=positive(row.get('estimatedDuration')),
            glancing_blow=row.get('isEarthGB'), minor_impact=row.get('isEarthMinorImpact'),
            invalid_reason=invalid,
            receipts=sorted(receipts[key].values(), key=lambda r: (r.received_at, r.endpoint))))
    observations = sorted(events.values(), key=lambda e: (e.observed_at or inputs.read_at, e.event_id))
    return observations, predictions
