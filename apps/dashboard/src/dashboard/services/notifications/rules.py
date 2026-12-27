"""Decide which space weather events to announce. No input or output happens here.

The limits come from a replay of the January 2024 - December 2026 forecasts, counting
one announcement per period of activity.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

STORM, CME, WIND = KINDS = ('storm', 'cme', 'wind')

# The site rounds Kp to a whole number, so a G1 storm starts at 5- and a G3 storm at 7-.
STORM_KP, STRONG_KP = 4.5, 6.5
STORM_CHANCE, STORM_HORIZON = 0.2, timedelta(hours=6)
FAST_STORM_CHANCE = 0.5
KP_INTERVAL = timedelta(hours=3)

FAST_WIND = 600
WIND_CHANCE, WIND_HORIZON = 0.5, timedelta(hours=12)

CME_NOTICE = timedelta(hours=24)
# Predictions this close describe one arrival: several CMEs often share a simulation.
CME_MERGE = timedelta(hours=12)

QUIET = timedelta(hours=12)
MAX_FORECAST_AGE = timedelta(hours=3)
MAX_OBSERVATION_AGE = timedelta(minutes=30)

Series = list[tuple[datetime, float]]


@dataclass(frozen=True)
class Chances:
    """The chance of reaching a level at each forecast time."""
    issued_at: datetime
    values: Series


@dataclass(frozen=True)
class Arrival:
    cme_id: str
    arrival_at: datetime


@dataclass(frozen=True)
class Conditions:
    """What is known now. None means the source did not answer."""
    kp: Series | None = None
    speed: Series | None = None
    storm: Chances | None = None
    fast_storm: Chances | None = None
    fast_wind: Chances | None = None
    arrivals: list[Arrival] | None = None


@dataclass(frozen=True)
class EpisodeState:
    active_at: datetime
    strong: bool = False


@dataclass(frozen=True)
class Announcement:
    kind: str
    code: str
    expires_at: datetime
    details: dict = field(default_factory=dict)


def recent(series: Series | None, now: datetime, length: timedelta, minimum: int) -> list[float] | None:
    """Minute values of the latest `length`, or None when they are old or have gaps."""
    known = [(time, value) for time, value in series or [] if time <= now]
    if not known:
        return None
    latest = max(time for time, _ in known)
    values = [value for time, value in known if time > latest - length]
    return values if now - latest <= MAX_OBSERVATION_AGE and len(values) >= minimum else None


def sustained_kp(series: Series | None, now: datetime) -> float | None:
    """The level Kp held for 15 minutes; the one-minute estimate can jump briefly."""
    values = recent(series, now, timedelta(minutes=15), 10)
    return min(values) if values else None


def hourly_speed(series: Series | None, now: datetime) -> float | None:
    values = recent(series, now, timedelta(hours=1), 30)
    return sum(values) / len(values) if values else None


def is_fresh(chances: Chances | None, now: datetime) -> bool:
    return chances is not None and now - chances.issued_at <= MAX_FORECAST_AGE


def storm_expected(conditions: Conditions, now: datetime) -> bool:
    scheduled, fast = conditions.storm, conditions.fast_storm
    # The model was trained and checked on the starts of the three-hour Kp intervals only.
    return (is_fresh(scheduled, now) and any(
        chance >= STORM_CHANCE and time.hour % 3 == 0 and time + KP_INTERVAL > now
        and time <= scheduled.issued_at + STORM_HORIZON for time, chance in scheduled.values)
    ) or (is_fresh(fast, now) and any(
        chance >= FAST_STORM_CHANCE and time + KP_INTERVAL > now for time, chance in fast.values))


def wind_expected(conditions: Conditions, now: datetime) -> bool:
    wind = conditions.fast_wind
    return is_fresh(wind, now) and any(
        chance >= WIND_CHANCE and now < time <= wind.issued_at + WIND_HORIZON for time, chance in wind.values)


def is_new(episode: EpisodeState | None, now: datetime) -> bool:
    return episode is None or now - episode.active_at > QUIET


def continued(episode: EpisodeState | None, now: datetime, *, known: bool) -> EpisodeState | None:
    """The episode without new activity. Missing observations do not count as quiet time."""
    if episode is None or known or is_new(episode, now):
        return episode
    return EpisodeState(now, episode.strong)


def check_storm(conditions: Conditions, episode: EpisodeState | None,
                now: datetime) -> tuple[EpisodeState | None, list[Announcement]]:
    kp = sustained_kp(conditions.kp, now)
    started = kp is not None and kp >= STORM_KP
    if not started and not storm_expected(conditions, now):
        return continued(episode, now, known=kp is not None), []
    new = is_new(episode, now)
    strong = started and kp >= STRONG_KP
    known_strong = not new and episode.strong
    expires_at = now + timedelta(hours=3)
    events = []
    if strong and not known_strong:
        events.append(Announcement(STORM, 'storm_strong', expires_at, {'kp': kp}))
    elif new and started:
        events.append(Announcement(STORM, 'storm_started', expires_at, {'kp': kp}))
    elif new:
        events.append(Announcement(STORM, 'storm_expected', expires_at))
    return EpisodeState(now, strong or known_strong), events


def check_wind(conditions: Conditions, episode: EpisodeState | None,
               now: datetime) -> tuple[EpisodeState | None, list[Announcement]]:
    speed = hourly_speed(conditions.speed, now)
    started = speed is not None and speed >= FAST_WIND
    if not started and not wind_expected(conditions, now):
        return continued(episode, now, known=speed is not None), []
    events = []
    if is_new(episode, now):
        expires_at = now + timedelta(hours=3)
        events.append(Announcement(WIND, 'wind_started', expires_at, {'speed': round(speed)}) if started
                      else Announcement(WIND, 'wind_expected', expires_at))
    return EpisodeState(now), events


def check_cme(conditions: Conditions, announced: list[Arrival], now: datetime) -> list[Announcement]:
    """Arrivals due within a day, except those already announced under this or a nearby time."""
    known, events = list(announced), []
    for arrival in sorted(conditions.arrivals or [], key=lambda item: item.arrival_at):
        if not now < arrival.arrival_at <= now + CME_NOTICE:
            continue
        if any(arrival.cme_id == other.cme_id or abs(arrival.arrival_at - other.arrival_at) <= CME_MERGE for other in known):
            continue
        known.append(arrival)
        events.append(Announcement(CME, 'cme_expected', arrival.arrival_at,
                                   {'cme_id': arrival.cme_id, 'arrival_at': arrival.arrival_at.isoformat()}))
    return events
