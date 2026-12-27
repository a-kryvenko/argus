"""When a space weather event is announced, and when it is not."""
from datetime import UTC, datetime, timedelta

import pytest
from dashboard.services.notifications.messages import describe
from dashboard.services.notifications.rules import (
    Arrival,
    Chances,
    Conditions,
    EpisodeState,
    check_cme,
    check_storm,
    check_wind,
)

NOW = datetime(2026, 12, 27, 12, 10, tzinfo=UTC)
ISSUED = NOW.replace(minute=0)
HOUR = timedelta(hours=1)


def minutes(value, *, count=60, now=NOW, age=3):
    return [(now - timedelta(minutes=age + index), value) for index in range(count)]


def chances(probability, *, lead=3, issued_at=ISSUED):
    return Chances(issued_at, [(issued_at + lead * HOUR, probability)])


def codes(events):
    return [event.code for event in events]


@pytest.mark.parametrize(('conditions', 'expected'), [
    (Conditions(kp=minutes(2.0), storm=chances(0.2)), ['storm_expected']),
    (Conditions(kp=minutes(2.0), storm=chances(0.19)), []),
    # The storm model is checked on the starts of three-hour intervals, up to six hours ahead.
    (Conditions(kp=minutes(2.0), storm=chances(0.9, lead=4)), []),
    (Conditions(kp=minutes(2.0), storm=chances(0.9, lead=9)), []),
    (Conditions(kp=minutes(2.0), storm=chances(0.9, lead=6, issued_at=NOW - 6 * HOUR)), []),
    (Conditions(kp=minutes(2.0), fast_storm=chances(0.5)), ['storm_expected']),
    (Conditions(kp=minutes(2.0), fast_storm=chances(0.49)), []),
    (Conditions(storm=chances(0.2)), ['storm_expected']),
    # 5- is a G1 storm on the site, 4+ is not.
    (Conditions(kp=minutes(4.67)), ['storm_started']),
    (Conditions(kp=minutes(4.33)), []),
    (Conditions(kp=minutes(4.67), storm=chances(0.9)), ['storm_started']),
    (Conditions(kp=minutes(6.67)), ['storm_strong']),
    # A brief jump, a gap and old measurements prove nothing.
    (Conditions(kp=[*minutes(5.0, count=8), *minutes(3.0, count=20, age=11)]), []),
    (Conditions(kp=minutes(5.0, count=5)), []),
    (Conditions(kp=minutes(5.0, age=31)), []),
    (Conditions(), []),
])
def test_a_new_storm(conditions, expected):
    state, events = check_storm(conditions, None, NOW)
    assert codes(events) == expected
    assert (state is not None) == bool(expected)


def follow(check, steps):
    """Run a check over (hours from now, conditions) steps and collect what each one announces."""
    state, announced = None, []
    for hours, conditions in steps:
        state, events = check(conditions(NOW + hours * HOUR), state, NOW + hours * HOUR)
        announced.append(codes(events))
    return announced


def kp(value):
    return lambda now: Conditions(kp=minutes(value, now=now))


def speed(value):
    return lambda now: Conditions(speed=minutes(value, now=now))


def unknown(_):
    return Conditions()


def warning(now):
    return Conditions(kp=minutes(3.0, now=now), storm=chances(0.3, issued_at=now.replace(minute=0), lead=3 - now.hour % 3))


def test_one_storm_is_announced_once_and_again_when_it_becomes_strong():
    assert follow(check_storm, [
        (0, warning), (1, warning), (3, kp(5.0)), (6, kp(3.0)), (12, kp(5.33)),
        (14, kp(7.0)), (15, kp(6.0)), (16, kp(7.0)),
        # Quiet for more than 12 hours: the next one is a new storm.
        (20, kp(2.0)), (28, kp(2.0)), (29, kp(5.0)), (30, kp(7.0)),
    ]) == [['storm_expected'], [], [], [], [], ['storm_strong'], [], [], [], [], ['storm_started'], ['storm_strong']]


def test_missing_measurements_do_not_end_a_storm():
    outage = [(hour, unknown) for hour in range(1, 20)]
    assert follow(check_storm, [(0, kp(5.0)), *outage, (20, kp(5.0))])[-1] == []
    quiet = [(hour, kp(2.0)) for hour in range(1, 20)]
    assert follow(check_storm, [(0, kp(5.0)), *quiet, (20, kp(5.0))])[-1] == ['storm_started']


def test_fast_wind_is_announced_when_it_starts_or_is_about_to():
    expected = Conditions(speed=minutes(480), fast_wind=chances(0.5, lead=12))
    assert codes(check_wind(expected, None, NOW)[1]) == ['wind_expected']
    for quiet in (Conditions(speed=minutes(480), fast_wind=chances(0.49)),
                  Conditions(speed=minutes(480), fast_wind=chances(0.9, lead=13)),
                  Conditions(speed=minutes(480), fast_wind=chances(0.9, lead=8, issued_at=NOW - 4 * HOUR)),
                  # An hourly mean needs most of the hour.
                  Conditions(speed=minutes(700, count=20))):
        assert check_wind(quiet, None, NOW) == (None, [])
    assert follow(check_wind, [(0, speed(600)), (5, speed(500)), (10, speed(650)), (23, speed(640))]) == [
        ['wind_started'], [], [], ['wind_started']]


def test_an_arrival_is_announced_a_day_ahead_and_only_once():
    def due(*arrivals, announced=()):
        return [event.details['cme_id'] for event in check_cme(Conditions(arrivals=list(arrivals)), list(announced), NOW)]

    first = Arrival('first', NOW + 24 * HOUR)
    assert due(first) == ['first']
    assert due(Arrival('later', NOW + 25 * HOUR)) == []
    assert due(Arrival('past', NOW - HOUR)) == []
    # A revised time of the same CME, and another CME in the same simulation.
    assert due(Arrival('first', NOW + 2 * HOUR), announced=[first]) == []
    assert due(Arrival('second', NOW + 12 * HOUR), announced=[first]) == []
    assert due(Arrival('second', NOW + 11 * HOUR), announced=[first]) == ['second']
    assert due(first, Arrival('second', NOW + 20 * HOUR)) == ['second']
    assert check_cme(Conditions(), [], NOW) == []


def test_messages_state_the_level_and_the_time():
    assert describe('storm_started', {'kp': 4.67}).body == 'Kp is 4.7: a G1 (minor) storm.'
    assert describe('storm_strong', {'kp': 8.67}).body == 'Kp is 8.7: a G4 (severe) storm.'
    assert describe('storm_strong', {'kp': 9.0}).body == 'Kp is 9.0: a G5 (extreme) storm.'
    cme = describe('cme_expected', {'arrival_at': '2026-12-28T06:00:00+00:00'})
    assert cme.text().startswith('Estimated arrival: Monday, 28 December, 06:00 UTC, give or take a day.')


def test_an_active_episode_survives_a_restart():
    state = EpisodeState(NOW - HOUR, strong=True)
    assert check_storm(Conditions(kp=minutes(7.0)), state, NOW) == (EpisodeState(NOW, strong=True), [])
