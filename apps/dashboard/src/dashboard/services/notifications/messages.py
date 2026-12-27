"""The text of each announcement."""
from dataclasses import dataclass
from datetime import datetime

STORM_PAGE = '/conditions/geomagnetic-activity'
WIND_PAGE = '/conditions/solar-wind-speed'
# Stands for the time in `Message.at`, which push messages show in the reader's time zone.
TIME = '{time}'


@dataclass(frozen=True)
class Message:
    title: str
    body: str
    page: str
    at: str | None = None

    def text(self) -> str:
        """The body with its time in UTC."""
        if self.at is None:
            return self.body
        return self.body.replace(TIME, f'{datetime.fromisoformat(self.at):%A, %d %B, %H:%M} UTC')


def storm_level(kp: float) -> str:
    """Kp and its NOAA level, rounded to a whole number as on the site."""
    whole = 9 if kp >= 9 else min(int(kp + 0.5), 8)
    label = {5: 'minor', 6: 'moderate', 7: 'strong', 8: 'severe', 9: 'extreme'}[whole]
    return f'Kp is {kp:.1f}: a G{whole - 4} ({label}) storm.'


def describe(code: str, details: dict) -> Message:
    match code:
        case 'storm_expected':
            return Message('Geomagnetic storm expected', 'Kp may reach 5 or higher within the next few hours.', STORM_PAGE)
        case 'storm_started':
            return Message('Geomagnetic storm in progress', storm_level(details['kp']), STORM_PAGE)
        case 'storm_strong':
            return Message('Strong geomagnetic storm in progress', storm_level(details['kp']), STORM_PAGE)
        case 'wind_expected':
            return Message('High-speed solar wind expected', 'The speed is likely to pass 600 km/s soon.', WIND_PAGE)
        case 'wind_started':
            return Message('High-speed solar wind', f'The average speed over the last hour is {details["speed"]} km/s.', WIND_PAGE)
        case 'cme_expected':
            return Message('CME expected to reach Earth',
                           f'Estimated arrival: {TIME}, give or take a day. A geomagnetic storm is possible.',
                           '/conditions/solar-events', details['arrival_at'])
        case 'test':
            return Message('Test notification', 'Notifications from Argus SunWatch reach you here.', '/dashboard/settings')
    raise ValueError(f'Unknown announcement {code}')
