"""Short forecasts of mean hourly L1 speed at and after front detection."""
import pandas as pd

from prophet.services.generation.fast_l1_model import HOUR, MINUTE


class FastL1SpeedForecaster:
    registry_name = 'plasma_speed_fast_l1'

    def __init__(self, bundle: dict) -> None:
        if bundle != {'kind': 'five_minute_median', 'hours': 3, 'followup_minutes': 15}:
            raise ValueError('Invalid fast L1 speed model')

    def forecast_frame(self, wind: pd.DataFrame, *, trigger, issue_time, cutoff: pd.Timestamp) -> pd.DataFrame | None:
        crossing = trigger.trigger_time
        first_issue = max(crossing + MINUTE, wind.at[crossing, 'received_at'])
        targets = pd.date_range(first_issue.floor('h') + HOUR, periods=3, freq=HOUR)
        window = wind.loc[cutoff - 4 * MINUTE:cutoff]
        ready = (window.plasma_received_at.le(issue_time) & window.plasma_speed.between(100, 2500)
                 & window.plasma_speed_spacecraft.eq(wind.at[crossing, 'spacecraft']))
        speed = window.loc[ready, 'plasma_speed']
        if len(speed) < 4:
            return None
        return pd.DataFrame({'valid_time': targets[targets > issue_time], 'v_point': speed.median()})
