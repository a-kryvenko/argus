"""Estimate S10, M10 and Y10 from Clio's hourly GOES means."""
import logging
from datetime import timedelta

import numpy as np
import pandas as pd
from common.config import get_config
from forecast.observation_inputs import SourceMeasurement

from prophet.services.inputs.observations import read_hourly_history

logger = logging.getLogger(__name__)
HISTORY_DAYS = 35
BACKGROUND = 'goes_xray_background'


def read_goes_history(client, url, token, as_of):
    from forecast_core.data_pipelines.solar_indices import REQUIRED_GOES_COLUMNS

    # The first day needs the background of the day before it.
    start = as_of.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=HISTORY_DAYS + 1)
    metrics = [name for name in REQUIRED_GOES_COLUMNS if name not in ('timestamp', 'goes_euvs_quality_valid')]
    return read_hourly_history(client.get, url, token, start, as_of, metrics)


def goes_samples(points):
    """Place each hourly mean at the middle of its hour, with the preceding UTC day's X-ray background."""
    samples = pd.DataFrame(points)
    hours = pd.to_datetime(samples.time, utc=True)
    background = pd.to_numeric(samples[BACKGROUND]).groupby(hours.dt.floor('D')).first()
    samples[BACKGROUND] = (hours.dt.floor('D') - pd.Timedelta(days=1)).map(background)
    return samples.assign(timestamp=hours + pd.Timedelta(minutes=30), goes_euvs_quality_valid=True)


def solar_measurements(points, as_of):
    """Calibrate source samples here; absence never fabricates an index."""
    from forecast_core.data_pipelines.solar_indices import (
        extract_solar_index_observations,
        extract_solar_indices,
        load_solar_index_calibrations,
    )
    config = get_config()
    setting = config.models_registry.get('models', {}).get('solar_index_calibration', {})
    if not setting.get('calibration_path') or not points:
        return []
    try:
        calibration = load_solar_index_calibrations(config.workdir / setting['calibration_path'])
        samples = goes_samples(points)
        samples = samples.loc[samples.timestamp.le(as_of)].sort_values('timestamp')
        completed = samples.loc[samples.timestamp.lt(pd.Timestamp(as_of).floor('D'))]
        rows = []
        if not completed.empty:
            daily = extract_solar_indices(completed, calibration).rename(columns={'timestamp': 'observed_at'})
            rows.extend(daily.to_dict('records'))
        # Current hourly estimate uses only samples up to that hour boundary.
        current = samples.loc[samples.timestamp.ge(pd.Timestamp(as_of).floor('D') - pd.Timedelta(days=1))]
        if not current.empty:
            hourly = extract_solar_index_observations(current, calibration, pd.Timestamp(as_of))
            rows.extend(hourly.loc[hourly.observed_at.eq(pd.Timestamp(as_of).floor('h'))].to_dict('records'))
        values = {(row['observed_at'], metric): SourceMeasurement(metric=metric, value=float(row[metric]),
                  observed_at=row['observed_at']) for row in rows for metric in ('s10', 'm10', 'y10')
                  if pd.notna(row[metric]) and np.isfinite(row[metric])}
        return list(values.values())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        logger.exception('Solar indices unavailable: Prophet calibration failed')
        return []
