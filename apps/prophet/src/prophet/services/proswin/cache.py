"""Optional immutable native-horizon forecasts; failed reads leave DLinear usable."""
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

from common.config import get_config
from forecast.inputs import ProswinPrediction

logger = logging.getLogger(__name__)
# Each solar image predicts the speed at one hour, four days later.
HORIZON_HOURS = 96


def cache_root() -> Path:
    return Path(os.getenv('PROPHET_PROSWIN_CACHE', str(get_config().data_root / 'prophet/proswin')))


def prediction_path(root: Path, valid: datetime) -> Path:
    return root / 'predictions' / f'{valid:%Y%m%dT%H}.json'


def read_predictions(as_of: datetime, *, ready_at: datetime | None = None) -> list[ProswinPrediction]:
    issue = as_of.replace(minute=0, second=0, microsecond=0)
    ready_at = ready_at or as_of
    result = []
    for lead in range(1, HORIZON_HOURS + 1):
        valid = issue + timedelta(hours=lead)
        path = prediction_path(cache_root(), valid)
        try:
            record = ProswinPrediction.model_validate(json.loads(path.read_text()))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, TypeError):
            logger.warning('PROSWIN record unavailable: %s', path, exc_info=True)
            continue
        causal = record.available_at <= as_of or (
            record.source_cutoff is not None and record.source_cutoff <= as_of)
        if (causal and record.available_at <= ready_at and record.valid_time == valid
                and record.image_slot + timedelta(hours=HORIZON_HOURS) == valid):
            result.append(record)
    return result
