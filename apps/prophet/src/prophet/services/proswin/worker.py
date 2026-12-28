"""Prepare PROSWIN predictions for one queued job; completed slots are reused."""
import argparse
import hashlib
import io
import json
import logging
import os
import signal
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
from common.config import get_config
from common.data.datamanager import temporary_file
from forecast.inputs import ProswinPrediction
from forecast.observation_inputs import ObservationInputs
from forecast_core.models.proswin import digest, physical_features

from prophet.services.files import atomic_write
from prophet.services.heavy_task import heavy_task
from prophet.services.inputs.clio import clio_client, clio_timestamp
from prophet.services.proswin.cache import (
    HORIZON_HOURS,
    cache_root,
    prediction_path,
    read_predictions,
)

logger = logging.getLogger(__name__)
SUNSPOTS_URL = 'https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.csv'
CHANNELS = ('171', '211')
HORIZON = pd.Timedelta(hours=HORIZON_HOURS)
# Predictions are reproducible; keep them for audit.
RETENTION_SECONDS = 45 * 86400


def get(client, url, **kwargs):
    for attempt in range(4):
        try:
            response = client.get(url, **kwargs)
            response.raise_for_status()
            return response
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def read_sunspots(client, root: Path, now: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Refresh the sunspot table daily; the snapshot keeps its real retrieval time."""
    table, metadata = root / 'sunspots.csv', root / 'sunspots.json'
    try:
        content = table.read_bytes()
        snapshot = json.loads(metadata.read_text())
        fresh = (snapshot['sha256'] == hashlib.sha256(content).hexdigest()
                 and now.timestamp() - table.stat().st_mtime < 86400)
    except (OSError, ValueError, KeyError):
        fresh = False
    if fresh:
        return parse_sunspots(content), snapshot
    content = get(client, SUNSPOTS_URL).content
    sunspots = parse_sunspots(content)
    snapshot = {'retrieved_at': pd.Timestamp.now(tz='UTC').isoformat(),
                'sha256': hashlib.sha256(content).hexdigest()}
    atomic_write(table, content)
    atomic_write(metadata, json.dumps(snapshot).encode())
    return sunspots, snapshot


def parse_sunspots(content: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(content), sep=';', header=None)


def select_images(client, now: pd.Timestamp) -> dict[pd.Timestamp, dict[str, dict]]:
    """Choose the image nearest to each hour in every channel; prefer newer files on ties."""
    hour = now.floor('h')
    slots = {}
    for channel in CHANNELS:
        response = get(client, '/internal/v1/files', params={
            'start': clio_timestamp(hour - HORIZON + pd.Timedelta(hours=1)),
            'end': clio_timestamp(hour + pd.Timedelta(hours=1)),
            'observation': f'aia_{channel}_nrt'})
        ranks = {}
        for item in response.json()['data']:
            observed = pd.Timestamp(item['observed_at']).tz_convert('UTC')
            slot = observed.round('h')
            if observed > now or abs(observed - slot) > pd.Timedelta(minutes=10):
                continue
            rank = (abs(observed - slot), -pd.Timestamp(item['file']['timestamp']).value)
            if slot not in ranks or rank < ranks[slot]:
                ranks[slot] = rank
                slots.setdefault(slot, {})[channel] = item
    return slots


def is_prepared(path: Path, slot: pd.Timestamp) -> bool:
    try:
        saved = ProswinPrediction.model_validate_json(path.read_text())
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        logger.warning('Rebuilding invalid PROSWIN record: %s', path)
        return False
    return (saved.ensemble_value is not None
            and saved.valid_time == slot + HORIZON and saved.image_slot == slot
            and slot <= saved.available_at <= pd.Timestamp.now(tz='UTC'))


def predict(runtime, features, images: dict[str, dict], slot: pd.Timestamp) -> list[float]:
    crops = {}
    for channel, image in images.items():
        with temporary_file(image['file']) as path:
            if digest(path) != image['sha256']:
                raise ValueError('AIA checksum mismatch')
            crops[channel] = runtime.crop(path, channel, slot)
    return runtime.predict(crops, features)


def cycle(inputs: ObservationInputs, *, clio, web, load_runtime: Callable) -> None:
    """Predict every image slot without a saved prediction, newest first."""
    now = pd.Timestamp(inputs.as_of)
    root = cache_root()
    sunspots, sunspots_snapshot = read_sunspots(web, root, now)
    slots = select_images(clio, now)
    runtime = None
    completed = 0
    for slot, images in sorted(slots.items(), reverse=True):
        valid = slot + HORIZON
        path = prediction_path(root, valid)
        if set(images) != set(CHANNELS) or is_prepared(path, slot):
            continue
        try:
            # The runtime registers trusted vendor modules used by physical_features.
            if runtime is None:
                runtime = load_runtime()
            features = physical_features(inputs, slot, sunspots)
            folds = predict(runtime, features, images, slot)
            value, ensemble = folds[0], sum(folds) / len(folds)
            atomic_write(path, json.dumps({
                'valid_time': valid.isoformat(), 'image_slot': slot.isoformat(),
                'available_at': pd.Timestamp.now(tz='UTC').isoformat(), 'value': value,
                'ensemble_value': ensemble, 'fold_values': folds,
                'model_version': 'proswin-fold1-nrt-v1', 'source_cutoff': now.isoformat(),
                'inputs_read_at': inputs.read_at.isoformat(), 'image_receipts': images, 'features': features,
                'ssn_sha256': sunspots_snapshot['sha256'], 'ssn_snapshot': sunspots_snapshot,
                'ssn_month_selection': 'period_end+7d<=image_slot; revised values known at generation',
            }, allow_nan=False).encode())
            completed += 1
            logger.info('PROSWIN ready: %s %.2f km/s, ensemble %.2f km/s', valid, value, ensemble)
        except (OSError, ValueError, KeyError, RuntimeError, httpx.HTTPError):
            logger.exception('PROSWIN unavailable for %s; DLinear remains active', valid)
    logger.info('PROSWIN cycle: %d new predictions, %d image slots', completed, len(slots))
    for path in (root / 'predictions').glob('*.json'):
        if path.stat().st_mtime < now.timestamp() - RETENTION_SECONDS:
            path.unlink()


def load_runtime():
    from forecast_core.models.proswin import ProswinRuntime
    default = get_config().data_root / 'models/proswin-ensemble-nrt-v1'
    return ProswinRuntime(Path(os.getenv('PROPHET_PROSWIN_ASSETS', default)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job
    request = json.loads((job / 'request.json').read_text())
    remaining = (datetime.fromisoformat(request['deadline']) - datetime.now(UTC)).total_seconds()
    if remaining <= 0 or (job / 'cancelled').exists():
        raise SystemExit(1)
    # Also bounds an orphaned child if the queue consumer is killed.
    signal.setitimer(signal.ITIMER_REAL, remaining)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    for name in ('XDG_CACHE_HOME', 'TORCHINDUCTOR_CACHE_DIR', 'SUNPY_CONFIGDIR', 'SUNPY_DOWNLOADDIR', 'MPLCONFIGDIR'):
        if os.environ.get(name):
            Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    inputs = ObservationInputs.model_validate_json((job / 'inputs.json').read_text())
    with (heavy_task(get_config().data_root), clio_client(timeout=60) as clio,
          httpx.Client(timeout=httpx.Timeout(60, connect=10), follow_redirects=False) as web):
        cycle(inputs, clio=clio, web=web, load_runtime=load_runtime)
        records = read_predictions(inputs.as_of, ready_at=datetime.now(UTC))
        atomic_write(job / 'predictions.json',
                     json.dumps([record.model_dump(mode='json') for record in records]).encode())


if __name__ == '__main__':
    main()
