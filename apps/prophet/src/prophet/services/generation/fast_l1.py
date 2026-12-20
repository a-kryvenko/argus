"""Publish fast L1 forecasts and eligible revisions after a front detection."""
import asyncio
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
import pandas as pd
from common.config import get_config
from forecast.predictions import FAST_BS_COLUMNS, PREDICTION_COLUMNS
from sqlalchemy import text

from prophet.db.locks import GENERATION_LOCK, GenerationBusy, transaction, writer_lock
from prophet.schemas.forecast_release import (
    FAST_BT_PRODUCT,
    FAST_L1_PRODUCT,
    FAST_L1_RELEASES,
    FAST_SPEED_PRODUCT,
)
from prophet.services.generation.fast_l1_bt import FastL1BtForecaster
from prophet.services.generation.fast_l1_model import (
    MAX_TRIGGER_AGE,
    MINUTE,
    FastL1GeomagneticForecaster,
    find_trigger,
)
from prophet.services.generation.fast_l1_speed import FastL1SpeedForecaster
from prophet.services.generation.models import load_model
from prophet.services.inputs.l1_geomagnetic import (
    read_normalized_indices,
    read_operational_wind,
)
from prophet.services.releases.recording import RunRecorder

logger = logging.getLogger(__name__)
MODELS = {FAST_BT_PRODUCT: FastL1BtForecaster, FAST_L1_PRODUCT: FastL1GeomagneticForecaster,
          FAST_SPEED_PRODUCT: FastL1SpeedForecaster}


@dataclass(frozen=True)
class PendingUpdate:
    product: str
    issue_time: datetime
    trigger_time: datetime
    frame: pd.DataFrame
    inputs: dict
    model_info: dict


def input_rows(frame):
    return json.loads(frame.reset_index().to_json(
        orient='records', date_format='iso', date_unit='us', double_precision=15,
    ))


async def published_wind_cutoff(writer, product):
    async with transaction(writer) as session:
        value = await session.scalar(text("""SELECT COALESCE(a.model_info->>'wind_known_through', a.model_info->>'trigger_time')
            FROM forecast_release r
            JOIN forecast_artifact a ON a.run_id = r.run_id AND a.name = :artifact
            WHERE r.product = :product
            ORDER BY r.issue_time DESC, r.published_at DESC, r.id DESC LIMIT 1"""),
            {'product': product, 'artifact': FAST_L1_RELEASES[product][0]})
    return datetime.fromisoformat(value) if value else None


class FastL1Update:
    def __init__(self):
        self.models = {}
        self.last_wind_cutoff = {}
        self.pending = []

    def calculate(self, runtime, issue_time: datetime, wind: pd.DataFrame,
                  read_indices: Callable[[], tuple[pd.Series, pd.Series]]) -> list[PendingUpdate]:
        """Calculate from supplied minute observations with recorded receipt times."""
        trigger = find_trigger(wind, issue_time=issue_time, max_age=MAX_TRIGGER_AGE + 15 * MINUTE)
        if trigger is None:
            return []
        updates = []
        registry = runtime.models_registry['models']
        for product, service in MODELS.items():
            previous = self.last_wind_cutoff.get(product)
            if service.registry_name not in registry:
                continue
            if product == FAST_L1_PRODUCT and (issue_time - trigger.trigger_time > MAX_TRIGGER_AGE
                    or previous is not None and previous >= trigger.trigger_time):
                continue
            try:
                if product not in self.models:
                    self.models[product] = load_model(service, workdir=runtime.workdir, registry=registry)
                model, model_info = self.models[product]
                cutoff = trigger.trigger_time
                indices = {}
                if product in (FAST_SPEED_PRODUCT, FAST_BT_PRODUCT):
                    for offset in (15, 0):
                        cutoff = trigger.trigger_time + offset * MINUTE
                        if ((previous is not None and previous >= cutoff)
                                or not MINUTE <= issue_time - cutoff <= MAX_TRIGGER_AGE):
                            continue
                        frame = model.forecast_frame(wind, trigger=trigger, issue_time=issue_time, cutoff=cutoff)
                        if frame is not None and not frame.empty:
                            break
                    else:
                        continue
                else:
                    kp, dst = read_indices()
                    forecast = model.forecast_frames(wind, kp, dst, issue_time=issue_time)
                    if forecast is None:
                        continue
                    frame = forecast.kp.merge(forecast.ap, on='valid_time', validate='one_to_one')
                    if len(frame) != len(forecast.kp) or len(frame) != len(forecast.ap):
                        raise ValueError('Fast Kp and ap must share the same targets')
                    indices.update(kp=input_rows(kp.rename('kp')), dst=input_rows(dst.rename('dst')))
                if frame is None or frame.empty:
                    continue
                inputs = {'as_of': issue_time.isoformat(), 'wind': input_rows(wind), **indices}
                metadata = dict(model_info, trigger_time=trigger.trigger_time.isoformat(),
                                estimated_arrival=trigger.estimated_arrival.isoformat(),
                                input_cutoff=issue_time.isoformat(), wind_known_through=cutoff.isoformat())
                updates.append(PendingUpdate(product, issue_time, trigger.trigger_time, frame, inputs, metadata))
            except Exception:
                logger.exception('Fast L1 calculation unavailable for %s', product)
        return updates

    async def publish(self, runtime, update):
        product, trigger_time = update.product, update.trigger_time
        cutoff = datetime.fromisoformat(update.model_info.get('wind_known_through', trigger_time.isoformat()))
        artifact = FAST_L1_RELEASES[product][0]
        async with writer_lock(GENERATION_LOCK) as writer:
            previous = await published_wind_cutoff(writer, product)
            if previous is not None and previous >= cutoff:
                self.last_wind_cutoff[product] = previous
                return
            future = update.frame.loc[update.frame.valid_time.gt(datetime.now(UTC))]
            if future.empty:
                self.last_wind_cutoff[product] = cutoff
                return
            columns = PREDICTION_COLUMNS[artifact]
            if product == FAST_BT_PRODUCT and set(FAST_BS_COLUMNS).issubset(future.columns):
                columns += FAST_BS_COLUMNS
            frame = future.assign(issue_time=update.issue_time)[['issue_time', 'valid_time', *columns]]
            run = await RunRecorder.begin(product, 'scheduled', runtime, writer=writer)
            try:
                await run.snapshot_payload(update.inputs, {'trigger_time': trigger_time.isoformat(),
                                                           'input_cutoff': update.issue_time.isoformat()})
                await run.store(artifact, frame.to_csv(index=False).encode('utf-8'),
                                update.model_info, len(frame), list(frame))
                publication = await run.finish()
            except BaseException as exc:
                await run.finish(error=exc)
                raise
            if publication.status == 'published':
                self.last_wind_cutoff[product] = cutoff
                logger.info('Prophet published fast L1 %s release %s', product, publication.release_id)

    def _calculate_from_clio(self, runtime) -> list[PendingUpdate]:
        url, token = os.getenv('OBSERVATIONS_URL'), os.getenv('OBSERVATIONS_SERVICE_TOKEN')
        if not url or not token:
            raise RuntimeError('OBSERVATIONS_URL and OBSERVATIONS_SERVICE_TOKEN are required')
        issue_time = datetime.now(UTC)
        with httpx.Client(timeout=httpx.Timeout(10, connect=3), follow_redirects=False,
                          trust_env=False) as client:
            wind = read_operational_wind(client, url, token, issue_time)
            return self.calculate(runtime, issue_time, wind,
                                  lambda: read_normalized_indices(client, url, token, issue_time))

    async def poll(self) -> None:
        try:
            runtime = get_config()
            if not any(model.registry_name in runtime.models_registry['models'] for model in MODELS.values()):
                return
            if not self.pending:
                self.pending = await asyncio.to_thread(self._calculate_from_clio, runtime)
        except Exception:
            logger.exception('Fast L1 calculation unavailable')
            return
        while self.pending:
            update = self.pending[0]
            try:
                await self.publish(runtime, update)
            except GenerationBusy:
                return
            except Exception:
                logger.exception('Fast L1 publication unavailable for %s', update.product)
            self.pending.pop(0)
