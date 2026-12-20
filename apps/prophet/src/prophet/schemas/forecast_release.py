"""Versioned Prophet read contract; independent of storage and HTTP frameworks."""
import csv
import hashlib
import io
import math
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from forecast.predictions import (
    FAST_BS_COLUMNS,
    FAST_BT_ARTIFACT,
    FAST_L1_ARTIFACT,
    FAST_SPEED_ARTIFACT,
    PREDICTION_COLUMNS,
)
from pydantic import AwareDatetime, BaseModel, Field, model_validator

# Required artifact sets for the version 1 release format.
PRODUCT_ARTIFACTS = {
    'solar-wind-events': ('solar_wind_events',),
    'solar-wind-speed': ('plasma_speed_quantile', 'plasma_speed_threshold'),
    'solar-wind-density': ('plasma_density_quantile',),
    'solar-wind-temperature': ('plasma_temperature_quantile',),
    'hmf': ('hmf_total_threshold', 'hmf_southward_threshold'),
    'solar-radiation': ('f10_7_quantile', 's10_quantile', 'm10_quantile', 'y10_quantile'),
    'geomagnetic-activity': ('kp_threshold', 'ap_quantile'),
    'dst': ('dst_quantile',),
    'atmospheric-density': ('atmospheric_density',),
}

FAST_L1_PRODUCT = 'geomagnetic-fast-l1'
FAST_BT_PRODUCT = 'hmf-fast-l1'
FAST_SPEED_PRODUCT = 'speed-fast-l1'
FAST_L1_RELEASES = {
    FAST_L1_PRODUCT: (FAST_L1_ARTIFACT,),
    FAST_BT_PRODUCT: (FAST_BT_ARTIFACT,),
    FAST_SPEED_PRODUCT: (FAST_SPEED_ARTIFACT,),
}
FAST_INTERVAL_HOURS = {FAST_L1_ARTIFACT: 3, FAST_BT_ARTIFACT: 1, FAST_SPEED_ARTIFACT: 1}
RELEASE_ARTIFACTS = PRODUCT_ARTIFACTS | FAST_L1_RELEASES
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024


def forecast_csv_reader(csv_text: str) -> csv.DictReader:
    """Read CSV from a size-bounded forecast artifact."""
    # Event reports place JSON in a single field. The CSV limit is shared by
    # readers, so raise it to the artifact limit without lowering it later.
    if csv.field_size_limit() < MAX_ARTIFACT_BYTES:
        csv.field_size_limit(MAX_ARTIFACT_BYTES)
    return csv.DictReader(io.StringIO(csv_text))


class ForecastArtifact(BaseModel):
    name: str
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    row_count: int = Field(gt=0)
    columns: list[str]
    csv_text: str = Field(max_length=MAX_ARTIFACT_BYTES)
    model_info: dict

    def issue_time(self) -> datetime:
        reader = forecast_csv_reader(self.csv_text)
        if reader.fieldnames != self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError('Artifact columns do not match')
        interval = FAST_INTERVAL_HOURS.get(self.name)
        clock_columns = {'issue_time', 'valid_time'} if interval else {'issue_time', 'valid_time', 'lead_hours'}
        if not clock_columns.issubset(self.columns):
            raise ValueError('Artifact time columns are missing')
        predictions = PREDICTION_COLUMNS.get(self.name)
        if predictions is None or not set(predictions).issubset(self.columns):
            raise ValueError('Artifact prediction columns are missing')
        if self.name == FAST_BT_ARTIFACT and set(FAST_BS_COLUMNS).intersection(self.columns):
            if not set(FAST_BS_COLUMNS).issubset(self.columns):
                raise ValueError('Incomplete fast L1 Bs distribution')
            predictions += FAST_BS_COLUMNS
        issue = None
        count = 0
        cme_speed = None
        speed_background = {}
        integrated_speed = {}
        fast_targets = set()
        for row in reader:
            if None in row or None in row.values():
                raise ValueError('Malformed CSV row')
            values = tuple(float(row[column]) for column in predictions)
            for column, value in zip(predictions, values):
                if not math.isfinite(value) or (column.startswith('p_') and not 0 <= value <= 1):
                    raise ValueError('Invalid forecast prediction')
            current = datetime.fromisoformat(row['issue_time'])
            valid = datetime.fromisoformat(row['valid_time'])
            lead = 0 if interval else int(row['lead_hours'])
            if current.tzinfo is None or valid.tzinfo is None or lead < 0:
                raise ValueError('Artifact times must be timezone-aware with nonnegative leads')
            if interval:
                if (current.utcoffset() != timedelta(0) or valid.utcoffset() != timedelta(0)
                        or valid.hour % interval or valid.minute or valid.second or valid.microsecond
                        or not current <= valid <= current + timedelta(hours=6 - interval) or valid in fast_targets):
                    raise ValueError('Invalid fast L1 target interval')
                if self.name == FAST_SPEED_ARTIFACT:
                    if not 100 <= values[0] <= 2500 or valid > current + timedelta(hours=3) or len(fast_targets) >= 3:
                        raise ValueError('Invalid fast L1 speed forecast')
                elif not values[0] >= values[1] >= values[2]:
                    raise ValueError('Invalid fast L1 probability order')
                if self.name == FAST_L1_ARTIFACT:
                    q10, q50, q90 = values[3:]
                    if not 0 <= q10 <= q50 <= q90 <= 400:
                        raise ValueError('Invalid fast L1 ap quantiles')
                if self.name == FAST_BT_ARTIFACT and len(values) == 6 and not values[3] >= values[4] >= values[5]:
                    raise ValueError('Invalid fast L1 Bs probability order')
                fast_targets.add(valid)
            if self.name == 'plasma_speed_quantile':
                speed_background[valid] = float(row.get('v_background_q50', row['v_q50']))
                if 'v_background_q50' in row:
                    integrated_speed[valid] = float(row['v_q50'])
                if row.get('cme_speed_json'):
                    from forecast.solar_wind_events import CMESpeedOutlook
                    if cme_speed is not None:
                        raise ValueError('Expected one CME speed report per speed artifact')
                    cme_speed = CMESpeedOutlook.model_validate_json(row['cme_speed_json'])
            if self.name == 'solar_wind_events':
                from forecast.solar_wind_events import SolarWindEventForecast
                report = SolarWindEventForecast.model_validate_json(row.get('report_json', ''))
                if (report.issue_time != current or valid != current or lead != 0 or
                    float(row['event_count']) != len(report.events) or
                    float(row['detection_count']) != len(report.l1_detections) or
                    ('hss_count' in row and float(row['hss_count']) != len(report.hss_forecasts)) or
                    ('cme_ensemble_count' in row and float(row['cme_ensemble_count']) != len(report.cme_ensembles))):
                    raise ValueError('Event artifact does not match its report')
            if issue is not None and issue != current:
                raise ValueError('Mixed issue times in artifact')
            issue = current
            count += 1
        if count != self.row_count:
            raise ValueError('Artifact row count does not match')
        if self.name == 'solar_wind_events' and count != 1:
            raise ValueError('Expected one event report per artifact')
        if cme_speed is not None:
            if cme_speed.integrated_into_speed and len(integrated_speed) != count:
                raise ValueError('Integrated speed artifact must retain its background')
            for point in cme_speed.points:
                reference = speed_background.get(point.valid_time)
                if (point.valid_time <= issue or reference is None or
                    not math.isclose(point.speed_background, reference, abs_tol=1e-8, rel_tol=1e-10)):
                    raise ValueError('CME scenario must use this release time grid and speed background')
                if point.valid_time in integrated_speed and (point.speed_integrated is None or
                    not math.isclose(point.speed_integrated, integrated_speed[point.valid_time], abs_tol=1e-8, rel_tol=1e-10)):
                    raise ValueError('Weighted CME scenario must match the published speed')
        return issue

    @model_validator(mode='after')
    def check_content(self):
        content = self.csv_text.encode('utf-8')
        if len(content) > MAX_ARTIFACT_BYTES or hashlib.sha256(content).hexdigest() != self.sha256:
            raise ValueError('Artifact checksum or size does not match')
        self.issue_time()
        return self


class ForecastRelease(BaseModel):
    contract_version: Literal[1] = 1
    release_id: UUID
    run_id: UUID
    product: str
    published_at: AwareDatetime
    issue_time: AwareDatetime
    artifacts: list[ForecastArtifact]

    @model_validator(mode='after')
    def check_product(self):
        names = [artifact.name for artifact in self.artifacts]
        expected = RELEASE_ARTIFACTS.get(self.product)
        if expected is None or len(names) != len(expected) or set(names) != set(expected):
            raise ValueError('Incomplete product release')
        if any(artifact.issue_time() != self.issue_time for artifact in self.artifacts):
            raise ValueError('Mixed issue times in release')
        if self.product in FAST_L1_RELEASES and self.published_at < self.issue_time:
            raise ValueError('Fast L1 release was published before its issue')
        return self
