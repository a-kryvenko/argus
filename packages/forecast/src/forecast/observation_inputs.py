"""Forecast-owned observation context assembled through the Clio API."""
from typing import Literal

from common.data.files import FileReference
from pydantic import AwareDatetime, BaseModel, Field, FiniteFloat

from forecast.observation import Observation

DensityMetric = Literal['f10_7', 's10', 'm10', 'y10', 'dst', 'ap', 'f10_7_81mean', 's10_81mean', 'm10_81mean', 'y10_81mean']
DENSITY_METRICS = ('f10_7', 's10', 'm10', 'y10', 'dst', 'ap')


class RawObservationFile(BaseModel):
    observation: str
    observed_at: AwareDatetime
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_product: str
    file: FileReference


class SourceMeasurement(BaseModel):
    metric: DensityMetric
    value: FiniteFloat
    observed_at: AwareDatetime
    available_at: AwareDatetime | None = None


class SpeedObservation(BaseModel):
    """Observed hourly speed, without interpolation or gap filling."""
    issue_time: AwareDatetime
    v: FiniteFloat


class DensityObservation(BaseModel):
    """Observed hourly proton density, without interpolation or gap filling."""
    issue_time: AwareDatetime
    n: FiniteFloat


class ObservationInputs(BaseModel):
    schema_version: Literal[1] = 1
    as_of: AwareDatetime
    read_at: AwareDatetime
    observations: Observation
    measurements: list[SourceMeasurement] = Field(default_factory=list)
    speed_observations: list[SpeedObservation] = Field(default_factory=list)
    density_observations: list[DensityObservation] = Field(default_factory=list)

    files: list[RawObservationFile] = Field(default_factory=list)

    # Hourly Clio solar-wind history used by plasma and IMF models.
    solar_wind_hourly: dict | None = None
