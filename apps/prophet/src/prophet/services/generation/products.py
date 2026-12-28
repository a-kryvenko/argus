"""Single generation catalog; the public release contract remains independent."""
from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Model:
    artifact: str
    implementation: str | None = None
    bundled: bool = True
    outputs: tuple[str, ...] = ()
    # Service attribute with details of the last calculation, saved in model_info.
    run_details: str | None = None

    def service_class(self):
        module, name = self.implementation.split(':')
        return getattr(import_module('forecast_core.' + module), name)


@dataclass(frozen=True)
class Product:
    models: tuple[Model, ...]
    required_inputs: tuple[str, ...]
    optional_inputs: tuple[str, ...] = ()
    requires_normalized: bool = False

    @property
    def artifacts(self) -> tuple[str, ...]:
        return tuple(name for model in self.models for name in (model.outputs or (model.artifact,)))


PRODUCTS = {
    'solar-wind-events': Product((Model('solar_wind_events', bundled=False),),
                                ('events',), ('hourly', 'coronal_track', 'proswin_cache')),
    'geomagnetic-activity': Product((
        Model('geomagnetic_ordinal', 'inference.geomagnetic.ordinal:OrdinalGeomagneticForecaster',
              outputs=('kp_threshold', 'ap_quantile')),), ('normalized_hourly',)),
    'dst': Product((Model('dst_quantile', 'inference.geomagnetic.dst.lightgbm:LightgbmDstQuantileFS'),),
                   ('hourly',), requires_normalized=True),
    'solar-wind-speed': Product((
        Model('plasma_speed_quantile', 'inference.plasma.speed.coronablend:CoronaBlendSpeedQuantileFS'),
        Model('plasma_speed_threshold', 'inference.plasma.speed.coronablend:CoronaBlendSpeedProbabilityFS')),
        ('hourly',), ('events', 'coronal_track', 'proswin_cache', 'proswin_queue')),
    'solar-wind-density': Product((Model('plasma_density_quantile',
        'inference.plasma.density.recent:RecentPlasmaDensityQuantileFS', run_details='last_status'),),
        ('normalized_hourly',)),
    # PROSWIN needs the longer hourly speed history.
    'solar-wind-temperature': Product((Model('plasma_temperature_quantile',
        'inference.plasma.temperature.proswin:ProswinPlasmaTemperatureQuantileFS', run_details='last_status'),),
        ('normalized_hourly',), ('hourly', 'proswin_cache', 'proswin_queue')),
    'hmf': Product((
        Model('hmf_total_threshold', 'inference.imf.bt.lightgbm:LightgbmBtProbabilityFS'),
        Model('hmf_southward_threshold', 'inference.imf.bz.lightgbm:LightgbmBzProbabilityFS')),
        ('normalized_hourly',)),
    'solar-radiation': Product((
        Model('f10_7_quantile', 'inference.radiation.f107.lightgbm:LightgbmF107QuantileFS'),
        Model('s10_quantile', 'inference.radiation.daily:DailyS10QuantileFS', run_details='model_info'),
        Model('m10_quantile', 'inference.radiation.daily:DailyM10QuantileFS', run_details='model_info'),
        Model('y10_quantile', 'inference.radiation.daily:DailyY10QuantileFS', run_details='model_info')),
        ('hourly', 'goes'), requires_normalized=True),
    'atmospheric-density': Product((Model('atmospheric_density',
        'models.AtmosphericDensityForecastService:AtmosphericDensityForecastService', bundled=False,
        run_details='model_info'),),
        ('hourly', 'goes', 'published_means')),
}
GENERATION_CHOICES = ('all', 'regular', *PRODUCTS)
# Solar verification needs independent reference observations, not our GOES estimates.
VERIFIED_PRODUCTS = tuple(name for name in PRODUCTS if name not in (
    'atmospheric-density', 'solar-wind-events', 'solar-radiation'))


def select_products(selection: str) -> tuple[str, ...]:
    if selection == 'all':
        return tuple(PRODUCTS)
    if selection == 'regular':
        # Events have their own five-minute schedule.
        return tuple(name for name in PRODUCTS if name != 'solar-wind-events')
    if selection not in PRODUCTS:
        raise ValueError(f'Unsupported forecast product: {selection}')
    return (selection,)
