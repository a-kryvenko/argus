"""Storage/scheduling tests must not need model-loading or private dependencies."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_generation_imports_without_model_runtime():
    environment = os.environ.copy()
    environment.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, '-c', '''
import sys
blocked = {'joblib', 'sklearn', 'lightgbm', 'forecast_core', 'intelligence_core', 'clio', 'numpy', 'pandas'}
class BlockModelRuntime:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in blocked:
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, BlockModelRuntime())
from prophet.services.generation import cycle
from prophet import cli
from prophet.services.generation import calculation as generation
from prophet.services.generation import models
from prophet.services.generation import products
assert callable(cycle.generate)
assert callable(generation.calculate_product)
assert callable(models.load_model)
assert products.select_products('solar-wind-speed') == ('solar-wind-speed',)
assert {*products.select_products('regular'), 'solar-wind-events'} == set(products.select_products('all'))
assert 'solar-wind-events' not in products.select_products('regular')
assert not blocked.intersection(sys.modules)
'''], env=environment, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_dst_model_selection_does_not_import_other_product_backends():
    result = subprocess.run([sys.executable, '-c', '''
import sys
from prophet.services.generation.products import PRODUCTS

service = PRODUCTS['dst'].models[0].service_class()
assert service.registry_name == 'dst_quantile'
assert 'forecast_core.models.AtmosphericDensityForecastService' not in sys.modules
assert 'forecast_core.inference.plasma.temperature.proswin' not in sys.modules
assert 'forecast_core.inference.radiation.daily' not in sys.modules
'''], capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
