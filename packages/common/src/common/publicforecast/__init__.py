"""Release artifacts shared by Python and the Go forecast APIs."""
from importlib.resources import files
import json


_PRODUCTS = json.loads(files(__package__).joinpath('catalog.json').read_text())['products']
PRODUCT_ARTIFACTS = {
    item['name']: tuple(item.get('artifacts') or [var['artifact'] for var in item['variables']])
    for item in _PRODUCTS if item['format'] != 'fast'
}
FAST_L1_RELEASES = {item['name']: tuple(item['artifacts']) for item in _PRODUCTS if item['format'] == 'fast'}
