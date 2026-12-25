import json
from pathlib import Path

from clio import contracts
from clio.observationcatalog import METRICS
from jsonschema import Draft202012Validator

VARIABLES = Path(__file__).resolve().parents[3] / 'packages/common/variables.json'


def test_public_metrics_have_shared_definitions():
    assert METRICS.keys() <= json.loads(VARIABLES.read_text(encoding='utf-8')).keys()


def test_generated_contracts_are_current():
    assert contracts.main(['--check']) == 0


def test_check_fails_after_a_schema_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(contracts, 'DIRECTORY', tmp_path)
    assert contracts.main([]) == 0
    (tmp_path / 'latest.json').write_text('{}')
    assert contracts.main(['--check']) == 1


def test_latest_rejects_a_renamed_required_go_field():
    latest = json.loads((contracts.DIRECTORY / 'latest.json').read_text())
    validator = Draft202012Validator(latest)
    body = {
        'success': True, 'error': None,
        'data': {'samples': {'kp': {'timestamp': '2026-12-01T00:00:00Z', 'value': 2.67}}},
    }
    assert any(error.validator == 'required' and 'observed_at' in error.message
               for error in validator.iter_errors(body))
