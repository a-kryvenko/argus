import pytest
from prophet.config import ProphetConfig


@pytest.mark.parametrize('settings', [
    {'calculation_timeout_seconds': 0}, {'verification_days': 0},
    {'verification_timeout_seconds': 0}, {'verification_timeout_seconds': 541},
])
def test_invalid_operational_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        ProphetConfig.model_validate(settings)


@pytest.mark.parametrize('settings', [
    {'schedules': {'dst': {'every_minutes': 5}}}, {'max_parallel_products': 1},
    {'shutdown_grace_seconds': 570}, {'inputs': {'dst': {'min_normalized_points': 1}}},
])
def test_retired_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        ProphetConfig.model_validate(settings)
