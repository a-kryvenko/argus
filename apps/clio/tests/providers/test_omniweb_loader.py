from unittest.mock import Mock, patch

import pandas as pd
import pytest
from clio.backfill.providers import omniweb


def test_column_specific_fill_and_fractional_kp():
    result = omniweb.parse_records(
        '2025 001 00 999.9 999.9 999.9 999.9 9999999 999.9 9999 99 99999 999 999.9\n'
        '2025 001 01 4.6 1 2 -3 10000 5 400 27 -20 12 123.4')
    assert result.quality.value_counts().to_dict() == {'flagged': 11}
    values = result.loc[result.quality.isna()].set_index('metric').value
    assert values['kp'] == pytest.approx(2.7)
    assert values['t'] == 10000  # Real temperature, not the old generic fill mask.
    assert values['f10_7'] == 123.4
    assert values['bt'] == 4.6


def test_requested_end_day_includes_last_hour():
    response = Mock(text='2025 365 23 4.6 1 2 -3 10000 5 400 27 -20 12 123.4')
    with patch('clio.backfill.providers.omniweb.requests.post', return_value=response):
        result = omniweb.fetch_history(pd.Timestamp('2025-12-31', tz='UTC'),
                                    pd.Timestamp('2026-01-01', tz='UTC'))
    assert result.observed_at.nunique() == 1
    assert result.observed_at.iloc[0].hour == 23


def test_missing_records_report_provider_message():
    with pytest.raises(RuntimeError, match='Requested date outside available range'):
        omniweb.parse_records('<html><b>Requested date outside available range</b></html>')


def test_ace_http_error_is_not_reported_as_missing():
    import requests
    from clio.backfill.providers import spdf
    response = Mock(status_code=503)
    response.raise_for_status.side_effect = requests.HTTPError('503 unavailable')
    with patch('clio.backfill.providers.spdf.requests.get', return_value=response), pytest.raises(requests.HTTPError):
        spdf._load_cdf_from_url('https://example.org/test.cdf')


def test_unpublished_range_is_empty_not_source_failure():
    response = Mock(text='Error INVALID START DATE, correct range: 19631128 - 20260916')
    with patch('clio.backfill.providers.omniweb.requests.post', return_value=response) as post:
        result = omniweb.fetch_history(pd.Timestamp('2026-09-22', tz='UTC'),
                                    pd.Timestamp('2026-09-22', tz='UTC'))
    assert result.empty
    assert 'value' in result and 'observed_at' in result
    assert post.call_count == 1


def test_partial_coverage_retries_only_available_dates():
    responses = [Mock(text='Error INVALID END DATE, correct range: 19631128 - 20260916'),
                 Mock(text='2026 259 23 4.6 1 2 -3 10000 5 400 27 -20 12 123.4')]
    calls = []
    def post(url, data, **kwargs):
        calls.append(dict(data))
        return responses.pop(0)
    with patch('clio.backfill.providers.omniweb.requests.post', side_effect=post):
        result = omniweb.fetch_history(pd.Timestamp('2026-09-15', tz='UTC'),
                                    pd.Timestamp('2026-09-22', tz='UTC'))
    assert calls[1]['start_date'] == '20260915'
    assert calls[1]['end_date'] == '20260916'
    assert result.observed_at.nunique() == 1
    assert result.loc[result.metric.eq('v'), 'value'].tolist() == [400]


def test_unrecognized_error_still_fails():
    with (
        patch('clio.backfill.providers.omniweb.requests.post', return_value=Mock(text='Service unavailable')),
        pytest.raises(RuntimeError, match='Service unavailable'),
    ):
        omniweb.fetch_history(pd.Timestamp('2026-09-22', tz='UTC'), pd.Timestamp('2026-09-22', tz='UTC'))
