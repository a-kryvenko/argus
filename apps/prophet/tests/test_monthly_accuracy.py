from datetime import UTC, datetime, timedelta

import pytest
from prophet.services import verification
from prophet.services.verification_summary import summarize

NOW = datetime(2026, 10, 3, tzinfo=UTC)
START = NOW - timedelta(days=30)


def row(artifact, pairs, digest='model-a', model='test-model-v1', issue='2026-09-09T21:00:00+00:00'):
    return {'product': 'dst', 'artifact': artifact, 'evaluated_at': NOW,
            'issue_time': datetime.fromisoformat(issue),
            'report': {'model_info': {'model': model, 'sha256': digest}, 'pairs': pairs}}


def pair(value, median, *, time='2026-09-10T00:00Z', lead=3, state='verified'):
    return {'valid_time': time, 'lead_hours': lead, 'value': value, 'state': state,
            'dst_q10': median-10, 'dst_q50': median, 'dst_q90': median+10}


def test_monthly_separates_model_hashes_and_filters_valid_times():
    result = summarize([
        row('dst_quantile', [pair(0, 0), pair(0, 4, lead=48),
            pair(None, 100, state='missing'), pair(None, 100, lead=12, state='pending'),
            pair(0, 100, time='2026-08-01T00:00Z'),
            pair(0, 100, time='2026-10-04T00:00Z')]),
        row('dst_quantile', [pair(0, 2)], issue='2026-09-09T22:00:00+00:00'),
        row('dst_quantile', [pair(0, 10)], 'model-b'),
        row('dst_quantile', [pair(0, 100, time='2026-08-01T00:00Z')], issue='2026-10-02T00:00:00+00:00'),
        row('dst_quantile', []),
    ], 'dst', START, NOW)
    assert (result.start, result.end) == (START, NOW)
    assert len(result.groups) == 2
    a, b = result.groups
    assert a.model == 'test-model-v1'
    assert a.model_sha256 == 'model-a'
    assert a.last_issue_time == datetime(2026, 9, 9, 22, tzinfo=UTC)
    assert a.counts == {'verified': 3, 'missing': 1, 'pending': 1, 'total': 5}
    leads = {point.lead_hours: point for point in a.by_lead_hour}
    assert leads[3].continuous['mae'] == 1
    assert leads[3].continuous['rmse'] == pytest.approx(2**.5)
    assert leads[3].counts == {'verified': 2, 'missing': 1, 'pending': 0, 'total': 3}
    assert leads[48].continuous['mae'] == 4
    assert leads[48].continuous['rmse'] == 4
    assert leads[12].continuous is None
    assert leads[12].counts['pending'] == 1
    assert 96 not in leads
    assert a.releases == 2
    assert b.model_sha256 == 'model-b'
    assert b.releases == 1
    assert b.counts['verified'] == 1
    assert b.by_lead_hour[0].continuous['mae'] == 10


def test_monthly_brier_and_empty_history():
    pairs = [{'valid_time': '2026-09-10T00:00Z', 'lead_hours': lead,
              'value': value, 'state': 'verified',
              'p_kp_ge_4': probability, 'p_kp_ge_5': probability, 'p_kp_ge_6': probability}
             for lead, value, probability in [(3, 7, .8), (48, 0, .3)]]
    result = summarize([
        row('kp_threshold', pairs), row('kp_threshold', [{**pairs[0], 'p_kp_ge_4': .1}], 'model-b'),
    ], 'geomagnetic-activity', START, NOW)
    assert len(result.groups) == 2
    assert result.groups[1].by_lead_hour[0].binary['4']['brier'] == pytest.approx(.81)
    short, long = result.groups[0].by_lead_hour
    assert short.lead_hours == 3 and long.lead_hours == 48
    assert short.binary['4']['brier'] == pytest.approx(.04)
    assert long.binary['4']['brier'] == pytest.approx(.09)
    assert short.continuous is None
    assert summarize([], 'dst', START, NOW).groups == []


def test_monthly_separates_names_and_missing_version_metadata():
    unknown = row('dst_quantile', [pair(0, 30)])
    unknown['report'].pop('model_info')
    result = summarize([
        row('dst_quantile', [pair(0, 1)], 'same-hash', 'model-v1'),
        row('dst_quantile', [pair(0, 2)], 'same-hash', 'model-v2'),
        row('dst_quantile', [pair(0, 3)], None, 'model-v2'),
        unknown,
        row('dst_quantile', [pair(0, 100, time='2026-08-01T00:00Z')], 'outside'),
    ], 'dst', START, NOW)
    assert [(g.model, g.model_sha256) for g in result.groups] == [
        ('model-v1', 'same-hash'), ('model-v2', 'same-hash'), ('model-v2', None), (None, None)]
    assert [g.by_lead_hour[0].continuous['mae'] for g in result.groups] == [1, 2, 3, 30]


def test_verification_summary_prefers_hourly_evidence_per_model():
    legacy = row('dst_quantile', [pair(0, 100)])
    hourly = row('dst_quantile', [pair(0, 2)])
    other_model = row('dst_quantile', [pair(0, 7)], 'model-b')
    legacy['report']['source'] = verification.LEGACY_OBSERVATION_SOURCE
    hourly['report']['source'] = verification.OBSERVATION_SOURCE
    other_model['report']['source'] = verification.LEGACY_OBSERVATION_SOURCE
    result = summarize([legacy, hourly, other_model], 'dst', START, NOW)
    assert [group.by_lead_hour[0].continuous['mae'] for group in result.groups] == [2, 7]
    assert [group.releases for group in result.groups] == [1, 1]
