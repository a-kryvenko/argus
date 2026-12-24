from datetime import UTC, datetime

from clio.backfill.providers._contract import sample, samples_frame

NOW = datetime(2026, 10, 3, tzinfo=UTC)


def test_provider_samples_keep_independent_values_and_quality():
    rows = samples_frame([
        sample('bz', NOW, -2.), sample('bx', NOW, None),
        sample('f10_7_81mean', NOW, 110.), sample('bt', NOW, 3.),
    ])
    accepted = rows.loc[rows.quality.isna()]
    assert accepted.set_index('metric').value.to_dict() == {'bz': -2., 'f10_7_81mean': 110., 'bt': 3.}
    assert rows.loc[rows.metric.eq('bx'), 'quality'].tolist() == ['missing']
    assert rows.observed_at.eq(NOW).all()
