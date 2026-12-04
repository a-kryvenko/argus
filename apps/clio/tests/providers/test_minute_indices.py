from datetime import UTC, datetime

import pytest

from clio.providers import kp_minute, usgs_dst

STAMP = '2026-12-04T12:05:00'
AT = datetime(2026, 12, 4, 12, 5, tzinfo=UTC)


@pytest.mark.parametrize('kp,ap', [(0, 0), (4.67, 39), (5, 48), (9, 400)])
def test_fractional_minute_kp_and_equivalent_ap(kp, ap):
    records = kp_minute.parse_records([dict(time_tag=STAMP, kp_index=int(kp), estimated_kp=kp)])
    assert records.metric.tolist() == ['kp', 'ap']
    assert records.observed_at.tolist() == [AT, AT]
    assert records.value.tolist() == [kp, ap]


def test_invalid_kp_cannot_generate_an_ap():
    records = kp_minute.parse_records([dict(time_tag=STAMP, estimated_kp=99)])
    assert records.value.isna().all()
    assert records.quality.tolist() == ['flagged', 'flagged']


def test_dst_selects_signed_dst3_and_ignores_unpublished_minutes():
    records = usgs_dst.parse_records(dict(times=[STAMP+'Z', '2026-12-04T12:06:00Z'], values=[
        dict(id='Dst4', values=[-20, -23]), dict(id='Dst3', values=[-18.2, None])]))
    assert records[['metric', 'observed_at', 'value']].values.tolist() == [['dst', AT, -18.2]]
    with pytest.raises(ValueError, match='misaligned'):
        usgs_dst.parse_records(dict(times=[STAMP], values=[dict(id='Dst3', values=[])]))
