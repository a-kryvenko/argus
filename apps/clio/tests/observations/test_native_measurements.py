import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock

from clio.ingestion.utils.measurements import WritePolicy, write_measurements
from clio.providers._contract import sample, samples_frame
from sqlalchemy.dialects import postgresql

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


def test_receipt_alone_is_not_a_revision():
    session = AsyncMock()
    records = [{'metric': 'bz', 'value': -2., 'observed_at': NOW, 'received_at': NOW, 'source_product': 'swpc.rtsw_mag'}]
    asyncio.run(write_measurements(session, records, policy=WritePolicy.LIVE))
    query = str(session.execute.call_args.args[0].compile(dialect=postgresql.dialect()))
    where = query.split(' WHERE ')[1]
    assert 'value IS DISTINCT FROM' in where
    assert 'received_at IS DISTINCT FROM' not in where
    assert 'quality IS DISTINCT FROM' in where
    assert 'ON CONFLICT ON CONSTRAINT uq_measurement_metric' in query
