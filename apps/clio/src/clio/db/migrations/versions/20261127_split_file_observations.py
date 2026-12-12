"""Move current DONKI inputs out of file observations and type file state."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = '20261127_split_file_observations'
down_revision = '20261126_donki_poll_status'
branch_labels = None
depends_on = None


def upgrade():
    # Keep old writers from changing a poll between copying its rows and deleting them.
    op.execute('LOCK TABLE clio.file_observation IN ACCESS EXCLUSIVE MODE')
    op.create_table(
        'donki_poll',
        sa.Column('endpoint', sa.String(32), primary_key=True),
        sa.Column('poll_id', sa.Uuid(), nullable=False, unique=True),
        sa.Column('received_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('request_start', sa.DateTime(timezone=True), nullable=False),
        sa.Column('request_end', sa.DateTime(timezone=True), nullable=False),
        sa.Column('record_count', sa.Integer(), nullable=False),
        sa.Column('file_id', sa.Uuid(), sa.ForeignKey('clio.files.id'), nullable=False),
        sa.Column('sha256', sa.String(64), nullable=False),
        sa.CheckConstraint('record_count >= 0', name='record_count'),
        schema='clio',
    )
    op.create_index('ix_donki_poll_file_id', 'donki_poll', ['file_id'], schema='clio')
    op.create_table(
        'solar_wind_event',
        sa.Column('endpoint', sa.String(32), sa.ForeignKey('clio.donki_poll.endpoint'), primary_key=True),
        sa.Column('event_id', sa.Text(), primary_key=True),
        sa.Column('observed_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('data', postgresql.JSONB(), nullable=False),
        schema='clio',
    )
    op.create_table(
        'enlil_arrival',
        sa.Column('simulation_id', sa.Text(), primary_key=True),
        sa.Column('cme_poll_id', sa.Uuid(),
                  sa.ForeignKey('clio.donki_poll.poll_id', deferrable=True, initially='DEFERRED')),
        sa.Column('wsa_poll_id', sa.Uuid(),
                  sa.ForeignKey('clio.donki_poll.poll_id', deferrable=True, initially='DEFERRED')),
        sa.Column('sources', postgresql.JSONB(), nullable=False),
        sa.Column('data', postgresql.JSONB(), nullable=False),
        sa.CheckConstraint('cme_poll_id IS NOT NULL OR wsa_poll_id IS NOT NULL', name='has_source_poll'),
        schema='clio',
    )
    op.execute("""
        INSERT INTO clio.donki_poll
            (endpoint, poll_id, received_at, request_start, request_end, record_count, file_id, sha256)
        SELECT source_product, (details->>'poll_id')::uuid, observed_at,
               (details->>'request_start')::timestamptz, (details->>'request_end')::timestamptz,
               (details->>'record_count')::integer, file_id, sha256
        FROM clio.file_observation WHERE source_id = '' AND details->>'kind' = 'poll'
    """)
    op.execute("""
        INSERT INTO clio.solar_wind_event (endpoint, event_id, observed_at, data)
        SELECT source_product, source_id, observed_at, details->'data'
        FROM clio.file_observation WHERE source_id <> '' AND details->>'kind' = 'event'
    """)
    op.execute("""
        INSERT INTO clio.enlil_arrival (simulation_id, sources, data, cme_poll_id, wsa_poll_id)
        SELECT source_id, details->'sources', details->'data',
               (details #>> '{sources,CME,receipts,0,poll_id}')::uuid,
               (details #>> '{sources,WSAEnlilSimulations,receipts,0,poll_id}')::uuid
        FROM clio.file_observation WHERE source_id <> '' AND details->>'kind' = 'arrival'
    """)
    op.execute("""
        WITH moved AS (
            DELETE FROM clio.file_observation
            WHERE (source_id = '' AND details->>'kind' = 'poll')
               OR (source_id <> '' AND details->>'kind' IN ('event', 'arrival'))
            RETURNING file_id
        )
        DELETE FROM clio.files f
        WHERE f.id IN (SELECT file_id FROM moved)
          AND NOT EXISTS (SELECT 1 FROM clio.donki_poll p WHERE p.file_id = f.id)
          AND NOT EXISTS (SELECT 1 FROM clio.file_observation o
                          WHERE o.file_id = f.id AND o.source_id IS NULL)
    """)
    op.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM clio.file_observation WHERE source_id IS NOT NULL) THEN
                RAISE EXCEPTION 'Unrecognized normalized file observation';
            END IF;
        END; $$
    """)

    state = postgresql.ENUM('uploading', 'ready', 'deleting', name='file_observation_state', schema='clio')
    state.create(op.get_bind())
    op.add_column('file_observation', sa.Column('state', state, server_default='ready', nullable=False),
                  schema='clio')
    op.execute("""
        UPDATE clio.file_observation
        SET state = COALESCE(NULLIF(details->>'file_state', ''), 'ready')::clio.file_observation_state,
            details = details - 'file_state'
        WHERE details ? 'file_state'
    """)
    op.drop_constraint('uq_file_observation_source_id', 'file_observation', type_='unique', schema='clio')
    op.drop_index('uq_file_observation_original', table_name='file_observation', schema='clio')
    op.create_unique_constraint('uq_file_observation_original', 'file_observation',
                                ['observation', 'file_id'], schema='clio')
    op.drop_column('file_observation', 'source_id', schema='clio')


def downgrade():
    op.execute('LOCK TABLE clio.file_observation, clio.donki_poll, clio.solar_wind_event, clio.enlil_arrival '
               'IN ACCESS EXCLUSIVE MODE')
    op.add_column('file_observation', sa.Column('source_id', sa.Text()), schema='clio')
    op.drop_constraint('uq_file_observation_original', 'file_observation', type_='unique', schema='clio')
    op.create_index('uq_file_observation_original', 'file_observation', ['observation', 'file_id'],
                    unique=True, postgresql_where=sa.text('source_id IS NULL'), schema='clio')
    op.create_unique_constraint('uq_file_observation_source_id', 'file_observation',
                                ['observation', 'source_id'], schema='clio')
    op.execute("""
        INSERT INTO clio.file_observation
            (id, observation, observed_at, source_product, source_id, file_id, sha256, details)
        SELECT gen_random_uuid(), 'donki.' || endpoint, received_at, endpoint, '', file_id, sha256,
               jsonb_build_object('kind', 'poll', 'poll_id', poll_id, 'request_start', request_start,
                                  'request_end', request_end, 'record_count', record_count)
        FROM clio.donki_poll
    """)
    op.execute("""
        INSERT INTO clio.file_observation
            (id, observation, observed_at, source_product, source_id, file_id, sha256, details)
        SELECT gen_random_uuid(), 'donki.' || event.endpoint, event.observed_at, event.endpoint,
               event.event_id, poll.file_id, poll.sha256, jsonb_build_object('kind', 'event', 'data', event.data)
        FROM clio.solar_wind_event event JOIN clio.donki_poll poll USING (endpoint)
    """)
    op.execute("""
        INSERT INTO clio.file_observation
            (id, observation, observed_at, source_product, source_id, file_id, sha256, details)
        SELECT gen_random_uuid(), 'donki.WSAEnlilSimulations', (arrival.data->>'model_completed_at')::timestamptz,
               'WSAEnlilSimulations', arrival.simulation_id, poll.file_id, poll.sha256,
               jsonb_build_object('kind', 'arrival', 'data', arrival.data, 'sources', arrival.sources)
        FROM clio.enlil_arrival arrival
        JOIN clio.donki_poll poll ON poll.poll_id = COALESCE(arrival.wsa_poll_id, arrival.cme_poll_id)
    """)
    op.execute("""
        UPDATE clio.file_observation
        SET details = CASE WHEN state = 'ready' THEN details - 'file_state'
                           ELSE COALESCE(details, '{}'::jsonb) || jsonb_build_object('file_state', state::text) END
        WHERE state <> 'ready' OR details ? 'file_state'
    """)
    op.drop_column('file_observation', 'state', schema='clio')
    postgresql.ENUM(name='file_observation_state', schema='clio').drop(op.get_bind())
    for table in ('enlil_arrival', 'solar_wind_event', 'donki_poll'):
        op.drop_table(table, schema='clio')
