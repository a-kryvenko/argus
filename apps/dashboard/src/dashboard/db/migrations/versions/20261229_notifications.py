"""Store notification choices, detected events and their delivery."""
import sqlalchemy as sa
from alembic import op

revision = '20261229_notifications'
down_revision = '20261228_email_tokens'
branch_labels = None
depends_on = None


def user_id(**options):
    return sa.Column('user_id', sa.Integer, sa.ForeignKey('api.dashboard_user.id', ondelete='CASCADE'),
                     nullable=False, **options)


def upgrade():
    op.create_table(
        'notification_email',
        user_id(primary_key=True),
        sa.Column('kind', sa.String(16), primary_key=True),
        sa.Column('unsubscribe_token', sa.String(64), nullable=False, unique=True),
        schema='api')
    op.create_table(
        'notification_device',
        sa.Column('id', sa.Integer, primary_key=True),
        user_id(index=True),
        sa.Column('endpoint', sa.String(1024), nullable=False, unique=True),
        sa.Column('p256dh', sa.String(100), nullable=False),
        sa.Column('auth', sa.String(32), nullable=False),
        sa.Column('name', sa.String(80), nullable=False),
        sa.Column('kinds', sa.JSON, nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        schema='api')
    op.create_table(
        'notification_episode',
        sa.Column('kind', sa.String(16), primary_key=True),
        sa.Column('active_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('strong', sa.Boolean, nullable=False),
        schema='api')
    op.create_table(
        'notification_event',
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('kind', sa.String(16), nullable=False),
        sa.Column('code', sa.String(32), nullable=False),
        sa.Column('details', sa.JSON, nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, index=True),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        schema='api')
    op.create_table(
        'notification_delivery',
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('event_id', sa.Integer, sa.ForeignKey('api.notification_event.id', ondelete='CASCADE'),
                  nullable=False, index=True),
        user_id(index=True),
        sa.Column('device_id', sa.Integer, sa.ForeignKey('api.notification_device.id', ondelete='CASCADE'), index=True),
        sa.Column('attempts', sa.Integer, nullable=False, server_default='0'),
        sa.Column('next_attempt_at', sa.DateTime(timezone=True), index=True),
        schema='api')


def downgrade():
    for table in ('delivery', 'event', 'episode', 'device', 'email'):
        op.drop_table(f'notification_{table}', schema='api')
