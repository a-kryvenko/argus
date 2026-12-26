"""Add the email and registration time of dashboard accounts."""
import sqlalchemy as sa
from alembic import op

revision = '20261227_registration'
down_revision = '20261226_client_groups'
branch_labels = None
depends_on = None


def upgrade():
    # A self-registered account signs in with its email, so a username can be as long as an address.
    op.alter_column('dashboard_user', 'username', type_=sa.String(254), schema='api')
    op.add_column('dashboard_user', sa.Column('email', sa.String(254), unique=True), schema='api')
    op.add_column('dashboard_user', sa.Column(
        'email_verified', sa.Boolean, nullable=False, server_default=sa.false()), schema='api')
    # The creation time of existing accounts is unknown and stays empty.
    op.add_column('dashboard_user', sa.Column('created_at', sa.DateTime(timezone=True)), schema='api')
    op.alter_column('dashboard_user', 'created_at', server_default=sa.func.now(), schema='api')


def downgrade():
    for column in ('created_at', 'email_verified', 'email'):
        op.drop_column('dashboard_user', column, schema='api')
    op.alter_column('dashboard_user', 'username', type_=sa.String(80), schema='api')
