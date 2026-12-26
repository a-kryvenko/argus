"""Store the links that confirm an email or reset a password."""
import sqlalchemy as sa
from alembic import op

revision = '20261228_email_tokens'
down_revision = '20261227_registration'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'dashboard_email_token',
        sa.Column('user_id', sa.Integer, sa.ForeignKey('api.dashboard_user.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('purpose', sa.String(16), primary_key=True),
        sa.Column('token_hash', sa.String(64), nullable=False, unique=True),
        sa.Column('email', sa.String(254), nullable=False),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        schema='api')


def downgrade():
    op.drop_table('dashboard_email_token', schema='api')
