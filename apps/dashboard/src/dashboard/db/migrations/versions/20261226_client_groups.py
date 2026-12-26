"""Seed the client groups and grant drag and GIC risk by permission."""
from alembic import op

revision = '20261226_client_groups'
down_revision = '20261101_drop_monitoring'
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""INSERT INTO api.dashboard_group(name, permissions) VALUES
        ('free', '[]'::json),
        ('commercial', '[]'::json),
        ('constellations', '["drag_risk.access"]'::json),
        ('energy', '["gic_risk.access"]'::json)""")
    op.execute("""UPDATE api.dashboard_group
        SET permissions = (permissions::jsonb || '["drag_risk.access", "gic_risk.access"]'::jsonb)::json
        WHERE name = 'admins'""")
    # Every signed-in user could open both sections; members of the former group keep them.
    op.execute("""INSERT INTO api.dashboard_membership(user_id, group_name)
        SELECT user_id, name FROM api.dashboard_membership
        CROSS JOIN (VALUES ('constellations'), ('energy')) AS granted(name)
        WHERE group_name = 'clients'""")
    op.execute("DELETE FROM api.dashboard_group WHERE name = 'clients'")


def downgrade():
    op.execute("INSERT INTO api.dashboard_group(name, permissions) VALUES ('clients', '[]'::json)")
    op.execute("""INSERT INTO api.dashboard_membership(user_id, group_name)
        SELECT DISTINCT user_id, 'clients' FROM api.dashboard_membership
        WHERE group_name IN ('free', 'commercial', 'constellations', 'energy')""")
    op.execute("DELETE FROM api.dashboard_group WHERE name IN ('free', 'commercial', 'constellations', 'energy')")
    op.execute("""UPDATE api.dashboard_group
        SET permissions = (permissions::jsonb - 'drag_risk.access' - 'gic_risk.access')::json
        WHERE name = 'admins'""")
