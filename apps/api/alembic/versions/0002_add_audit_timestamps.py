"""add model audit timestamps omitted from the initial migration"""
from alembic import op
import sqlalchemy as sa

revision = "0002_add_audit_timestamps"
down_revision = "0001_durable_jobs"


def upgrade():
    for table in ("uploaded_assets", "jobs", "idempotency_records"):
        op.add_column(table, sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.add_column("jobs", sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))


def downgrade():
    op.drop_column("jobs", "updated_at")
    for table in ("idempotency_records", "jobs", "uploaded_assets"):
        op.drop_column(table, "created_at")
