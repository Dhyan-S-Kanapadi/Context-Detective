"""durable jobs foundation"""
from alembic import op
import sqlalchemy as sa

revision = "0001_durable_jobs"
down_revision = None

def upgrade():
    op.create_table("investigations", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("owner_scope", sa.String(128), nullable=False), sa.Column("claim", sa.Text, nullable=False), sa.Column("timezone", sa.String(64), nullable=False), sa.Column("status", sa.String(16), nullable=False), sa.Column("stage", sa.String(32)), sa.Column("report", sa.JSON), sa.Column("error", sa.JSON), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()), sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()))
    op.create_table("uploaded_assets", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("investigation_id", sa.Uuid, sa.ForeignKey("investigations.id", ondelete="CASCADE"), unique=True), sa.Column("storage_key", sa.String(255), unique=True), sa.Column("sha256", sa.String(64)), sa.Column("media_type", sa.String(64)), sa.Column("byte_size", sa.Integer))
    op.create_table("jobs", sa.Column("investigation_id", sa.Uuid, sa.ForeignKey("investigations.id", ondelete="CASCADE"), primary_key=True), sa.Column("state", sa.String(16), nullable=False), sa.Column("attempt", sa.Integer, nullable=False), sa.Column("lease_token", sa.String(64), unique=True), sa.Column("lease_expires_at", sa.DateTime(timezone=True)), sa.Column("last_error", sa.Text))
    op.create_table("idempotency_records", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("owner_scope", sa.String(128), nullable=False), sa.Column("key", sa.String(255), nullable=False), sa.Column("fingerprint", sa.String(64), nullable=False), sa.Column("investigation_id", sa.Uuid, sa.ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False), sa.UniqueConstraint("owner_scope", "key", name="uq_idempotency_owner_key"))

def downgrade():
    op.drop_table("idempotency_records"); op.drop_table("jobs"); op.drop_table("uploaded_assets"); op.drop_table("investigations")
