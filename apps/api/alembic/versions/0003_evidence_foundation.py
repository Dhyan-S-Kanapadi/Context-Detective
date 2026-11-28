"""internal evidence and retrieval artifact foundation"""
from alembic import op
import sqlalchemy as sa

revision = "0003_evidence_foundation"
down_revision = "0002_add_audit_timestamps"

def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table("evidence_sources", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("owner_scope", sa.String(128)), sa.Column("visibility", sa.String(16), nullable=False), sa.Column("source_url", sa.Text, nullable=False), sa.Column("title", sa.Text, nullable=False), sa.Column("content_hash", sa.String(64), nullable=False, unique=True), sa.Column("provenance", sa.JSON), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_table("investigation_artifacts", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("investigation_id", sa.Uuid, sa.ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False), sa.Column("kind", sa.String(64), nullable=False), sa.Column("payload", sa.JSON, nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))

def downgrade():
    op.drop_table("investigation_artifacts"); op.drop_table("evidence_sources")
